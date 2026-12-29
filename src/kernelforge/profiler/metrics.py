# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Metric aliases, stall taxonomy, and Nsight Compute 2026.3+ flag semantics
# adapted from NVlabs/kda (Apache-2.0):
#   upstream/kda/skills/kernel-profiling/scripts/ncu_utils.py
#   upstream/kda/skills/kernel-profiling/reference/metric-names.md
#   upstream/kda/skills/kernel-profiling/reference/ncu.md

"""Architecture-aware Nsight Compute metric resolution and CSV/nsys parsers."""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

DRAM_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "dram__bytes_read.sum": ("dram__bytes_op_read.sum",),
    "dram__bytes_write.sum": ("dram__bytes_op_write.sum",),
    "dram__bytes_op_read.sum": ("dram__bytes_read.sum",),
    "dram__bytes_op_write.sum": ("dram__bytes_write.sum",),
}

# Aggregate stall metric reasons collected by Nsight Compute (excluding "selected",
# which denotes useful issue work rather than a stall).
WARP_STALL_REASONS: tuple[str, ...] = (
    "long_scoreboard",
    "short_scoreboard",
    "wait",
    "barrier",
    "membar",
    "math_pipe_throttle",
    "mio_throttle",
    "lg_throttle",
    "tex_throttle",
    "not_selected",
    "branch_resolving",
    "dispatch_stall",
    "drain",
    "no_instruction",
    "sleeping",
    "misc",
)

_STALL_METRIC_PATTERN = re.compile(
    r"^smsp__(?:average_)?warps_issue_stalled_([a-z_]+)_per_issue_active\.(?:ratio|pct)$"
)
_NCU_VERSION_PATTERN = re.compile(r"Version\s+(\d+)\.(\d+)(?:\.(\d+))?", re.IGNORECASE)
_CAP_FLOAT_PATTERN = re.compile(r"(\d+)\.(\d+)")
_CAP_SM_PATTERN = re.compile(r"(?:sm_|compute_)?(\d+)(\d)[a-z]?$", re.IGNORECASE)


class KernelProfileRecord(BaseModel):
    """Normalized Nsight Compute or Nsight Systems measurement for one kernel entry."""

    kernel_name: str
    block_size: int | None = None
    grid_size: int | None = None
    duration_us: float | None = None
    sm_clock_mhz: float | None = None
    dram_throughput_pct: float | None = None
    sm_throughput_pct: float | None = None
    compute_memory_throughput_pct: float | None = None
    dram_bytes_read: float | None = None
    dram_bytes_write: float | None = None
    l1_hit_rate_pct: float | None = None
    l2_hit_rate_pct: float | None = None
    occupancy_pct: float | None = None
    theoretical_occupancy_pct: float | None = None
    registers_per_thread: int | None = None
    shared_mem_per_block_bytes: int | None = None
    local_mem_insts: float | None = None
    warp_stall_ratios: dict[str, float] = Field(default_factory=dict)
    raw_metrics: dict[str, float | str] = Field(default_factory=dict)
    launch_count: int = 1


def parse_compute_cap(
    compute_cap: str | float | tuple[int, int] | None,
) -> tuple[int, int] | None:
    """Parse GPU compute capability from ``"12.0"``, ``12.0``, ``"sm_120a"``, or ``(12, 0)``."""
    if compute_cap is None:
        return None
    if isinstance(compute_cap, tuple) and len(compute_cap) == 2:
        return int(compute_cap[0]), int(compute_cap[1])
    if isinstance(compute_cap, (int, float)):
        major = int(compute_cap)
        minor = int(round((float(compute_cap) - major) * 10))
        return major, minor
    text = str(compute_cap).strip()
    if not text:
        return None
    match_dot = _CAP_FLOAT_PATTERN.search(text)
    if match_dot:
        return int(match_dot.group(1)), int(match_dot.group(2))
    match_sm = _CAP_SM_PATTERN.match(text)
    if match_sm:
        return int(match_sm.group(1)), int(match_sm.group(2))
    return None


def resolve_dram_metrics(
    compute_cap: str | float | tuple[int, int] | None,
) -> tuple[str, str]:
    """Return ``(read_bytes_metric, write_bytes_metric)`` for the target GPU generation.

    GB202 / SM120+ uses ``dram__bytes_op_{read,write}.sum``; SM8x/SM90/SM100/SM103
    use ``dram__bytes_{read,write}.sum`` (per ``NVlabs/kda`` metric-names reference).
    """
    parsed = parse_compute_cap(compute_cap)
    if parsed is not None and parsed[0] >= 12:
        return ("dram__bytes_op_read.sum", "dram__bytes_op_write.sum")
    return ("dram__bytes_read.sum", "dram__bytes_write.sum")


def build_ncu_metric_list(
    preset: str,
    compute_cap: str | float | tuple[int, int] | None = None,
    custom_metrics: Sequence[str] | None = None,
) -> list[str]:
    """Return the explicit ``--metrics`` list for a preset (empty list for ``full``)."""
    if preset == "full":
        return []
    if preset == "custom":
        return [m.strip() for m in (custom_metrics or []) if m.strip()]
    read_metric, write_metric = resolve_dram_metrics(compute_cap)
    metrics = [
        "launch__grid_size",
        "launch__block_size",
        "launch__registers_per_thread",
        "launch__shared_mem_per_block",
        "gpu__time_duration.sum",
        "sm__cycles_elapsed.avg.per_second",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
        "sm__maximum_warps_per_active_cycle_pct",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "l1tex__t_sector_hit_rate.pct",
        "lts__t_sector_hit_rate.pct",
        read_metric,
        write_metric,
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
        "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
        "smsp__sass_inst_executed_op_local_ld.sum",
        "smsp__sass_inst_executed_op_local_st.sum",
    ]
    for reason in WARP_STALL_REASONS:
        metrics.append(f"smsp__average_warps_issue_stalled_{reason}_per_issue_active.ratio")
    return metrics


def parse_ncu_version(version_text: str | tuple[int, ...] | None) -> tuple[int, int, int] | None:
    """Parse an Nsight Compute version string or tuple into ``(major, minor, patch)``."""
    if version_text is None:
        return None
    if isinstance(version_text, tuple):
        if len(version_text) >= 2:
            patch = int(version_text[2]) if len(version_text) >= 3 else 0
            return int(version_text[0]), int(version_text[1]), patch
        return None
    text = str(version_text).strip()
    match = _NCU_VERSION_PATTERN.search(text)
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)
    fallback = re.search(r"(\d{4})\.(\d+)(?:\.(\d+))?", text)
    if fallback:
        return int(fallback.group(1)), int(fallback.group(2)), int(fallback.group(3) or 0)
    return None


def build_ncu_clock_args(
    ncu_version: str | tuple[int, ...] | None,
    host_clocks_locked: bool,
) -> list[str]:
    """Build ``--clock-control`` flags accounting for ``ncu 2026.1–2026.3+`` defaults.

    In Nsight Compute 2026.1–2026.3+, the default ``--clock-control`` is ``boost``,
    which overrides external ``nvidia-smi -lgc`` locks. Pass ``none`` when host clocks
    are already locked; otherwise pass ``base`` for reproducible comparisons.
    """
    _ = parse_ncu_version(ncu_version)
    if host_clocks_locked:
        return ["--clock-control", "none"]
    return ["--clock-control", "base"]


def sanitize_ncu_sections(
    sections: Sequence[str],
    ncu_version: str | tuple[int, ...] | None,
) -> list[str]:
    """Filter sections removed in ``ncu 2026.3+`` (e.g. ``PmSampling_WarpStates``)."""
    parsed = parse_ncu_version(ncu_version)
    remove_warp_states = parsed is not None and parsed[:2] >= (2026, 3)
    out: list[str] = []
    saw_pm_sampling = False
    replaced = False
    for sec in sections:
        clean = sec.strip()
        if not clean:
            continue
        if clean == "PmSampling":
            saw_pm_sampling = True
            out.append(clean)
        elif remove_warp_states and clean == "PmSampling_WarpStates":
            replaced = True
        else:
            out.append(clean)
    if replaced and not saw_pm_sampling:
        out.append("PmSampling")
    return out


def _parse_number(raw: str) -> float | None:
    text = raw.strip().replace(",", "")
    if not text or text.lower() in {"n/a", "na", "nan", "none", "null", "inf", "-inf"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _convert_time_to_us(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in {"ns", "nsec", "nsecond", "nanosecond", "nanoseconds"}:
        return value / 1_000.0
    if u in {"ms", "msec", "msecond", "millisecond", "milliseconds"}:
        return value * 1_000.0
    if u in {"s", "sec", "second", "seconds"}:
        return value * 1_000_000.0
    return value


def _convert_bytes(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in {"kbyte", "kbytes", "kb", "kilobyte", "kilobytes"}:
        return value * 1_000.0
    if u in {"kib", "kibyte", "kibytes"}:
        return value * 1_024.0
    if u in {"mbyte", "mbytes", "mb", "megabyte", "megabytes"}:
        return value * 1_000_000.0
    if u in {"mib", "mibyte", "mibytes"}:
        return value * (1_024.0**2)
    if u in {"gbyte", "gbytes", "gb", "gigabyte", "gigabytes"}:
        return value * 1_000_000_000.0
    if u in {"gib", "gibyte", "gibytes"}:
        return value * (1_024.0**3)
    return value


def _convert_freq_to_mhz(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in {"hz", "cycle/second", "cycle/s"}:
        return value / 1_000_000.0
    if u in {"khz", "cycle/msecond", "cycle/ms"}:
        return value / 1_000.0
    if u in {"ghz", "cycle/nsecond", "cycle/ns"}:
        return value * 1_000.0
    return value


def _strip_ncu_banners(text: str) -> list[str]:
    cleaned: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("==PROF==") or stripped.startswith("==WARNING=="):
            continue
        if stripped.startswith("==ERROR==") or stripped.startswith("==DISCONNECTED=="):
            continue
        cleaned.append(line)
    return cleaned


def _lookup_metric(
    metrics: dict[str, tuple[float | None, str]],
    *candidates: str,
) -> tuple[float | None, str]:
    for name in candidates:
        if name in metrics and metrics[name][0] is not None:
            return metrics[name]
    return None, ""


def _record_from_metric_map(
    kernel_name: str,
    metrics: dict[str, tuple[float | None, str]],
    raw_metrics: dict[str, float | str],
    compute_cap: str | float | tuple[int, int] | None,
) -> KernelProfileRecord:
    read_primary, write_primary = resolve_dram_metrics(compute_cap)
    read_candidates = (read_primary, *DRAM_METRIC_ALIASES.get(read_primary, ()))
    write_candidates = (write_primary, *DRAM_METRIC_ALIASES.get(write_primary, ()))

    dur_val, dur_unit = _lookup_metric(metrics, "gpu__time_duration.sum")
    duration_us = _convert_time_to_us(dur_val, dur_unit) if dur_val is not None else None

    clk_val, clk_unit = _lookup_metric(
        metrics,
        "sm__cycles_elapsed.avg.per_second",
        "sm__cycles_elapsed.avg.per_nsecond",
    )
    sm_clock_mhz = _convert_freq_to_mhz(clk_val, clk_unit) if clk_val is not None else None

    dram_read_val, dram_read_unit = _lookup_metric(metrics, *read_candidates)
    dram_bytes_read = (
        _convert_bytes(dram_read_val, dram_read_unit) if dram_read_val is not None else None
    )

    dram_write_val, dram_write_unit = _lookup_metric(metrics, *write_candidates)
    dram_bytes_write = (
        _convert_bytes(dram_write_val, dram_write_unit) if dram_write_val is not None else None
    )

    sm_pct, _ = _lookup_metric(metrics, "sm__throughput.avg.pct_of_peak_sustained_elapsed")
    dram_pct, _ = _lookup_metric(metrics, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed")
    mem_pct, _ = _lookup_metric(
        metrics, "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
    )
    l1_hit, _ = _lookup_metric(metrics, "l1tex__t_sector_hit_rate.pct")
    l2_hit, _ = _lookup_metric(metrics, "lts__t_sector_hit_rate.pct")
    occ_val, _ = _lookup_metric(metrics, "sm__warps_active.avg.pct_of_peak_sustained_active")
    theo_occ, _ = _lookup_metric(metrics, "sm__maximum_warps_per_active_cycle_pct")

    block_val, _ = _lookup_metric(metrics, "launch__block_size")
    grid_val, _ = _lookup_metric(metrics, "launch__grid_size")
    regs_val, _ = _lookup_metric(metrics, "launch__registers_per_thread")
    smem_val, smem_unit = _lookup_metric(metrics, "launch__shared_mem_per_block")
    smem_bytes = (
        int(round(_convert_bytes(smem_val, smem_unit))) if smem_val is not None else None
    )

    loc_ld, _ = _lookup_metric(metrics, "smsp__sass_inst_executed_op_local_ld.sum")
    loc_st, _ = _lookup_metric(metrics, "smsp__sass_inst_executed_op_local_st.sum")
    local_mem_insts: float | None = None
    if loc_ld is not None or loc_st is not None:
        local_mem_insts = (loc_ld or 0.0) + (loc_st or 0.0)

    stall_ratios: dict[str, float] = {}
    for metric_name, (val, unit) in metrics.items():
        if val is None:
            continue
        match = _STALL_METRIC_PATTERN.match(metric_name)
        if not match:
            continue
        reason = match.group(1)
        if reason == "selected":
            continue
        stall_ratios[reason] = val / 100.0 if unit.strip() == "%" else val

    return KernelProfileRecord(
        kernel_name=kernel_name,
        block_size=int(round(block_val)) if block_val is not None else None,
        grid_size=int(round(grid_val)) if grid_val is not None else None,
        duration_us=duration_us,
        sm_clock_mhz=sm_clock_mhz,
        dram_throughput_pct=dram_pct,
        sm_throughput_pct=sm_pct,
        compute_memory_throughput_pct=mem_pct,
        dram_bytes_read=dram_bytes_read,
        dram_bytes_write=dram_bytes_write,
        l1_hit_rate_pct=l1_hit,
        l2_hit_rate_pct=l2_hit,
        occupancy_pct=occ_val,
        theoretical_occupancy_pct=theo_occ,
        registers_per_thread=int(round(regs_val)) if regs_val is not None else None,
        shared_mem_per_block_bytes=smem_bytes,
        local_mem_insts=local_mem_insts,
        warp_stall_ratios=stall_ratios,
        raw_metrics=raw_metrics,
        launch_count=1,
    )


def _is_units_row(row: list[str], id_idx: int) -> bool:
    if not row:
        return False
    id_val = row[id_idx].strip() if id_idx < len(row) else ""
    if id_val == "":
        return True
    return not id_val.isdigit() and any(
        u in " ".join(row).lower() for u in ("usecond", "nsecond", "byte", "%", "cycle", "inst")
    )


def _parse_wide_csv(
    headers: list[str],
    rows: list[list[str]],
    compute_cap: str | float | tuple[int, int] | None,
) -> list[KernelProfileRecord]:
    idx_map = {h.strip(): i for i, h in enumerate(headers)}
    kernel_idx = idx_map.get("Kernel Name", -1)
    id_idx = idx_map.get("ID", 0)
    if kernel_idx < 0 or not rows:
        return []

    units_row: list[str] = []
    data_rows = rows
    if _is_units_row(rows[0], id_idx):
        units_row = rows[0]
        data_rows = rows[1:]

    meta_cols = {
        "ID",
        "Process ID",
        "Process Name",
        "Host Name",
        "Kernel Name",
        "Context",
        "Stream",
        "Section Name",
        "Rule Name",
        "Rule Type",
        "Estimated Speedup Type",
        "Estimated Speedup",
    }

    records: list[KernelProfileRecord] = []
    for row in data_rows:
        if kernel_idx >= len(row):
            continue
        kname = row[kernel_idx].strip()
        if not kname:
            continue
        metrics: dict[str, tuple[float | None, str]] = {}
        raw_metrics: dict[str, float | str] = {}
        for col_idx, raw_header in enumerate(headers):
            header = raw_header.strip()
            if not header or header in meta_cols or col_idx >= len(row):
                continue
            cell = row[col_idx].strip()
            unit = units_row[col_idx].strip() if col_idx < len(units_row) else ""
            num = _parse_number(cell)
            if num is not None:
                metrics[header] = (num, unit)
                raw_metrics[header] = num
            elif cell:
                raw_metrics[header] = cell

        block_col = idx_map.get("Block Size")
        if block_col is not None and block_col < len(row):
            val = _parse_number(row[block_col])
            if val is not None:
                metrics.setdefault("launch__block_size", (val, ""))
        grid_col = idx_map.get("Grid Size")
        if grid_col is not None and grid_col < len(row):
            val = _parse_number(row[grid_col])
            if val is not None:
                metrics.setdefault("launch__grid_size", (val, ""))

        records.append(_record_from_metric_map(kname, metrics, raw_metrics, compute_cap))
    return records


def _parse_long_csv(
    headers: list[str],
    rows: list[list[str]],
    compute_cap: str | float | tuple[int, int] | None,
) -> list[KernelProfileRecord]:
    idx_map = {h.strip(): i for i, h in enumerate(headers)}
    id_idx = idx_map.get("ID", 0)
    kernel_idx = idx_map["Kernel Name"]
    metric_idx = idx_map["Metric Name"]
    unit_idx = idx_map.get("Metric Unit", -1)
    value_idx = idx_map["Metric Value"]

    grouped: dict[tuple[str, str], dict[str, tuple[float | None, str]]] = {}
    raw_grouped: dict[tuple[str, str], dict[str, float | str]] = {}
    order: list[tuple[str, str]] = []
    for row in rows:
        if max(kernel_idx, metric_idx, value_idx) >= len(row):
            continue
        rid = row[id_idx].strip() if id_idx < len(row) else "0"
        kname = row[kernel_idx].strip()
        mname = row[metric_idx].strip()
        if not kname or not mname:
            continue
        key = (rid, kname)
        if key not in grouped:
            grouped[key] = {}
            raw_grouped[key] = {}
            order.append(key)
        unit = row[unit_idx].strip() if 0 <= unit_idx < len(row) else ""
        cell = row[value_idx].strip()
        num = _parse_number(cell)
        if num is not None:
            grouped[key][mname] = (num, unit)
            raw_grouped[key][mname] = num
        elif cell:
            raw_grouped[key][mname] = cell

    return [
        _record_from_metric_map(kname, grouped[(rid, kname)], raw_grouped[(rid, kname)], compute_cap)
        for rid, kname in order
    ]


def parse_ncu_csv(
    csv_text: str,
    compute_cap: str | float | tuple[int, int] | None = None,
) -> list[KernelProfileRecord]:
    """Parse ``ncu --csv --page raw`` (wide) or ``--page details`` (long) output."""
    lines = _strip_ncu_banners(csv_text)
    header_pos: int | None = None
    for idx, line in enumerate(lines):
        if "Kernel Name" in line and "," in line:
            header_pos = idx
            break
    if header_pos is None:
        return []

    reader = csv.reader(io.StringIO("\n".join(lines[header_pos:])))
    all_rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not all_rows:
        return []
    headers = all_rows[0]
    data_rows = all_rows[1:]
    header_set = {h.strip() for h in headers}
    if {"Kernel Name", "Metric Name", "Metric Value"}.issubset(header_set):
        return _parse_long_csv(headers, data_rows, compute_cap)
    return _parse_wide_csv(headers, data_rows, compute_cap)


def parse_nsys_stats_csv(output_text: str) -> list[KernelProfileRecord]:
    """Parse ``nsys stats --report cuda_gpu_kern_sum --format csv`` output."""
    lines = output_text.splitlines()
    header_pos: int | None = None
    for idx, line in enumerate(lines):
        if "Time (%)" in line and "Name" in line and "," in line:
            header_pos = idx
            break
    if header_pos is None:
        return []

    reader = csv.reader(io.StringIO("\n".join(lines[header_pos:])))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        return []
    headers = [h.strip() for h in rows[0]]
    idx_map = {h: i for i, h in enumerate(headers)}
    name_idx = idx_map.get("Name", -1)
    if name_idx < 0:
        return []

    total_time_col = next(
        (h for h in headers if h.startswith("Total Time")),
        None,
    )
    inst_col = idx_map.get("Instances", -1)

    records: list[KernelProfileRecord] = []
    for row in rows[1:]:
        if name_idx >= len(row):
            continue
        kname = row[name_idx].strip()
        if not kname:
            continue
        duration_us: float | None = None
        if total_time_col is not None:
            col_i = idx_map[total_time_col]
            if col_i < len(row):
                raw_val = _parse_number(row[col_i])
                if raw_val is not None:
                    unit_match = re.search(r"\(([^)]+)\)", total_time_col)
                    unit = unit_match.group(1) if unit_match else "ns"
                    duration_us = _convert_time_to_us(raw_val, unit)
        launches = 1
        if 0 <= inst_col < len(row):
            inst_val = _parse_number(row[inst_col])
            if inst_val is not None:
                launches = max(1, int(round(inst_val)))
        records.append(
            KernelProfileRecord(
                kernel_name=kname,
                duration_us=duration_us,
                launch_count=launches,
            )
        )
    return records
