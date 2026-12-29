# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""AMD ``rocprofv3`` profiling bridge, CSV/JSON parsers, and Roofline hotspot ranking."""

from __future__ import annotations

import csv
import io
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from kernelforge.executors.base import BaseExecutor
from kernelforge.profiler.scanner import ScanHotspot

DEFAULT_ROCPROFV3_COUNTERS: tuple[str, ...] = (
    "VALUUtilization",
    "SALUUtilization",
    "MemUnitBusy",
    "MemUnitStalled",
    "VALUStall",
    "LDSBankConflict",
    "L2CacheHit",
    "FETCH_SIZE",
    "WRITE_SIZE",
    "WavefrontOccupancy",
)

ROCM_STALL_ACTION_MAP: dict[str, str] = {
    "mem_unit_stalled": (
        "Memory-unit stalled: widen global loads to 128-bit (float4/uint4), improve "
        "coalescing across Wave64/Wave32 lanes, or increase waves-in-flight."
    ),
    "valu_stall": (
        "VALU pipeline stalled: interleave independent MFMA/WMMA or FMA chains, "
        "reduce RAW dependency latency, and check instruction scheduling."
    ),
    "lds_bank_conflict": (
        "LDS bank conflicts detected: pad or swizzle 64 KB LDS tile strides so "
        "concurrent lanes avoid hitting the same 32-bank modulo slot."
    ),
    "low_occupancy": (
        "Low wave occupancy: lower VGPR/SGPR footprint or LDS allocation per "
        "workgroup to raise resident wavefronts per CU/WGP."
    ),
    "hbm_bandwidth": (
        "Bandwidth-bound kernel: fuse adjacent memory passes, lower precision/pack "
        "weights, or stage reused operands inside LDS / Infinity Cache / L2."
    ),
    "unknown": (
        "Collect additional rocprofv3 hardware counter passes (VALUUtilization, "
        "MemUnitStalled, LDSBankConflict, FETCH_SIZE, WRITE_SIZE) to isolate stalls."
    ),
}


class RocmProfilerError(RuntimeError):
    """Raised when ``rocprofv3`` execution or counter collection fails."""


class RocmKernelRecord(BaseModel):
    """Normalized ``rocprofv3`` dispatch and counter record for one kernel invocation."""

    kernel_name: str
    duration_us: float | None = None
    valu_utilization_pct: float | None = None
    salu_utilization_pct: float | None = None
    vmem_utilization_pct: float | None = None
    lds_utilization_pct: float | None = None
    mem_stall_ratio: float | None = None
    valu_stall_ratio: float | None = None
    lds_bank_conflicts: float | None = None
    wave_occupancy_pct: float | None = None
    vgpr_count: int | None = None
    agpr_count: int | None = None
    sgpr_count: int | None = None
    lds_block_bytes: int | None = None
    scratch_bytes: int | None = None
    hbm_read_bytes: float | None = None
    hbm_write_bytes: float | None = None
    l2_hit_rate_pct: float | None = None
    workgroup_size: int | None = None
    grid_size: int | None = None
    dispatch_id: int | None = None
    raw_metrics: dict[str, float | str] = Field(default_factory=dict)
    launch_count: int = 1


class RocmProfilerResult(BaseModel):
    """Result returned by :meth:`RocmProfilerBridge.profile_rocprofv3`."""

    records: list[RocmKernelRecord] = Field(default_factory=list)
    hotspots: list[ScanHotspot] = Field(default_factory=list)
    raw_output: str = ""
    command: str = ""
    executor_name: str = ""
    output_format: str = "csv"
    counters: list[str] = Field(default_factory=list)
    report_path: str | None = None


def _parse_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip().replace(",", "")
    if not text or text.lower() in {"n/a", "na", "none", "null", "nan", "inf", "-inf"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_int(raw: Any) -> int | None:
    val = _parse_float(raw)
    return int(round(val)) if val is not None else None


def _normalize_pct(val: float | None) -> float | None:
    if val is None:
        return None
    return max(0.0, min(100.0, val))


def _normalize_ratio(val: float | None) -> float | None:
    if val is None:
        return None
    if val > 1.0 and val <= 100.0:
        return val / 100.0
    return max(0.0, val)


def _convert_counter_bytes(value: float | None, counter_name: str, unit_hint: str = "") -> float | None:
    if value is None:
        return None
    unit = unit_hint.strip().lower()
    if not unit:
        # In rocprof/rocprofv3, FETCH_SIZE and WRITE_SIZE default to KiB (1024 B) unless suffixed.
        upper = counter_name.upper()
        if upper in {"FETCH_SIZE", "WRITE_SIZE"}:
            return value * 1024.0
        return value
    if unit in {"b", "byte", "bytes"}:
        return value
    if unit in {"kb", "kbyte", "kbytes", "kib", "kibyte", "kibytes"}:
        return value * 1024.0
    if unit in {"mb", "mbyte", "mbytes", "mib", "mibyte", "mibytes"}:
        return value * (1024.0**2)
    if unit in {"gb", "gbyte", "gbytes", "gib", "gibyte", "gibytes"}:
        return value * (1024.0**3)
    return value


def _extract_product(mapping: Mapping[str, Any], keys: tuple[str, str, str]) -> int | None:
    vals = [_parse_int(mapping.get(k)) for k in keys]
    if all(v is None for v in vals):
        return None
    prod = 1
    for v in vals:
        if v is not None and v > 0:
            prod *= v
    return prod


def _extract_duration_us(mapping: Mapping[str, Any]) -> float | None:
    lower_map = {str(k).strip().lower(): v for k, v in mapping.items()}
    for key, scale in (
        ("duration_us", 1.0),
        ("duration_ns", 1e-3),
        ("duration_ms", 1e3),
        ("average_duration_ns", 1e-3),
        ("total_duration_ns", 1e-3),
    ):
        val = _parse_float(lower_map.get(key))
        if val is not None and val >= 0.0:
            return val * scale

    start_ns = _parse_float(
        lower_map.get("start_timestamp")
        or lower_map.get("begin_timestamp")
        or lower_map.get("start_ns")
        or lower_map.get("begin_ns")
    )
    end_ns = _parse_float(
        lower_map.get("end_timestamp")
        or lower_map.get("finish_timestamp")
        or lower_map.get("end_ns")
    )
    if start_ns is not None and end_ns is not None and end_ns >= start_ns:
        return (end_ns - start_ns) / 1000.0
    return None


def _apply_named_counter(record: RocmKernelRecord, name: str, raw_val: Any, unit: str = "") -> None:
    clean = name.strip()
    if not clean:
        return
    num = _parse_float(raw_val)
    if num is not None:
        record.raw_metrics[clean] = num
    elif raw_val is not None and str(raw_val).strip():
        record.raw_metrics[clean] = str(raw_val).strip()

    low = clean.lower()
    if low in {"valuutilization", "valu_utilization", "valu_utilization_pct", "valu_busy"}:
        record.valu_utilization_pct = _normalize_pct(num)
    elif low in {"saluutilization", "salu_utilization", "salu_utilization_pct", "salubusy", "salu_busy"}:
        record.salu_utilization_pct = _normalize_pct(num)
    elif low in {"memunitbusy", "vmemutilization", "vmem_utilization", "vmem_utilization_pct", "vmem_busy"}:
        record.vmem_utilization_pct = _normalize_pct(num)
    elif low in {"ldsutilization", "lds_utilization", "lds_utilization_pct", "lds_busy"}:
        record.lds_utilization_pct = _normalize_pct(num)
    elif low in {"memunitstalled", "mem_stall_ratio", "vmem_stall_ratio", "mem_stalled_pct"}:
        record.mem_stall_ratio = _normalize_ratio(num)
    elif low in {"valustall", "valu_stall", "valu_stall_ratio", "valu_stalled_pct"}:
        record.valu_stall_ratio = _normalize_ratio(num)
    elif low in {"ldsbankconflict", "lds_bank_conflict", "lds_bank_conflicts"}:
        record.lds_bank_conflicts = num
    elif low in {"wavefrontoccupancy", "wave_occupancy", "wave_occupancy_pct", "occupancy_pct", "occupancy"}:
        record.wave_occupancy_pct = _normalize_pct(num)
    elif low in {"vgpr_count", "vgprs", "arch_vgpr_count"}:
        record.vgpr_count = _parse_int(num)
    elif low in {"accum_vgpr_count", "agpr_count", "agprs"}:
        record.agpr_count = _parse_int(num)
    elif low in {"sgpr_count", "sgprs"}:
        record.sgpr_count = _parse_int(num)
    elif low in {"lds_block_size", "lds_size", "lds_bytes", "group_segment_size"}:
        record.lds_block_bytes = _parse_int(num)
    elif low in {"scratch_size", "scratch_bytes", "private_segment_size"}:
        record.scratch_bytes = _parse_int(num)
    elif low in {"fetch_size", "hbm_read_bytes", "dram_read_bytes", "read_bytes"}:
        record.hbm_read_bytes = _convert_counter_bytes(num, clean, unit)
    elif low in {"write_size", "hbm_write_bytes", "dram_write_bytes", "write_bytes"}:
        record.hbm_write_bytes = _convert_counter_bytes(num, clean, unit)
    elif low in {"l2cachehit", "l2_hit_rate", "l2_hit_rate_pct", "tcc_hit_rate"}:
        record.l2_hit_rate_pct = _normalize_pct(num)


def _record_from_mapping(row: Mapping[str, Any]) -> RocmKernelRecord | None:
    # Handle nested dispatch_info / kernel_info objects found in rocprofiler-sdk JSON.
    merged: dict[str, Any] = dict(row)
    for nested_key in ("dispatch_info", "kernel_info", "counters", "metrics"):
        nested = row.get(nested_key)
        if isinstance(nested, Mapping):
            for nk, nv in nested.items():
                merged.setdefault(str(nk), nv)

    lower_map = {str(k).strip().lower(): (str(k).strip(), v) for k, v in merged.items()}

    def _get(*keys: str) -> Any:
        for key in keys:
            pair = lower_map.get(key.lower())
            if pair is not None and pair[1] is not None and str(pair[1]).strip() != "":
                return pair[1]
        return None

    kernel_name_raw = _get("Kernel_Name", "kernel_name", "name", "Name")
    if kernel_name_raw is None:
        return None
    kernel_name = str(kernel_name_raw).strip()
    if not kernel_name:
        return None

    duration_us = _extract_duration_us(merged)
    wg_nested = merged.get("workgroup_size")
    if isinstance(wg_nested, Mapping):
        wg_size = _extract_product(wg_nested, ("x", "y", "z"))
    else:
        wg_size = _parse_int(_get("workgroup_size", "Workgroup_Size"))
        if wg_size is None:
            wg_size = _extract_product(
                {str(k).lower(): v for k, v in merged.items()},
                ("workgroup_size_x", "workgroup_size_y", "workgroup_size_z"),
            )

    grid_nested = merged.get("grid_size")
    if isinstance(grid_nested, Mapping):
        grid_size = _extract_product(grid_nested, ("x", "y", "z"))
    else:
        grid_size = _parse_int(_get("grid_size", "Grid_Size"))
        if grid_size is None:
            grid_size = _extract_product(
                {str(k).lower(): v for k, v in merged.items()},
                ("grid_size_x", "grid_size_y", "grid_size_z"),
            )

    dispatch_id = _parse_int(_get("Dispatch_Id", "dispatch_id", "Correlation_Id", "correlation_id"))
    rec = RocmKernelRecord(
        kernel_name=kernel_name,
        duration_us=duration_us,
        workgroup_size=wg_size,
        grid_size=grid_size,
        dispatch_id=dispatch_id,
    )

    meta_keys = {
        "kind",
        "agent_id",
        "queue_id",
        "stream_id",
        "thread_id",
        "dispatch_id",
        "kernel_id",
        "kernel_name",
        "name",
        "correlation_id",
        "start_timestamp",
        "end_timestamp",
        "begin_timestamp",
        "finish_timestamp",
        "start_ns",
        "end_ns",
        "begin_ns",
        "duration_us",
        "duration_ns",
        "duration_ms",
        "workgroup_size",
        "workgroup_size_x",
        "workgroup_size_y",
        "workgroup_size_z",
        "grid_size",
        "grid_size_x",
        "grid_size_y",
        "grid_size_z",
        "dispatch_info",
        "kernel_info",
        "counters",
        "metrics",
    }

    for key, val in merged.items():
        clean_key = str(key).strip()
        if clean_key.lower() in meta_keys:
            if clean_key.lower() in {
                "vgpr_count",
                "accum_vgpr_count",
                "sgpr_count",
                "lds_block_size",
                "scratch_size",
            }:
                _apply_named_counter(rec, clean_key, val)
            continue
        _apply_named_counter(rec, clean_key, val)

    return rec


def _strip_rocprof_banners(csv_text: str) -> list[str]:
    lines: list[str] = []
    for line in csv_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("I20", "W20", "E20", "ROCPROF", "===")):
            continue
        lines.append(line)
    return lines


def parse_rocprofv3_csv(csv_text: str) -> list[RocmKernelRecord]:
    """Parse ``rocprofv3`` wide kernel-trace CSV or long counter-collection CSV."""
    lines = _strip_rocprof_banners(csv_text)
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        low = line.lower()
        if "," in line and ("kernel_name" in low or "name" in low):
            header_idx = idx
            break
    if header_idx is None:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    if not reader.fieldnames:
        return []
    field_set = {f.strip().lower() for f in reader.fieldnames if f}

    # Long counter format emitted by `rocprofv3 --pmc ... --output-format csv`:
    # Dispatch_Id,Kernel_Name,...,Counter_Name,Counter_Value
    if "counter_name" in field_set and "counter_value" in field_set:
        grouped: dict[tuple[str, str], RocmKernelRecord] = {}
        order: list[tuple[str, str]] = []
        for raw_row in reader:
            row = {str(k).strip(): v for k, v in raw_row.items() if k is not None}
            low_row = {k.lower(): v for k, v in row.items()}
            kname = str(low_row.get("kernel_name") or low_row.get("name") or "").strip()
            if not kname:
                continue
            did = str(low_row.get("dispatch_id") or low_row.get("correlation_id") or "0").strip()
            key = (did, kname)
            if key not in grouped:
                rec = _record_from_mapping(row)
                if rec is None:
                    continue
                grouped[key] = rec
                order.append(key)
            cname = str(low_row.get("counter_name") or "").strip()
            cval = low_row.get("counter_value")
            cunit = str(low_row.get("counter_unit") or low_row.get("unit") or "").strip()
            _apply_named_counter(grouped[key], cname, cval, cunit)
        return [grouped[key] for key in order]

    # Wide kernel-trace format emitted by `rocprofv3 --kernel-trace --output-format csv`.
    records: list[RocmKernelRecord] = []
    for raw_row in reader:
        row = {str(k).strip(): v for k, v in raw_row.items() if k is not None}
        rec = _record_from_mapping(row)
        if rec is not None:
            records.append(rec)
    return records


def _extract_json_dispatch_items(obj: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if isinstance(obj, list):
        for elem in obj:
            items.extend(_extract_json_dispatch_items(elem))
        return items
    if not isinstance(obj, Mapping):
        return items

    dispatch_info = obj.get("dispatch_info")
    kernel_info = obj.get("kernel_info")
    has_kernel_name = (
        any(k in obj for k in ("kernel_name", "Kernel_Name"))
        or (isinstance(dispatch_info, Mapping) and any(k in dispatch_info for k in ("kernel_name", "Kernel_Name", "name")))
        or (isinstance(kernel_info, Mapping) and any(k in kernel_info for k in ("kernel_name", "Kernel_Name", "name")))
    )
    if has_kernel_name and any(
        k in obj
        for k in (
            "start_timestamp",
            "Start_Timestamp",
            "end_timestamp",
            "End_Timestamp",
            "duration_us",
            "duration_ns",
            "VALUUtilization",
            "valu_utilization_pct",
            "vgpr_count",
            "VGPR_Count",
            "counter_records",
            "counters",
        )
    ):
        items.append(dict(obj))
        return items

    for key in (
        "rocprofiler-sdk-tool",
        "buffer_records",
        "kernel_dispatch",
        "kernel_traces",
        "records",
        "kernels",
        "dispatches",
    ):
        child = obj.get(key)
        if child is not None:
            items.extend(_extract_json_dispatch_items(child))
    return items


def parse_rocprofv3_json(data: str | Mapping[str, Any] | Sequence[Any]) -> list[RocmKernelRecord]:
    """Parse ``rocprofv3 --output-format json`` payload (string or decoded JSON)."""
    parsed: Any = json.loads(data) if isinstance(data, str) else data
    raw_items = _extract_json_dispatch_items(parsed)
    records: list[RocmKernelRecord] = []
    for item in raw_items:
        rec = _record_from_mapping(item)
        if rec is None:
            continue
        counter_records = item.get("counter_records")
        if isinstance(counter_records, Sequence) and not isinstance(counter_records, (str, bytes)):
            for entry in counter_records:
                if not isinstance(entry, Mapping):
                    continue
                cname = str(entry.get("name") or entry.get("counter_name") or "").strip()
                cval = entry.get("value") if "value" in entry else entry.get("counter_value")
                cunit = str(entry.get("unit") or "").strip()
                _apply_named_counter(rec, cname, cval, cunit)
        records.append(rec)
    return records


def _weighted_avg(pairs: list[tuple[float, float]]) -> float:
    if not pairs:
        return 0.0
    total_w = sum(w for _, w in pairs if w > 0.0)
    if total_w > 0.0:
        return sum(v * w for v, w in pairs if w > 0.0) / total_w
    return sum(v for v, _ in pairs) / len(pairs)


def _derive_rocm_actions(
    *,
    dram_pct: float,
    cu_pct: float,
    dominant_stall: str,
    vgprs: int | None,
    occupancy_pct: float | None,
    lds_conflicts: float,
    is_unified_memory_apu: bool,
) -> list[str]:
    actions: list[str] = []
    if cu_pct >= 70.0 and dram_pct < 50.0:
        actions.append(
            "Compute-bound profile: target MFMA (CDNA) or WMMA (RDNA3/4) instruction density and ILP."
        )
    elif dram_pct >= 70.0 and cu_pct < 50.0:
        mem_kind = "LPDDR5X unified memory" if is_unified_memory_apu else "HBM/VRAM"
        actions.append(
            f"Memory-bandwidth-bound ({mem_kind}): reduce bytes transferred via fusion, quantization, or LDS/L2 reuse."
        )
    elif cu_pct < 40.0 and dram_pct < 40.0:
        actions.append(
            "Low CU and memory utilization: improve latency hiding, workgroup sizing, or fuse short dispatches."
        )

    stall_hint = ROCM_STALL_ACTION_MAP.get(dominant_stall)
    if stall_hint:
        actions.append(stall_hint)
    if lds_conflicts > 0.0:
        actions.append(
            f"Eliminate {lds_conflicts:.0f} LDS bank conflict(s) using padded or swizzled 64 KB LDS tile layouts."
        )
    if vgprs is not None and vgprs >= 128:
        actions.append(
            f"High VGPR count ({vgprs}/thread): tighten launch bounds or shrink accumulator state to keep waves resident."
        )
    if occupancy_pct is not None and occupancy_pct < 25.0:
        actions.append(
            f"Low wave occupancy ({occupancy_pct:.1f}%): balance VGPR/SGPR counts and LDS bytes per workgroup."
        )
    return actions


def rank_rocm_hotspots(
    records: Sequence[RocmKernelRecord],
    *,
    peak_bw_gb_s: float = 0.0,
    peak_tflops: float = 0.0,
    top_n: int = 8,
    min_headroom_pct: float = 5.0,
    is_unified_memory_apu: bool = False,
) -> list[ScanHotspot]:
    """Aggregate ``RocmKernelRecord`` entries and rank them via Roofline headroom."""
    del peak_tflops  # Reserved for future per-kernel FLOP annotations.
    if not records or top_n <= 0:
        return []

    grouped: dict[str, list[RocmKernelRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.kernel_name].append(rec)

    totals_by_kernel = {
        name: sum(r.duration_us or 0.0 for r in group) for name, group in grouped.items()
    }
    grand_total_us = sum(totals_by_kernel.values())

    hotspots: list[ScanHotspot] = []
    for kernel_name, group in grouped.items():
        total_time_us = totals_by_kernel[kernel_name]
        time_share_pct = (100.0 * total_time_us / grand_total_us) if grand_total_us > 0.0 else 0.0

        dram_pairs: list[tuple[float, float]] = []
        cu_pairs: list[tuple[float, float]] = []
        occ_pairs: list[tuple[float, float]] = []
        mem_stall_pairs: list[tuple[float, float]] = []
        valu_stall_pairs: list[tuple[float, float]] = []
        lds_conflicts_total = 0.0

        for rec in group:
            w = rec.duration_us or 0.0
            mem_bytes = (rec.hbm_read_bytes or 0.0) + (rec.hbm_write_bytes or 0.0)
            if peak_bw_gb_s > 0.0 and mem_bytes > 0.0 and rec.duration_us and rec.duration_us > 0.0:
                achieved_gb_s = mem_bytes / (rec.duration_us * 1e-6) / 1e9
                dram_pairs.append((min(100.0, 100.0 * achieved_gb_s / peak_bw_gb_s), w))
            elif rec.vmem_utilization_pct is not None:
                dram_pairs.append((rec.vmem_utilization_pct, w))

            util_candidates = [
                u
                for u in (
                    rec.valu_utilization_pct,
                    rec.salu_utilization_pct,
                    rec.lds_utilization_pct,
                )
                if u is not None
            ]
            if util_candidates:
                cu_pairs.append((max(util_candidates), w))

            if rec.wave_occupancy_pct is not None:
                occ_pairs.append((rec.wave_occupancy_pct, w))
            if rec.mem_stall_ratio is not None:
                mem_stall_pairs.append((rec.mem_stall_ratio, w))
            if rec.valu_stall_ratio is not None:
                valu_stall_pairs.append((rec.valu_stall_ratio, w))
            if rec.lds_bank_conflicts is not None:
                lds_conflicts_total += rec.lds_bank_conflicts

        dram_pct = _weighted_avg(dram_pairs)
        cu_pct = _weighted_avg(cu_pairs)
        occ_pct = _weighted_avg(occ_pairs) if occ_pairs else None
        vgpr_candidates = [r.vgpr_count for r in group if r.vgpr_count is not None]
        vgprs = max(vgpr_candidates) if vgpr_candidates else None

        peak_util = max(dram_pct, cu_pct)
        headroom_pct = max(0.0, 100.0 - peak_util)
        if headroom_pct < min_headroom_pct:
            continue

        priority_score = max(0.0, time_share_pct * (1.0 - peak_util / 100.0))

        stall_scores: dict[str, float] = {}
        if mem_stall_pairs:
            stall_scores["mem_unit_stalled"] = _weighted_avg(mem_stall_pairs)
        if valu_stall_pairs:
            stall_scores["valu_stall"] = _weighted_avg(valu_stall_pairs)
        if lds_conflicts_total > 0.0:
            stall_scores["lds_bank_conflict"] = min(1.0, lds_conflicts_total / 100.0)
        if occ_pct is not None and occ_pct < 25.0:
            stall_scores["low_occupancy"] = (25.0 - occ_pct) / 25.0
        dominant_stall = (
            max(stall_scores.items(), key=lambda item: item[1])[0]
            if stall_scores
            else ("hbm_bandwidth" if dram_pct >= 70.0 else "unknown")
        )

        actions = _derive_rocm_actions(
            dram_pct=dram_pct,
            cu_pct=cu_pct,
            dominant_stall=dominant_stall,
            vgprs=vgprs,
            occupancy_pct=occ_pct,
            lds_conflicts=lds_conflicts_total,
            is_unified_memory_apu=is_unified_memory_apu,
        )
        hotspots.append(
            ScanHotspot(
                kernel_name=kernel_name,
                total_time_us=round(total_time_us, 4),
                time_share_pct=round(time_share_pct, 4),
                dram_pct=round(dram_pct, 2),
                sm_pct=round(cu_pct, 2),
                headroom_pct=round(headroom_pct, 2),
                priority_score=round(priority_score, 4),
                dominant_stall=dominant_stall,
                registers=vgprs,
                occupancy_pct=round(occ_pct, 2) if occ_pct is not None else None,
                recommended_actions=actions,
            )
        )

    hotspots.sort(key=lambda h: (h.priority_score, h.total_time_us), reverse=True)
    return hotspots[:top_n]


class RocmProfilerBridge:
    """Execute ``rocprofv3`` on an executor and rank hotspots using Roofline utilization."""

    def __init__(
        self,
        *,
        rocprof_path: str = "rocprofv3",
        default_counters: Sequence[str] | None = None,
        peak_bw_gb_s: float = 0.0,
        is_unified_memory_apu: bool = False,
    ) -> None:
        self.rocprof_path = rocprof_path
        self.default_counters = tuple(default_counters or DEFAULT_ROCPROFV3_COUNTERS)
        self.peak_bw_gb_s = peak_bw_gb_s
        self.is_unified_memory_apu = is_unified_memory_apu

    def build_rocprofv3_command(
        self,
        target_cmd: Sequence[str],
        *,
        output_format: str = "csv",
        output_dir: str | None = None,
        output_file: str = "kf_rocprof",
        counters: Sequence[str] | None = None,
        kernel_trace: bool = True,
    ) -> list[str]:
        """Construct the ``rocprofv3`` argv vector."""
        fmt = output_format.strip().lower()
        if fmt not in {"csv", "json"}:
            raise ValueError(f"Unsupported rocprofv3 output format {output_format!r} (use 'csv' or 'json').")
        cmd = [self.rocprof_path]
        if kernel_trace:
            cmd.append("--kernel-trace")
        selected = list(self.default_counters if counters is None else counters)
        if selected:
            cmd.extend(["--pmc", *selected])
        cmd.extend(["--output-format", fmt, "-o", output_file])
        if output_dir:
            cmd.extend(["-d", output_dir])
        cmd.append("--")
        cmd.extend(str(part) for part in target_cmd)
        return cmd

    def rank_hotspots(
        self,
        records: Sequence[RocmKernelRecord],
        *,
        peak_bw_gb_s: float | None = None,
        top_n: int = 8,
        min_headroom_pct: float = 5.0,
    ) -> list[ScanHotspot]:
        """Rank parsed ``rocprofv3`` records using this bridge's memory roofline."""
        eff_bw = self.peak_bw_gb_s if peak_bw_gb_s is None else peak_bw_gb_s
        return rank_rocm_hotspots(
            records,
            peak_bw_gb_s=eff_bw,
            top_n=top_n,
            min_headroom_pct=min_headroom_pct,
            is_unified_memory_apu=self.is_unified_memory_apu,
        )

    def profile_rocprofv3(
        self,
        executor: BaseExecutor,
        target_cmd: Sequence[str],
        *,
        output_format: str = "csv",
        output_dir: str | None = None,
        output_file: str = "kf_rocprof",
        counters: Sequence[str] | None = None,
        kernel_trace: bool = True,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 600.0,
        top_n: int = 8,
        min_headroom_pct: float = 5.0,
    ) -> RocmProfilerResult:
        """Invoke ``rocprofv3``, parse its CSV or JSON output, and rank Roofline hotspots."""
        selected_counters = list(self.default_counters if counters is None else counters)
        cmd = self.build_rocprofv3_command(
            target_cmd,
            output_format=output_format,
            output_dir=output_dir,
            output_file=output_file,
            counters=selected_counters,
            kernel_trace=kernel_trace,
        )
        res = executor.run(cmd, cwd=cwd, env=env, timeout=timeout, check=False)
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()
            raise RocmProfilerError(
                f"rocprofv3 failed on '{executor.name}' (rc={res.returncode}): {detail}"
            )

        raw_text = res.stdout
        report_path: str | None = None
        if output_dir:
            suffix = "json" if output_format.lower() == "json" else "csv"
            candidates = (
                f"{output_dir.rstrip('/')}/{output_file}_results.{suffix}",
                f"{output_dir.rstrip('/')}/{output_file}_kernel_trace.{suffix}",
                f"{output_dir.rstrip('/')}/{output_file}_counter_collection.{suffix}",
                f"{output_dir.rstrip('/')}/{output_file}.{suffix}",
            )
            for candidate in candidates:
                if executor.exists(candidate):
                    raw_text = executor.read_text(candidate)
                    report_path = candidate
                    break

        if output_format.strip().lower() == "json":
            records = parse_rocprofv3_json(raw_text) if raw_text.strip() else []
        else:
            records = parse_rocprofv3_csv(raw_text)

        hotspots = self.rank_hotspots(
            records,
            top_n=top_n,
            min_headroom_pct=min_headroom_pct,
        )
        return RocmProfilerResult(
            records=records,
            hotspots=hotspots,
            raw_output=raw_text,
            command=res.command,
            executor_name=executor.name,
            output_format=output_format.strip().lower(),
            counters=selected_counters,
            report_path=report_path,
        )


def compute_roofline_hotspots(
    records: Sequence[RocmKernelRecord],
    *,
    peak_bw_gb_s: float,
    top_n: int = 8,
    min_headroom_pct: float = 5.0,
    is_unified_memory_apu: bool = False,
) -> list[ScanHotspot]:
    """Convenience wrapper returning Roofline-ranked :class:`ScanHotspot` entries."""
    return rank_rocm_hotspots(
        records,
        peak_bw_gb_s=peak_bw_gb_s,
        top_n=top_n,
        min_headroom_pct=min_headroom_pct,
        is_unified_memory_apu=is_unified_memory_apu,
    )


def format_counter_input_file(counters: Sequence[str], *, pass_size: int = 4) -> str:
    """Render a ``rocprofv3`` multi-pass ``pmc:`` counter input file."""
    cleaned = [c.strip() for c in counters if c.strip()]
    if not cleaned:
        return ""
    step = max(1, pass_size)
    lines = [
        f"pmc: {' '.join(cleaned[i : i + step])}"
        for i in range(0, len(cleaned), step)
    ]
    return "\n".join(lines) + "\n"

