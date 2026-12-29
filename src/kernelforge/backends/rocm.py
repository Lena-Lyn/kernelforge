# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""AMD ROCm / HIP backend implementing :class:`HardwareBackend`."""

from __future__ import annotations

import json
import posixpath
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from kernelforge.backends.base import HardwareBackend
from kernelforge.executors.base import BaseExecutor
from kernelforge.profiler.rocm_bridge import RocmProfilerBridge

BEGIN_MARKER = "<!-- BEGIN:KF_MEASURED -->"
END_MARKER = "<!-- END:KF_MEASURED -->"

_ROCM_PROBES: tuple[str, ...] = (
    "probe_hip_bw",
    "probe_hip_mfma_wmma",
)


def classify_gfx_arch(
    gfx_arch: str,
    *,
    integrated: bool = False,
) -> tuple[str, bool, bool, bool]:
    """Classify a ``gfx*`` identifier into ``(arch_family, has_mfma, has_wmma, is_apu_unified)``."""
    base = gfx_arch.strip().lower().split(":", 1)[0]
    is_apu = bool(integrated)
    if base.startswith("gfx95"):
        return ("cdna4", True, False, is_apu)
    if base.startswith("gfx94"):
        return ("cdna3", True, False, is_apu)
    if base.startswith(("gfx90a", "gfx908")):
        return ("cdna2", True, False, is_apu)
    if base.startswith("gfx115"):
        return ("rdna3_5_apu", False, True, True)
    if base.startswith("gfx12"):
        return ("rdna4", False, True, is_apu)
    if base.startswith("gfx11"):
        return ("rdna3", False, True, is_apu)
    return ("rocm_generic", False, False, is_apu)


class RocmDeviceCaps(BaseModel):
    """Structured AMD ROCm GPU capabilities from ``probe_hip_caps`` or ``rocminfo``."""

    backend: str = "rocm"
    device_index: int = 0
    device_name: str
    gcn_arch_name: str = ""
    gfx_arch: str
    arch_family: str = "rocm_generic"
    cu_count: int = 0
    warp_size: int = 64
    lds_per_block_bytes: int = 65536
    l2_cache_bytes: int = 0
    regs_per_block: int = 0
    max_threads_per_block: int = 1024
    max_threads_per_cu: int = 0
    mem_bus_width_bits: int = 0
    mem_total_bytes: int = 0
    gfx_clock_mhz: float = 0.0
    mem_clock_mhz: float = 0.0
    peak_mem_bw_gb_s: float = 0.0
    managed_memory: bool = False
    integrated: bool = False
    is_unified_memory_apu: bool = False
    has_mfma: bool = False
    has_wmma: bool = False
    hip_runtime_version: int = 0
    hip_driver_version: int = 0


class RocmProbeResult(BaseModel):
    """Outcome of executing a single ROCm calibration probe."""

    name: str
    ok: bool
    supported: bool = True
    exit_code: int = 0
    duration_s: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)
    raw_stdout: str = ""
    raw_stderr: str = ""
    error: str | None = None


class RocmCalibrationReport(BaseModel):
    """Structured AMD ROCm calibration report persisted as JSON."""

    schema_version: str = "1.0"
    backend: str = "rocm"
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    os_type: str = "linux"
    rocm_arch_flag: str = ""
    device_caps: RocmDeviceCaps
    probes: dict[str, RocmProbeResult] = Field(default_factory=dict)
    telemetry: list[dict[str, Any]] = Field(default_factory=list)


def _extract_int_token(value: str) -> int:
    match = re.search(r"(\d+)", value.replace(",", ""))
    return int(match.group(1)) if match else 0


def _extract_float_token(value: Any) -> float | None:
    if isinstance(value, Mapping):
        if "value" in value:
            return _extract_float_token(value["value"])
        return None
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"(-?\d+(?:\.\d+)?)", str(value).replace(",", ""))
    return float(match.group(1)) if match else None


def _unit_multiplier_to_bytes(unit: str) -> float:
    low = unit.strip().lower()
    if low in {"kb", "kib", "kb(s)"}:
        return 1024.0
    if low in {"mb", "mib"}:
        return 1024.0**2
    if low in {"gb", "gib"}:
        return 1024.0**3
    if low in {"tb", "tib"}:
        return 1024.0**4
    return 1.0


def _extract_bytes_field(value: Any) -> int | None:
    if isinstance(value, Mapping) and "value" in value:
        num = _extract_float_token(value.get("value"))
        if num is None:
            return None
        return int(round(num * _unit_multiplier_to_bytes(str(value.get("unit", "B")))))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(round(float(value)))
    if isinstance(value, str):
        match = re.search(r"(\d+(?:\.\d+)?)\s*(B|KB|KiB|MB|MiB|GB|GiB|TB|TiB)?", value, re.I)
        if not match:
            return None
        num = float(match.group(1))
        unit = match.group(2) or "B"
        return int(round(num * _unit_multiplier_to_bytes(unit)))
    return None


def parse_rocminfo(text: str) -> list[RocmDeviceCaps]:
    """Parse ``rocminfo`` output and return one :class:`RocmDeviceCaps` per GPU agent."""
    agents = re.split(r"(?m)^\s*Agent\s+\d+\s*$", text)
    devices: list[RocmDeviceCaps] = []
    device_idx = 0

    for block in agents:
        if not re.search(r"(?m)^\s*Device\s+Type:\s*GPU\s*$", block, re.IGNORECASE):
            continue

        gfx_match = re.search(r"(?m)^\s*Name:\s*(gfx[0-9a-zA-Z_:+-]+)\s*$", block)
        if not gfx_match:
            continue
        full_gcn = gfx_match.group(1).strip()
        gfx_base = full_gcn.split(":", 1)[0]

        mkt_match = re.search(r"(?m)^\s*Marketing\s+Name:\s*(.+?)\s*$", block)
        chip_match = re.search(r"(?m)^\s*Chip\s+ID:\s*(.+?)\s*$", block)
        device_name = (
            mkt_match.group(1).strip()
            if mkt_match
            else (chip_match.group(1).strip() if chip_match else full_gcn)
        )

        cu_match = re.search(r"(?m)^\s*Compute\s+Unit:\s*(\d+)\s*$", block)
        cu_count = int(cu_match.group(1)) if cu_match else 0

        wave_match = re.search(r"(?m)^\s*Wavefront\s+Size:\s*(\d+)", block)
        warp_size = int(wave_match.group(1)) if wave_match else (64 if gfx_base.startswith("gfx9") else 32)

        wg_match = re.search(r"(?m)^\s*Workgroup\s+Max\s+Size:\s*(\d+)", block)
        max_wg = int(wg_match.group(1)) if wg_match else 1024

        l2_bytes = 0
        for cache_line in re.finditer(r"L2:\s*(\d+)\s*(KB|MB|B|KiB|MiB)?", block, re.I):
            val = float(cache_line.group(1))
            unit = cache_line.group(2) or "KB"
            l2_bytes = int(round(val * _unit_multiplier_to_bytes(unit)))
            break

        lds_bytes = 65536
        group_match = re.search(
            r"Segment:\s*GROUP[\s\S]{0,200}?Size:\s*(\d+)\s*(?:\([^\)]*\))?\s*(KB|KiB|MB|B)?",
            block,
            re.IGNORECASE,
        )
        if group_match:
            raw_size = float(group_match.group(1))
            raw_unit = group_match.group(2) or "KB"
            # rocminfo prints Size in KB or bytes depending on ROCm release.
            if raw_size <= 256 and raw_unit.lower() in {"kb", "kib"}:
                lds_bytes = int(round(raw_size * 1024.0))
            elif raw_size > 256:
                lds_bytes = int(round(raw_size))

        mem_total_bytes = 0
        global_sizes = re.findall(
            r"Segment:\s*GLOBAL;\s*FLAGS:\s*COARSE\s+GRAINED[\s\S]{0,160}?Size:\s*(\d+)\s*\(([^\)]*)\)\s*(KB|KiB|MB|MiB|GB|GiB)?",
            block,
            re.IGNORECASE,
        )
        for num_str, _hex_or_unit, unit_str in global_sizes:
            val = float(num_str)
            unit = unit_str or "KB"
            mem_total_bytes = max(mem_total_bytes, int(round(val * _unit_multiplier_to_bytes(unit))))

        # Detect APU unified memory via explicit APU hint, Strix Halo gfx115x, or Host/Fine-grained shared pool.
        integrated_hint = bool(
            re.search(r"(?:Strix\s+Halo|Radeon\s+\d+0\d0S|Ryzen\s+AI|APU)", device_name, re.I)
            or gfx_base.startswith("gfx115")
            or re.search(r"Coherent\s+Host\s+Access:\s*TRUE", block, re.I)
        )
        arch_family, has_mfma, has_wmma, is_unified_apu = classify_gfx_arch(
            gfx_base,
            integrated=integrated_hint,
        )

        # Match clock speed if present in rocminfo (optional; MHz).
        max_clock_match = re.search(r"(?m)^\s*Max\s+Clock\s+Freq\.\s*\(MHz\):\s*(\d+(?:\.\d+)?)", block)
        gfx_clock_mhz = float(max_clock_match.group(1)) if max_clock_match else 0.0

        devices.append(
            RocmDeviceCaps(
                device_index=device_idx,
                device_name=device_name,
                gcn_arch_name=full_gcn,
                gfx_arch=gfx_base,
                arch_family=arch_family,
                cu_count=cu_count,
                warp_size=warp_size,
                lds_per_block_bytes=lds_bytes,
                l2_cache_bytes=l2_bytes,
                max_threads_per_block=max_wg,
                mem_total_bytes=mem_total_bytes,
                gfx_clock_mhz=gfx_clock_mhz,
                managed_memory=is_unified_apu,
                integrated=is_unified_apu,
                is_unified_memory_apu=is_unified_apu,
                has_mfma=has_mfma,
                has_wmma=has_wmma,
            )
        )
        device_idx += 1

    return devices


def parse_rocm_smi_json(text: str) -> list[dict[str, Any]]:
    """Parse ``rocm-smi --json`` output into normalized per-GPU telemetry dicts."""
    payload = json.loads(text)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object from rocm-smi, got {type(payload).__name__}")

    records: list[dict[str, Any]] = []
    for key, entry in sorted(payload.items()):
        if not isinstance(entry, Mapping):
            continue
        if not str(key).lower().startswith("card"):
            continue
        idx = _extract_int_token(str(key))
        gfx_clk = _extract_float_token(
            entry.get("sclk clock speed:")
            or entry.get("GFX Clock (MHz)")
            or entry.get("Current Socket Graphics Package Clock (MHz)")
        )
        mem_clk = _extract_float_token(
            entry.get("mclk clock speed:")
            or entry.get("MEM Clock (MHz)")
            or entry.get("Memory Clock (MHz)")
        )
        vram_total = _extract_bytes_field(
            entry.get("VRAM Total Memory (B)")
            or entry.get("VRAM Total Memory")
            or entry.get("vram_total_bytes")
        )
        vram_used = _extract_bytes_field(
            entry.get("VRAM Total Used Memory (B)")
            or entry.get("VRAM Total Used Memory")
            or entry.get("vram_used_bytes")
        )
        gfx_util = _extract_float_token(entry.get("GPU use (%)") or entry.get("gfx_activity_pct"))
        mem_util = _extract_float_token(entry.get("GPU memory use (%)") or entry.get("mem_activity_pct"))
        card_name = str(
            entry.get("Card series")
            or entry.get("Card Series")
            or entry.get("Card Model")
            or key
        ).strip()

        records.append(
            {
                "device_id": idx,
                "card_key": str(key),
                "card_name": card_name,
                "gfx_clock_mhz": gfx_clk,
                "mem_clock_mhz": mem_clk,
                "vram_total_bytes": vram_total,
                "vram_used_bytes": vram_used,
                "gfx_activity_pct": gfx_util,
                "mem_activity_pct": mem_util,
            }
        )
    return records


def parse_amd_smi_json(text: str) -> list[dict[str, Any]]:
    """Parse ``amd-smi metric --json`` / ``amd-smi static --json`` into normalized dicts."""
    payload = json.loads(text)
    if isinstance(payload, Mapping):
        raw_list = payload.get("gpu_data")
        if not isinstance(raw_list, list):
            raw_list = [payload] if "gpu" in payload else []
    elif isinstance(payload, list):
        raw_list = payload
    else:
        raise ValueError(f"Expected JSON object or list from amd-smi, got {type(payload).__name__}")

    records: list[dict[str, Any]] = []
    for pos, entry in enumerate(raw_list):
        if not isinstance(entry, Mapping):
            continue
        gpu_id = _extract_int_token(str(entry.get("gpu", pos)))
        asic = entry.get("asic") if isinstance(entry.get("asic"), Mapping) else {}
        usage = entry.get("usage") if isinstance(entry.get("usage"), Mapping) else {}
        clock = entry.get("clock") if isinstance(entry.get("clock"), Mapping) else {}
        mem = entry.get("memory") if isinstance(entry.get("memory"), Mapping) else {}

        gfx_clk = _extract_float_token(
            clock.get("gfx_clk") or clock.get("gfx_0") or entry.get("gfx_clk")
        )
        mem_clk = _extract_float_token(
            clock.get("mem_clk") or clock.get("mem_0") or entry.get("mem_clk")
        )
        vram_total = _extract_bytes_field(mem.get("vram_total") or mem.get("total"))
        vram_used = _extract_bytes_field(mem.get("vram_used") or mem.get("used"))
        gfx_activity = _extract_float_token(usage.get("gfx_activity"))
        mem_activity = _extract_float_token(usage.get("umc_activity") or usage.get("mem_activity"))
        card_name = str(asic.get("market_name") or asic.get("name") or f"AMD GPU {gpu_id}").strip()

        records.append(
            {
                "device_id": gpu_id,
                "card_name": card_name,
                "gfx_clock_mhz": gfx_clk,
                "mem_clock_mhz": mem_clk,
                "vram_total_bytes": vram_total,
                "vram_used_bytes": vram_used,
                "gfx_activity_pct": gfx_activity,
                "mem_activity_pct": mem_activity,
            }
        )
    return records


def lock_rocm_clocks(
    executor: BaseExecutor,
    *,
    device_index: int = 0,
    perf_level: str = "high",
    sclk_level: int | None = None,
    mclk_level: int | None = None,
) -> dict[str, Any]:
    """Lock AMD GPU clocks via ``amd-smi`` (preferred) or ``rocm-smi`` fallback."""
    amd_cmd = ["amd-smi", "set", "--gpu", str(device_index), "--perf-level", perf_level]
    res = executor.run(amd_cmd, timeout=30.0, check=False)
    if res.ok:
        return {"ok": True, "tool": "amd-smi", "perf_level": perf_level, "command": res.command}

    rocm_cmd = ["rocm-smi", "-d", str(device_index), "--setperflevel", perf_level]
    if sclk_level is not None:
        rocm_cmd.extend(["--setsclk", str(sclk_level)])
    if mclk_level is not None:
        rocm_cmd.extend(["--setmclk", str(mclk_level)])
    fb = executor.run(rocm_cmd, timeout=30.0, check=False)
    return {
        "ok": fb.ok,
        "tool": "rocm-smi",
        "perf_level": perf_level,
        "command": fb.command,
        "stderr": (fb.stderr or res.stderr).strip(),
    }


def unlock_rocm_clocks(executor: BaseExecutor, *, device_index: int = 0) -> dict[str, Any]:
    """Restore AMD GPU clocks to automatic dynamic control."""
    amd_res = executor.run(
        ["amd-smi", "set", "--gpu", str(device_index), "--perf-level", "auto"],
        timeout=30.0,
        check=False,
    )
    if amd_res.ok:
        return {"ok": True, "tool": "amd-smi", "perf_level": "auto", "command": amd_res.command}

    fb = executor.run(
        ["rocm-smi", "-d", str(device_index), "--setperflevel", "auto"],
        timeout=30.0,
        check=False,
    )
    return {
        "ok": fb.ok,
        "tool": "rocm-smi",
        "perf_level": "auto",
        "command": fb.command,
        "stderr": (fb.stderr or amd_res.stderr).strip(),
    }


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "n/a"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def render_rocm_measured_markdown(report: RocmCalibrationReport) -> str:
    """Render sanitized ROCm calibration results inside ``KF_MEASURED`` markers."""
    caps = report.device_caps
    lines = [
        BEGIN_MARKER,
        f"# Measured Hardware Reference: AMD ROCm `{caps.gfx_arch}` (`{caps.device_name}`)",
        "",
        f"> Auto-generated by KernelForge ROCm calibration (`schema={report.schema_version}`, `utc={report.created_at_utc}`). Do not edit between marker tags.",
        "",
        "## 1. Device Capabilities",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Device | {caps.device_name} |",
        f"| GFX Arch / Family | `{caps.gcn_arch_name or caps.gfx_arch}` (`{caps.arch_family}`) |",
        f"| Compute Units | {caps.cu_count} |",
        f"| Wavefront Size | {caps.warp_size} |",
        f"| LDS / Block | {caps.lds_per_block_bytes / 1024.0:.1f} KB ({caps.lds_per_block_bytes} B) |",
        f"| L2 Cache | {caps.l2_cache_bytes / (1024.0 * 1024.0):.1f} MB |",
        f"| Memory Bus Width | {caps.mem_bus_width_bits}-bit |",
        f"| Total Device Memory | {caps.mem_total_bytes / (1024.0**3):.2f} GB |",
        f"| Unified Memory APU | `{caps.is_unified_memory_apu}` |",
        f"| MFMA / WMMA | `{caps.has_mfma}` / `{caps.has_wmma}` |",
        f"| GFX / Mem Clock | {_fmt_num(caps.gfx_clock_mhz, 0)} / {_fmt_num(caps.mem_clock_mhz, 0)} MHz |",
        f"| Theoretical Peak BW | {_fmt_num(caps.peak_mem_bw_gb_s, 1)} GB/s |",
        "",
    ]

    bw_probe = report.probes.get("probe_hip_bw")
    if bw_probe and bw_probe.ok and bw_probe.data.get("results"):
        lines.extend(
            [
                "## 2. Memory Bandwidth Sweep (Infinity Cache / HBM3e / Unified Memory)",
                "",
                f"Peak measured BW: **{_fmt_num(bw_probe.data.get('peak_bw_gb_s'), 1)} GB/s** "
                f"| Large working set ({bw_probe.data.get('max_size_mib')} MiB): **{_fmt_num(bw_probe.data.get('large_working_set_bw_gb_s'), 1)} GB/s** "
                f"(`timing_source={bw_probe.data.get('timing_source', 'hip_event')}`).",
                "",
                "| Size (MiB) | Op | Vector | Median (us) | BW (GB/s) |",
                "| ---: | --- | --- | ---: | ---: |",
            ]
        )
        for row in bw_probe.data["results"]:
            lines.append(
                f"| {row.get('size_mib')} | `{row.get('op')}` | `{row.get('vec_type')}` | "
                f"{_fmt_num(row.get('median_us'), 3)} | {_fmt_num(row.get('gb_s'), 2)} |"
            )
        lines.append("")

    mma_probe = report.probes.get("probe_hip_mfma_wmma")
    if mma_probe and mma_probe.ok and mma_probe.data.get("results"):
        lines.extend(
            [
                "## 3. Matrix Core (MFMA / WMMA) & VALU Throughput",
                "",
                "| Variant | ISA | Shape | DType | Supported | Median (us) | Effective TFLOPS |",
                "| --- | --- | --- | --- | --- | ---: | ---: |",
            ]
        )
        for row in mma_probe.data["results"]:
            lines.append(
                f"| `{row.get('name')}` | `{row.get('isa')}` | `{row.get('shape')}` | "
                f"`{row.get('dtype')}` | `{row.get('supported')}` | "
                f"{_fmt_num(row.get('median_us'), 3)} | {_fmt_num(row.get('effective_tflops'), 2)} |"
            )
        lines.append("")

    lines.extend(["## Optimization Constraints Derived From Hardware", ""])
    if caps.has_mfma:
        lines.append(
            "- Target Wave64 MFMA builtins (`__builtin_amdgcn_mfma_*`) and manage VGPR/AGPR pressure to sustain concurrent waves per CU."
        )
    elif caps.has_wmma:
        lines.append(
            "- Target Wave32 WMMA builtins (`__builtin_amdgcn_wmma_*`); avoid Wave64-only assumptions and watch Infinity Cache working-set cliffs."
        )
    if caps.is_unified_memory_apu:
        lines.append(
            "- Unified-memory APU detected: fuse memory-bound stages to avoid LPDDR5X round-trips and prefer wide 128-bit (`float4`/`uint4`) streaming loads."
        )
    lines.append(END_MARKER)
    return "\n".join(lines) + "\n"


def write_rocm_measured_skill(report: RocmCalibrationReport, skills_root: Path | str) -> Path:
    """Write or update ``<skills_root>/amd-rocm-hardware/reference/measured.md``."""
    target = Path(skills_root) / "amd-rocm-hardware" / "reference" / "measured.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    generated = render_rocm_measured_markdown(report)
    if target.exists():
        existing = target.read_text(encoding="utf-8")
        start_idx = existing.find(BEGIN_MARKER)
        end_idx = existing.find(END_MARKER)
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            end_after = end_idx + len(END_MARKER)
            if end_after < len(existing) and existing[end_after] == "\n":
                end_after += 1
            target.write_text(existing[:start_idx] + generated + existing[end_after:], encoding="utf-8")
            return target
        sep = "\n\n" if existing.strip() else ""
        target.write_text(existing.rstrip() + sep + generated, encoding="utf-8")
        return target
    header = "<!-- KernelForge auto-calibrated hardware reference for AMD ROCm -->\n\n"
    target.write_text(header + generated, encoding="utf-8")
    return target


def _parse_json_object(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("Probe produced empty stdout")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
        for line in reversed(text.splitlines()):
            candidate = line.strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                parsed = json.loads(candidate)
                break
        if parsed is None:
            raise ValueError(f"Could not parse JSON object from probe output: {text[:300]!r}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from probe, got {type(parsed).__name__}")
    return parsed


def _run_rocm_probe(
    executor: BaseExecutor,
    build_dir: str,
    name: str,
    args: Sequence[str],
    timeout_s: float = 300.0,
) -> RocmProbeResult:
    binary = posixpath.join(build_dir, name)
    if not executor.exists(binary):
        return RocmProbeResult(
            name=name,
            ok=False,
            supported=False,
            exit_code=-1,
            error=f"Binary '{name}' not found at {binary}",
        )
    t0 = time.monotonic()
    res = executor.run([binary, *args], timeout=timeout_s, check=False)
    elapsed = time.monotonic() - t0
    data: dict[str, Any] = {}
    parse_err: str | None = None
    try:
        data = _parse_json_object(res.stdout)
    except ValueError as exc:
        parse_err = str(exc)
    ok = (res.returncode == 0) and (parse_err is None)
    err = parse_err or (
        None if ok else ((res.stderr or res.stdout).strip()[:500] or f"exit={res.returncode}")
    )
    return RocmProbeResult(
        name=name,
        ok=ok,
        supported=bool(data.get("supported", True)),
        exit_code=res.returncode,
        duration_s=round(elapsed, 3),
        data=data,
        raw_stdout=res.stdout,
        raw_stderr=res.stderr,
        error=err,
    )


class RocmBackend(HardwareBackend):
    """AMD ROCm / HIP implementation of :class:`HardwareBackend`."""

    kind: str = "rocm"

    def __init__(
        self,
        *,
        hip_arch: str = "native",
        device_index: int = 0,
        rocm_dir: Path | None = None,
        skills_dir: Path | None = None,
        report_path: Path | None = None,
        cmake_bin: str = "cmake",
        rocprof_path: str = "rocprofv3",
        skip_build: bool = False,
        peak_bw_gb_s: float = 0.0,
    ) -> None:
        self.hip_arch = hip_arch
        self.device_index = device_index
        self.rocm_dir = rocm_dir
        self.skills_dir = skills_dir
        self.report_path = report_path
        self.cmake_bin = cmake_bin
        self.rocprof_path = rocprof_path
        self.skip_build = skip_build
        self.peak_bw_gb_s = peak_bw_gb_s

    def detect(self, executor: BaseExecutor) -> bool:
        """Return True when ``rocminfo`` or ``hipcc`` detects an AMD ROCm GPU/toolchain."""
        for cmd in (["rocminfo"], ["rocm_agent_enumerator", "-t", "GPU"], ["hipcc", "--version"]):
            try:
                res = executor.run(cmd, timeout=15.0, check=False)
            except OSError:
                continue
            if not res.ok:
                continue
            if cmd[0] == "rocminfo":
                if parse_rocminfo(res.stdout):
                    return True
            elif cmd[0] == "rocm_agent_enumerator":
                if any(
                    line.strip().startswith("gfx") and line.strip() != "gfx000"
                    for line in res.stdout.splitlines()
                ):
                    return True
            elif res.stdout.strip():
                return True
        return False

    def calibrate(
        self,
        executor: BaseExecutor,
        *,
        work_dir: str,
        repo_root: Path,
    ) -> RocmCalibrationReport:
        """Build and execute ROCm/HIP calibration probes and persist optional report/skill."""
        if not self.skip_build:
            src_dir = (self.rocm_dir or (repo_root / "rocm")).resolve()
            if not src_dir.is_dir():
                raise FileNotFoundError(f"ROCm source directory does not exist: {src_dir}")
            remote_src = posixpath.join(work_dir, "_src")
            remote_bin = posixpath.join(work_dir, "build")
            executor.mkdir(remote_src)
            executor.mkdir(remote_bin)
            executor.sync_to(src_dir, remote_src)
            executor.run(
                [
                    self.cmake_bin,
                    "-S",
                    remote_src,
                    "-B",
                    remote_bin,
                    "-DCMAKE_BUILD_TYPE=Release",
                    f"-DKF_HIP_ARCH={self.hip_arch}",
                ],
                timeout=600.0,
                check=True,
            )
            executor.run(
                [self.cmake_bin, "--build", remote_bin, "--parallel"],
                timeout=600.0,
                check=True,
            )
            effective_bin = remote_bin
        else:
            effective_bin = work_dir

        caps_res = _run_rocm_probe(
            executor,
            effective_bin,
            "probe_hip_caps",
            ["--device", str(self.device_index)],
        )
        if not caps_res.ok:
            raise RuntimeError(f"probe_hip_caps failed: {caps_res.error}")
        caps = RocmDeviceCaps.model_validate(caps_res.data)

        telemetry: list[dict[str, Any]] = []
        amd_smi = executor.run(["amd-smi", "metric", "--json"], timeout=15.0, check=False)
        if amd_smi.ok and amd_smi.stdout.strip():
            try:
                telemetry = parse_amd_smi_json(amd_smi.stdout)
            except (json.JSONDecodeError, ValueError):
                telemetry = []
        if not telemetry:
            rocm_smi = executor.run(
                ["rocm-smi", "--showclocks", "--showmeminfo", "vram", "--showuse", "--json"],
                timeout=15.0,
                check=False,
            )
            if rocm_smi.ok and rocm_smi.stdout.strip():
                try:
                    telemetry = parse_rocm_smi_json(rocm_smi.stdout)
                except (json.JSONDecodeError, ValueError):
                    telemetry = []

        probe_results: dict[str, RocmProbeResult] = {}
        for probe_name in _ROCM_PROBES:
            probe_results[probe_name] = _run_rocm_probe(
                executor,
                effective_bin,
                probe_name,
                ["--device", str(self.device_index)],
            )

        report = RocmCalibrationReport(
            os_type=executor.os_type,
            rocm_arch_flag=caps.gfx_arch if self.hip_arch == "native" else self.hip_arch,
            device_caps=caps,
            probes=probe_results,
            telemetry=telemetry,
        )
        if self.report_path is not None:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            self.report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if self.skills_dir is not None:
            write_rocm_measured_skill(report, self.skills_dir)
        return report

    def profile(
        self,
        executor: BaseExecutor,
        command: Sequence[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Profile ``command`` via ``rocprofv3`` and return structured records + hotspots."""
        bridge = RocmProfilerBridge(
            rocprof_path=str(kwargs.pop("rocprof_path", self.rocprof_path)),
            peak_bw_gb_s=float(kwargs.pop("peak_bw_gb_s", self.peak_bw_gb_s)),
            is_unified_memory_apu=bool(kwargs.pop("is_unified_memory_apu", False)),
        )
        result = bridge.profile_rocprofv3(executor, command, **kwargs)
        return result.model_dump(mode="json")

    def skill_dir_name(self, caps: Any = None) -> str:
        """Return ``amd-rocm-hardware`` for all AMD ROCm/HIP targets."""
        del caps
        return "amd-rocm-hardware"


def load_rocm_report(path: Path | str) -> RocmCalibrationReport:
    """Load and validate a :class:`RocmCalibrationReport` from JSON."""
    return RocmCalibrationReport.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_rocm_report(report: RocmCalibrationReport, path: Path | str) -> Path:
    """Persist a :class:`RocmCalibrationReport` as formatted UTF-8 JSON."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return dest


def merge_rocm_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build standard sanitized ROCm environment defaults merged with ``extra``."""
    base = {
        "GPU_MAX_HW_QUEUES": "8",
    }
    if extra:
        base.update(extra)
    return base
