# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Apple Silicon Metal 3.2/4.0 hardware backend and calibration renderer."""

from __future__ import annotations

import json
import posixpath
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from kernelforge.backends.base import HardwareBackend
from kernelforge.executors.base import BaseExecutor
from kernelforge.profiler.metal_bridge import MetalProfilerBridge

BEGIN_MARKER = "<!-- BEGIN:KF_MEASURED -->"
END_MARKER = "<!-- END:KF_MEASURED -->"


class MetalDeviceCaps(BaseModel):
    """Structured hardware capabilities emitted by ``probe_metal_caps``."""

    backend: str = "metal"
    arch_family: str = "apple_metal"
    device_name: str
    iokit_model: str = ""
    gpu_core_count: int = 0
    num_mgpus: int = 0
    num_gps: int = 0
    gpu_gen: int = 0
    usc_gen: int = 0
    has_unified_memory: bool = True
    is_low_power: bool = False
    is_headless: bool = False
    is_removable: bool = False
    total_ram_bytes: int = 0
    recommended_max_working_set_bytes: int = 0
    max_threadgroup_memory_bytes: int = 32768
    max_threads_per_threadgroup: list[int] = Field(default_factory=lambda: [1024, 1024, 1024])
    max_total_threads_per_threadgroup: int = 1024
    max_buffer_bytes: int = 0
    simd_width: int = 32
    supports_raytracing: bool = False
    supports_dynamic_libraries: bool = False
    supports_metal4: bool = False
    supports_metal3: bool = False
    metal_std: str = ""
    gpu_families: dict[str, bool] = Field(default_factory=dict)
    counter_sampling: dict[str, bool] = Field(default_factory=dict)
    counter_sets: list[str] = Field(default_factory=list)
    cpu_logical_count: int = 0
    cpu_physical_count: int = 0
    cpu_perf_cores: int = 0
    cpu_eff_cores: int = 0
    cacheline_bytes: int = 128
    os_version: str = ""
    os_build: str = ""


class MetalProbeResult(BaseModel):
    """Structured outcome of a single Metal calibration probe invocation."""

    name: str
    ok: bool
    supported: bool = True
    exit_code: int = 0
    duration_s: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)
    raw_stdout: str = ""
    raw_stderr: str = ""
    error: str | None = None


class MetalCalibrationReport(BaseModel):
    """Complete Apple Silicon Metal calibration report persisted as JSON."""

    schema_version: str = "1.0"
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    os_type: str = "darwin"
    backend: str = "metal"
    arch_family: str = "apple_metal"
    metal_std: str = ""
    device_caps: MetalDeviceCaps
    gpu_timer_selftest_ok: bool = False
    rebind_cheat_caught: bool = False
    cupti_selftest_ok: bool = False
    cupti_cheat_caught: bool = False
    selftest: MetalProbeResult | None = None
    cheat_test: MetalProbeResult | None = None
    probes: dict[str, MetalProbeResult] = Field(default_factory=dict)

    @property
    def all_required_gates_ok(self) -> bool:
        """Return True when hardware GPU timing self-test and anti-cheat control both pass."""
        return self.gpu_timer_selftest_ok and self.rebind_cheat_caught


def _parse_json_output(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("Metal probe produced empty stdout")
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
            raise ValueError(f"Could not parse JSON from Metal probe output: {text[:300]!r}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from Metal probe, got {type(parsed).__name__}")
    return parsed


def _run_metal_probe(
    executor: BaseExecutor,
    build_dir: str,
    name: str,
    args: Sequence[str] = (),
    *,
    timeout_s: float = 300.0,
    expect_nonzero_exit: bool = False,
) -> MetalProbeResult:
    binary = posixpath.join(build_dir, name)
    t0 = time.monotonic()
    res = executor.run([binary, *args], timeout=timeout_s, check=False)
    elapsed = time.monotonic() - t0
    data: dict[str, Any] = {}
    parse_err: str | None = None
    try:
        data = _parse_json_output(res.stdout)
    except ValueError as exc:
        parse_err = str(exc)

    ok = (res.returncode != 0 if expect_nonzero_exit else res.returncode == 0) and (
        parse_err is None
    )
    err_msg = parse_err
    if not ok and err_msg is None:
        detail = (res.stderr or res.stdout).strip()
        err_msg = detail[:500] if detail else f"Exited with code {res.returncode}"

    return MetalProbeResult(
        name=name,
        ok=ok,
        supported=bool(data.get("supported", True)),
        exit_code=res.returncode,
        duration_s=round(elapsed, 3),
        data=data,
        raw_stdout=res.stdout,
        raw_stderr=res.stderr,
        error=err_msg,
    )


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "n/a"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _sanitized_device_label(caps: MetalDeviceCaps) -> str:
    gen = "Metal 4" if caps.supports_metal4 else ("Metal 3" if caps.supports_metal3 else "Metal")
    if caps.gpu_core_count > 0:
        return f"{caps.device_name} ({caps.gpu_core_count}-core GPU, {gen})"
    return f"{caps.device_name} ({gen})"


def render_metal_measured_markdown(report: MetalCalibrationReport) -> str:
    """Render sanitized Apple Silicon Metal measured ceilings inside marker tags."""
    caps = report.device_caps
    label = _sanitized_device_label(caps)
    fams = ", ".join(k for k, v in caps.gpu_families.items() if v) or "unknown"
    cs_pts = ", ".join(k for k, v in caps.counter_sampling.items() if v) or "none"
    total_gib = caps.total_ram_bytes / (1024.0**3) if caps.total_ram_bytes else 0.0
    rec_gib = (
        caps.recommended_max_working_set_bytes / (1024.0**3)
        if caps.recommended_max_working_set_bytes
        else 0.0
    )
    max_buf_gib = caps.max_buffer_bytes / (1024.0**3) if caps.max_buffer_bytes else 0.0

    lines = [
        BEGIN_MARKER,
        f"# Measured Hardware Reference: Apple Metal (`{label}`)",
        "",
        f"> Auto-generated by KernelForge Metal calibration (`schema={report.schema_version}`, `std={report.metal_std or caps.metal_std}`, `utc={report.created_at_utc}`). Do not edit between marker tags.",
        "",
        "## 1. Device Capabilities",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Device | {label} |",
        f"| GPU Topology (IOKit) | `{caps.gpu_core_count}` cores, `{caps.num_mgpus}` mGPUs, `{caps.num_gps}` GPs (`gpu_gen={caps.gpu_gen}`, `usc_gen={caps.usc_gen}`) |",
        f"| Unified Memory | `{caps.has_unified_memory}` ({_fmt_num(total_gib, 0)} GiB total, {_fmt_num(rec_gib, 1)} GiB recommended working set) |",
        f"| Max Buffer Length | {_fmt_num(max_buf_gib, 1)} GiB ({caps.max_buffer_bytes} B) |",
        f"| Threadgroup Memory | {caps.max_threadgroup_memory_bytes} B ({caps.max_threadgroup_memory_bytes // 1024} KiB) |",
        f"| Max Threads / Threadgroup | {caps.max_total_threads_per_threadgroup} (`{caps.max_threads_per_threadgroup}`) |",
        f"| SIMD Width | {caps.simd_width} |",
        f"| Supported GPU Families | {fams} |",
        f"| Metal Shading Standard | `{report.metal_std or caps.metal_std}` |",
        f"| Counter Sampling Points | {cs_pts} (sets: `{', '.join(caps.counter_sets) or 'none'}`) |",
        f"| CPU Topology | {caps.cpu_physical_count} cores ({caps.cpu_perf_cores}P + {caps.cpu_eff_cores}E), {caps.cacheline_bytes} B cacheline |",
        f"| OS Version | macOS `{caps.os_version}` (`{caps.os_build}`) |",
        "",
        "## 2. Verification Gates",
        "",
        "| Gate | Status |",
        "| --- | --- |",
        f"| Hardware GPU Timestamp Self-Test (`GPUStartTime/GPUEndTime` + `MTLCounterSampleBuffer`) | `{'PASS' if report.gpu_timer_selftest_ok else 'FAIL'}` |",
        f"| `rebind_verified` Anti-Cheat Control (`--simulate-cheat`) | `{'CAUGHT' if report.rebind_cheat_caught else 'MISSED'}` |",
        "",
    ]

    bw_res = report.probes.get("probe_metal_bw")
    if bw_res and bw_res.ok and bw_res.data:
        bw = bw_res.data
        cliff = bw.get("slc_cliff", {})
        best = bw.get("best_configs", {})
        lines.extend(
            [
                "## 3. Unified Memory Bandwidth & SLC Cliff",
                "",
                "| Regime | Peak Read (GB/s) | Peak Copy (GB/s) | Peak Triad (GB/s) |",
                "| --- | ---: | ---: | ---: |",
                f"| SLC-Resident Peak | {_fmt_num(bw.get('peak_read_gb_s'))} | {_fmt_num(bw.get('peak_copy_gb_s'))} | {_fmt_num(bw.get('peak_triad_gb_s'))} |",
                f"| Main DRAM (>= 256 MiB buffer) | {_fmt_num(bw.get('peak_dram_read_gb_s'))} | {_fmt_num(bw.get('peak_dram_copy_gb_s'))} | {_fmt_num(bw.get('peak_dram_triad_gb_s'))} |",
                "",
            ]
        )
        if cliff.get("detected"):
            lines.append(
                f"SLC cliff detected between **{cliff.get('last_high_bw_mib')} MiB** and "
                f"**{cliff.get('first_drop_mib')} MiB** ({_fmt_num(cliff.get('drop_pct_from_small_peak'))}% drop from peak)."
            )
            lines.append("")
        if best:
            lines.extend(
                [
                    "| Best Config | Buffer (MiB) | Vector | Threadgroup | BW (GB/s) |",
                    "| --- | ---: | --- | ---: | ---: |",
                ]
            )
            for key in ("read_any", "copy_any", "triad_any", "read_dram", "copy_dram", "triad_dram"):
                cfg = best.get(key)
                if not cfg:
                    continue
                lines.append(
                    f"| `{key}` | {cfg.get('buffer_mib')} | `{cfg.get('vector')}` | "
                    f"{cfg.get('tg_size')} | {_fmt_num(cfg.get('gb_s'))} |"
                )
            lines.append("")

        read_curve = {c["buffer_mib"]: c["gb_s"] for c in bw.get("curves", {}).get("read", [])}
        copy_curve = {c["buffer_mib"]: c["gb_s"] for c in bw.get("curves", {}).get("copy", [])}
        triad_curve = {c["buffer_mib"]: c["gb_s"] for c in bw.get("curves", {}).get("triad", [])}
        sizes = sorted(set(read_curve) | set(copy_curve) | set(triad_curve))
        if sizes:
            lines.extend(
                [
                    "| Buffer (MiB) | Read (GB/s) | Copy (GB/s) | Triad (GB/s) |",
                    "| ---: | ---: | ---: | ---: |",
                ]
            )
            for mib in sizes:
                lines.append(
                    f"| {mib} | {_fmt_num(read_curve.get(mib))} | {_fmt_num(copy_curve.get(mib))} | {_fmt_num(triad_curve.get(mib))} |"
                )
            lines.append("")

        layouts = bw.get("layout_comparison", [])
        if layouts:
            lines.extend(
                [
                    "### Layout Comparison (`float4`, `tg=256`)",
                    "",
                    "| Op | Buffer (MiB) | Layout | Repeats | Median (us) | BW (GB/s) |",
                    "| --- | ---: | --- | ---: | ---: | ---: |",
                ]
            )
            for row in layouts:
                lines.append(
                    f"| `{row.get('op')}` | {row.get('buffer_mib')} | `{row.get('layout')}` | "
                    f"{row.get('repeats')} | {_fmt_num(row.get('median_us'), 3)} | {_fmt_num(row.get('gb_s'))} |"
                )
            lines.append("")

    comp_res = report.probes.get("probe_metal_compute")
    if comp_res and comp_res.ok and comp_res.data:
        c = comp_res.data
        disp = c.get("dispatch_overhead", {})
        lines.extend(
            [
                "## 4. Compute, Threadgroup Memory & Dispatch Overhead",
                "",
                f"Measured with `num_threadgroups={c.get('num_threadgroups')}`.",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| `simdgroup_multiply_accumulate` FP16->FP16 | {_fmt_num(c.get('peak_simdgroup_fp16_acc16_tflops'))} TFLOPS |",
                f"| `simdgroup_multiply_accumulate` FP16->FP32 | {_fmt_num(c.get('peak_simdgroup_fp16_acc32_tflops'))} TFLOPS |",
                f"| `simdgroup_multiply_accumulate` BF16->FP32 | {_fmt_num(c.get('peak_simdgroup_bf16_acc32_tflops'))} TFLOPS |",
                f"| `simdgroup_multiply_accumulate` FP32->FP32 | {_fmt_num(c.get('peak_simdgroup_fp32_acc32_tflops'))} TFLOPS |",
                f"| Vector FMA FP32 (`float4`, 8 chains) | {_fmt_num(c.get('vec_fma_fp32_tflops'))} TFLOPS |",
                f"| Vector FMA FP16 (`half4`, 8 chains) | {_fmt_num(c.get('vec_fma_fp16_tflops'))} TFLOPS |",
                f"| 32 KiB Threadgroup Memory BW (read+write) | {_fmt_num(c.get('threadgroup_mem_bw_gb_s'))} GB/s |",
                f"| Empty Single Dispatch (GPU time) | {_fmt_num(disp.get('single_empty_gpu_us'), 3)} us |",
                f"| Empty In-Encoder Dispatch Cadence (GPU) | {_fmt_num(disp.get('in_encoder_per_dispatch_gpu_us'), 3)} us |",
                f"| Empty Single CommandBuffer Roundtrip (CPU wall) | {_fmt_num(disp.get('single_empty_roundtrip_us'), 3)} us |",
                "",
            ]
        )
        bars = c.get("barrier_latency", [])
        if bars:
            lines.extend(
                [
                    "| Threadgroup Size | `threadgroup_barrier` Latency (ns) |",
                    "| ---: | ---: |",
                ]
            )
            for row in bars:
                lines.append(
                    f"| {row.get('tg_size')} | {_fmt_num(row.get('ns_per_barrier'))} |"
                )
            lines.append("")

    q4_res = report.probes.get("probe_metal_quant_matvec")
    if q4_res and q4_res.ok and q4_res.data:
        q4 = q4_res.data
        lines.extend(
            [
                "## 5. Quantized Q4_0 Grouped Matvec Baseline vs Coalesced SIMD",
                "",
                f"Reference DRAM read ceiling: **{_fmt_num(q4.get('reference_peak_bw_gb_s'))} GB/s** (`all_verified={q4.get('all_verified')}`).",
                "",
                "| Shape | Cache Mode | Kernel | TG | Median (us) | Effective (GB/s) | % of Peak | Max Abs Err | `rebind_verified` |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for row in q4.get("results", []):
            lines.append(
                f"| `{row.get('shape')}` | `{row.get('cache_mode')}` | `{row.get('kernel')}` | "
                f"{row.get('tg_size')} | {_fmt_num(row.get('median_us'))} | {_fmt_num(row.get('effective_gb_s'))} | "
                f"{_fmt_num(row.get('pct_of_peak_bw'))}% | {row.get('max_abs_err')} | `{row.get('rebind_verified')}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## Optimization Constraints Derived From Hardware",
            "",
            f"- Hard threadgroup memory cap: {caps.max_threadgroup_memory_bytes} B ({caps.max_threadgroup_memory_bytes // 1024} KiB); keep active working tiles well within this ceiling.",
            "- Keep SIMD groups at 32 threads and size threadgroups to 128–256 threads for strong latency hiding on memory-bound kernels.",
            "- Batch dependent dispatches inside one `MTLComputeCommandEncoder` instead of committing one command buffer per kernel.",
            "- Use `simdgroup_multiply_accumulate` instead of scalar `float4` FMA for dense matmul/GEMM; BF16 and FP16 achieve full peak rate with FP32 accumulation.",
            "",
            END_MARKER,
        ]
    )
    return "\n".join(lines) + "\n"


def write_metal_measured_skill(report: MetalCalibrationReport, skills_root: Path | str) -> Path:
    """Write or update ``<skills_root>/apple-metal-hardware/reference/measured.md``."""
    target = Path(skills_root) / "apple-metal-hardware" / "reference" / "measured.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    generated = render_metal_measured_markdown(report)
    if target.exists():
        existing = target.read_text(encoding="utf-8")
        start_idx = existing.find(BEGIN_MARKER)
        end_idx = existing.find(END_MARKER)
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            end_after = end_idx + len(END_MARKER)
            if end_after < len(existing) and existing[end_after] == "\n":
                end_after += 1
            target.write_text(
                existing[:start_idx] + generated + existing[end_after:],
                encoding="utf-8",
            )
            return target
        sep = "\n\n" if existing.strip() else ""
        target.write_text(existing.rstrip() + sep + generated, encoding="utf-8")
        return target
    header = "<!-- KernelForge auto-calibrated Apple Silicon Metal hardware reference -->\n\n"
    target.write_text(header + generated, encoding="utf-8")
    return target


def save_metal_report(report: MetalCalibrationReport, path: Path | str) -> Path:
    """Persist a :class:`MetalCalibrationReport` as formatted UTF-8 JSON."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return dest


def load_metal_report(path: Path | str) -> MetalCalibrationReport:
    """Load and validate a :class:`MetalCalibrationReport` from JSON."""
    return MetalCalibrationReport.model_validate_json(Path(path).read_text(encoding="utf-8"))


class MetalBackend(HardwareBackend):
    """Apple Silicon Metal 3.2/4.0 implementation of :class:`HardwareBackend`."""

    kind: str = "metal"

    def __init__(
        self,
        *,
        metal_dir: Path | None = None,
        skills_dir: Path | None = None,
        report_path: Path | None = None,
        skip_build: bool = False,
        quick_bw: bool = False,
        xctrace_bin: str = "xcrun",
        trace_template: str = "Metal System Trace",
    ) -> None:
        self.metal_dir = metal_dir
        self.skills_dir = skills_dir
        self.report_path = report_path
        self.skip_build = skip_build
        self.quick_bw = quick_bw
        self.profiler = MetalProfilerBridge(xctrace_bin=xctrace_bin, template=trace_template)

    def detect(self, executor: BaseExecutor) -> bool:
        """Return True when ``xcrun -sdk macosx -f metal`` locates a working Metal compiler."""
        try:
            uname = executor.run(["uname", "-s"], timeout=10.0, check=False)
            if not uname.ok or uname.stdout.strip().lower() != "darwin":
                return False
            res = executor.run(
                ["xcrun", "-sdk", "macosx", "-f", "metal"],
                timeout=15.0,
                check=False,
            )
            return res.ok and bool(res.stdout.strip())
        except OSError:
            return False

    def calibrate(
        self,
        executor: BaseExecutor,
        *,
        work_dir: str,
        repo_root: Path,
    ) -> MetalCalibrationReport:
        """Build and run the Apple Silicon Metal calibration suite."""
        eff_metal_dir = (self.metal_dir or (repo_root / "metal")).resolve()
        if not self.skip_build:
            if not eff_metal_dir.is_dir():
                raise FileNotFoundError(f"Metal source directory does not exist: {eff_metal_dir}")
            remote_src = posixpath.join(work_dir, "_metal_src")
            remote_build = posixpath.join(work_dir, "build")
            executor.mkdir(remote_src)
            executor.mkdir(remote_build)
            executor.sync_to(eff_metal_dir, remote_src)
            executor.run(
                ["make", "-C", remote_src, f"BUILD_DIR={remote_build}", "-j"],
                timeout=600.0,
                check=True,
            )
            build_dir = remote_build
        else:
            build_dir = work_dir

        caps_res = _run_metal_probe(executor, build_dir, "probe_metal_caps", timeout_s=60.0)
        if not caps_res.ok:
            raise RuntimeError(f"probe_metal_caps failed: {caps_res.error}")
        caps = MetalDeviceCaps.model_validate(caps_res.data)

        selftest_res = _run_metal_probe(executor, build_dir, "kf_metal_selftest", timeout_s=120.0)
        gpu_ok = (
            selftest_res.ok
            and bool(selftest_res.data.get("pass", False))
            and bool(selftest_res.data.get("gpu_timer_verified", False))
            and bool(selftest_res.data.get("rebind_verified", False))
        )

        cheat_res = _run_metal_probe(
            executor,
            build_dir,
            "kf_metal_selftest",
            ["--simulate-cheat"],
            timeout_s=120.0,
            expect_nonzero_exit=True,
        )
        cheat_caught = (
            cheat_res.exit_code != 0
            and bool(cheat_res.data.get("gpu_timer_verified", False))
            and not bool(cheat_res.data.get("rebind_verified", True))
        )

        bw_args = ["--quick"] if self.quick_bw else []
        bw_res = _run_metal_probe(executor, build_dir, "probe_metal_bw", bw_args, timeout_s=600.0)

        tgs = max(64, caps.gpu_core_count * 32) if caps.gpu_core_count > 0 else 640
        comp_res = _run_metal_probe(
            executor,
            build_dir,
            "probe_metal_compute",
            ["--tgs", str(tgs)],
            timeout_s=300.0,
        )

        peak_dram_read = 0.0
        if bw_res.ok and bw_res.data:
            peak_dram_read = float(bw_res.data.get("peak_dram_read_gb_s") or 0.0)
        q4_args = ["--peak-bw-gb-s", f"{peak_dram_read:.2f}"] if peak_dram_read > 0 else []
        q4_res = _run_metal_probe(
            executor,
            build_dir,
            "probe_metal_quant_matvec",
            q4_args,
            timeout_s=300.0,
        )

        report = MetalCalibrationReport(
            os_type="darwin",
            metal_std=caps.metal_std,
            device_caps=caps,
            gpu_timer_selftest_ok=gpu_ok,
            rebind_cheat_caught=cheat_caught,
            cupti_selftest_ok=gpu_ok,
            cupti_cheat_caught=cheat_caught,
            selftest=selftest_res,
            cheat_test=cheat_res,
            probes={
                "probe_metal_bw": bw_res,
                "probe_metal_compute": comp_res,
                "probe_metal_quant_matvec": q4_res,
            },
        )
        if self.report_path is not None:
            save_metal_report(report, self.report_path)
        if self.skills_dir is not None:
            write_metal_measured_skill(report, self.skills_dir)
        return report

    def profile(
        self,
        executor: BaseExecutor,
        command: Sequence[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Profile ``command`` using ``xcrun xctrace`` Metal System Trace."""
        result = self.profiler.profile_trace(executor, command, **kwargs)
        return result.model_dump(mode="json")

    def skill_dir_name(self, caps: Any = None) -> str:
        """Return ``apple-metal-hardware`` regardless of specific Apple Silicon generation."""
        _ = caps
        return "apple-metal-hardware"
