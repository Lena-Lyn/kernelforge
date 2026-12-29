# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Render sanitized measured hardware reference Markdown for architecture skills."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kernelforge.calibration.runner import CalibrationReport, ProbeResult

BEGIN_MARKER = "<!-- BEGIN:KF_MEASURED -->"
END_MARKER = "<!-- END:KF_MEASURED -->"


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "n/a"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_bytes_kb(val: int) -> str:
    return f"{val / 1024.0:.1f} KB"


def _fmt_bytes_mb(val: int) -> str:
    return f"{val / (1024.0 * 1024.0):.1f} MB"


def _fmt_bytes_gb(val: int) -> str:
    return f"{val / (1024.0**3):.2f} GB"


def _probe_data(report: CalibrationReport, name: str) -> tuple[ProbeResult | None, dict[str, Any]]:
    res = report.probes.get(name)
    if res is None or not res.ok or not res.supported:
        return (res, {})
    return (res, res.data)


def _render_device_section(report: CalibrationReport) -> list[str]:
    caps = report.device_caps
    lines = [
        "## 1. Device Capabilities",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Device | {caps.device_name} |",
        f"| Compute Capability | `{caps.compute_cap}` (`sm_{caps.arch_code}`, family `{caps.arch_family}`) |",
        f"| SMs | {caps.sm_count} |",
        f"| Shared Memory / SM | {_fmt_bytes_kb(caps.smem_per_sm_bytes)} ({caps.smem_per_sm_bytes} B) |",
        f"| Max Shared Memory / Block (opt-in) | {_fmt_bytes_kb(caps.smem_per_block_optin_bytes)} ({caps.smem_per_block_optin_bytes} B) |",
        f"| L2 Cache | {_fmt_bytes_mb(caps.l2_cache_bytes)} |",
        f"| Registers / SM | {caps.regs_per_sm} |",
        f"| Max Threads / SM | {caps.max_threads_per_sm} |",
        f"| Warp Size | {caps.warp_size} |",
        f"| Memory Bus Width | {caps.mem_bus_width_bits}-bit |",
        f"| Total Device Memory | {_fmt_bytes_gb(caps.mem_total_bytes)} |",
        f"| SM Clock (probed / max) | {_fmt_num(caps.sm_clock_mhz, 0)} / {_fmt_num(caps.max_sm_clock_mhz, 0)} MHz (`{caps.clock_source}`) |",
        f"| Memory Clock (probed / max) | {_fmt_num(caps.mem_clock_mhz, 0)} / {_fmt_num(caps.max_mem_clock_mhz, 0)} MHz |",
        f"| Theoretical Peak Memory BW | {_fmt_num(caps.peak_mem_bw_gb_s, 1)} GB/s |",
        f"| Cooperative / Cluster Launch | `{caps.cooperative_launch}` / `{caps.cluster_launch}` |",
        f"| TMEM / tcgen05 / wgmma / block-scaled `mma.sync` | `{caps.has_tmem}` / `{caps.has_tcgen05}` / `{caps.has_wgmma}` / `{caps.has_block_scaled_mma_sync}` |",
        f"| Driver / CUDA Runtime | `{report.driver_version or caps.cuda_driver_version}` / `{report.toolkit_version or caps.cuda_runtime_version}` |",
        f"| OS / Target Arch Flag | `{report.os_type}` / `{report.cuda_arch_flag}` |",
        "",
    ]
    return lines


def _render_gates_section(report: CalibrationReport) -> list[str]:
    pdl_res, pdl_data = _probe_data(report, "pdl_race_control")
    if pdl_res is None:
        pdl_status = "not run"
    elif not pdl_res.supported:
        pdl_status = f"unsupported ({pdl_res.data.get('reason', 'arch limit')})"
    elif pdl_data:
        pdl_status = (
            f"`{'PASS' if pdl_data.get('pass') else 'FAIL'}` "
            f"(good_errors={pdl_data.get('good_errors')}, broken_errors={pdl_data.get('broken_errors')}, "
            f"replays={pdl_data.get('replays')})"
        )
    else:
        pdl_status = f"failed ({pdl_res.error or 'unknown'})"

    return [
        "## 2. Verification Gates",
        "",
        "| Gate | Status |",
        "| --- | --- |",
        f"| CUPTI Activity Self-Test (`cuda_graph` + `eager`) | `{'PASS' if report.cupti_selftest_ok else 'FAIL'}` |",
        f"| `graph_rebind` Anti-Cheat Control (`--simulate-cheat`) | `{'CAUGHT' if report.cupti_cheat_caught else 'MISSED'}` |",
        f"| PDL Race Positive Control | {pdl_status} |",
        "",
    ]


def _render_mma_section(report: CalibrationReport) -> list[str]:
    res, data = _probe_data(report, "probe_mma_sm120")
    if res is None or not data:
        return []
    rows = [r for r in data.get("results", []) if r.get("supported", False)]
    if not rows:
        return []
    lines = [
        "## 3. Warp-Level `mma.sync` Throughput",
        "",
        f"Measured at SM clock {_fmt_num(data.get('sm_clock_mhz'), 0)} MHz (`chains={data.get('chains')}`, `iters={data.get('iters')}`).",
        "",
        "| Variant | Shape | Types | Warps/SM | Cycles/Inst/Warp | Insts/Clk/SM | Effective TFLOPS |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| `{row.get('name')}` | `{row.get('shape')}` | `{row.get('dtype')}` | "
            f"{row.get('warps_per_sm')} | {_fmt_num(row.get('cycles_per_inst_per_warp'), 2)} | "
            f"{_fmt_num(row.get('insts_per_clk_per_sm'), 3)} | {_fmt_num(row.get('effective_tflops'), 1)} |"
        )
    lines.append("")
    return lines


def _render_bw_and_fma_section(report: CalibrationReport) -> list[str]:
    lines: list[str] = []
    _, ldg = _probe_data(report, "ldg_sweep")
    _, fma = _probe_data(report, "fma_and_read")
    if not ldg and not fma:
        return lines

    lines.extend(["## 4. Compute & Streaming Memory Bandwidth", ""])
    if fma:
        lines.extend(
            [
                "| Metric | Value |",
                "| --- | --- |",
                f"| FP32 FMA Throughput | {_fmt_num(fma.get('fp32_fma_tflops'), 2)} TFLOPS ({_fmt_num(fma.get('fp32_ffma_per_clk_per_sm'), 2)} FFMA/clk/SM) |",
                f"| FP64 FMA Throughput | {_fmt_num(fma.get('fp64_fma_tflops'), 2)} TFLOPS ({_fmt_num(fma.get('fp64_dfma_per_clk_per_sm'), 2)} DFMA/clk/SM) |",
                f"| FP64 `exp` Throughput | {_fmt_num(fma.get('fp64_gexp_s'), 3)} Gexp/s ({_fmt_num(fma.get('fp64_exp_per_clk_per_sm'), 4)} exp/clk/SM) |",
                "",
            ]
        )
    bw_rows = ldg.get("read_bw", []) if ldg else fma.get("read_bw", [])
    if bw_rows:
        best_bw = max(bw_rows, key=lambda r: float(r.get("gb_s", 0.0)))
        lines.extend(
            [
                f"Peak streaming `__ldcs` read BW: **{_fmt_num(best_bw.get('gb_s'), 1)} GB/s** "
                f"(at `blocks_per_sm={best_bw.get('blocks_per_sm')}`, `threads={best_bw.get('threads')}`).",
                "",
                "| Blocks/SM | Threads/Block | Read BW (GB/s) |",
                "| ---: | ---: | ---: |",
            ]
        )
        for row in bw_rows:
            lines.append(
                f"| {row.get('blocks_per_sm')} | {row.get('threads')} | {_fmt_num(row.get('gb_s'), 1)} |"
            )
        lines.append("")
    return lines


def _render_tma_section(report: CalibrationReport) -> list[str]:
    res, data = _probe_data(report, "tma_sweep")
    if res is None or not data:
        return []
    rows = data.get("results", [])
    if not rows:
        return []
    top_rows = sorted(rows, key=lambda r: float(r.get("med_tb_s", 0.0)), reverse=True)[:12]
    lines = [
        "## 5. TMA Streaming Bandwidth (Top Configurations)",
        "",
        f"Negative controls passed: `{data.get('controls_ok')}` (dynamic SMEM cap: {_fmt_bytes_kb(int(data.get('max_smem_cap_bytes', 0)))}).",
        "",
        "| Form | Consumer | Order | Issue | CPS | Copy (B) | Stages | Median (TB/s) | Best (TB/s) | Copies/us/SM | Check |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in top_rows:
        lines.append(
            f"| `{row.get('form')}` | `{row.get('cons')}` | `{row.get('order')}` | `{row.get('issue')}` | "
            f"{row.get('cps')} | {row.get('copy_bytes')} | {row.get('stages')} | "
            f"{_fmt_num(row.get('med_tb_s'), 3)} | {_fmt_num(row.get('best_tb_s'), 3)} | "
            f"{_fmt_num(row.get('copies_per_us_per_sm'), 1)} | `{row.get('check')}` |"
        )
    lines.append("")
    return lines


def _render_latency_section(report: CalibrationReport) -> list[str]:
    lines: list[str] = []
    _, op_data = _probe_data(report, "op_latency")
    if op_data and op_data.get("results"):
        lines.extend(
            [
                "## 6. Primitive Dependent-Chain Latency (`clock64`)",
                "",
                "| Grid | Threads | Operation | Cycles/Op |",
                "| ---: | ---: | --- | ---: |",
            ]
        )
        for row in op_data["results"]:
            lines.append(
                f"| {row.get('grid')} | {row.get('threads')} | `{row.get('op')}` | {_fmt_num(row.get('cycles_per_op'), 2)} |"
            )
        lines.append("")

    _, fx_data = _probe_data(report, "fixed_costs")
    if fx_data and fx_data.get("results"):
        lines.extend(
            [
                "## 7. Fixed Graph-Node Costs (CUPTI, Cold vs Warm L2)",
                "",
                "| Case | Grid | Block | Cold (us) | Warm (us) | Cold - Warm (us) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in fx_data["results"]:
            lines.append(
                f"| `{row.get('case')}` | {row.get('grid')} | {row.get('block')} | "
                f"{_fmt_num(row.get('cold_us'), 3)} | {_fmt_num(row.get('warm_us'), 3)} | "
                f"{_fmt_num(row.get('delta_cold_minus_warm_us'), 3)} |"
            )
        lines.append("")

    _, lc_data = _probe_data(report, "launch_cost")
    if lc_data and lc_data.get("results"):
        lines.extend(
            [
                "## 8. Launch Overhead (Eager vs Graph)",
                "",
                "| Spin Cycles | Mode | Blocker | Events Med (us) | GPU Period Med (us) | In-Kernel Med (us) |",
                "| ---: | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for row in lc_data["results"]:
            lines.append(
                f"| {row.get('spin_cycles')} | `{row.get('mode')}` | `{row.get('blocker')}` | "
                f"{_fmt_num(row.get('events_median_us'), 3)} | {_fmt_num(row.get('gpu_period_median_us'), 3)} | "
                f"{_fmt_num(row.get('in_kernel_median_us'), 3)} |"
            )
        lines.append("")

    return lines


def _render_sync_and_cluster_section(report: CalibrationReport) -> list[str]:
    lines: list[str] = []
    _, cs_data = _probe_data(report, "cluster_sync_latency")
    if cs_data and cs_data.get("results"):
        lines.extend(
            [
                "## 9. Cluster & GPU-Scope Sync Latency",
                "",
                "| Cluster Size | Grid | Mechanism | Median (cyc) | Max (cyc) |",
                "| ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for row in cs_data["results"]:
            lines.append(
                f"| {row.get('cluster_size')} | {row.get('grid')} | `{row.get('mechanism')}` | "
                f"{_fmt_num(row.get('median_cycles'), 1)} | {_fmt_num(row.get('max_cycles'), 1)} |"
            )
        lines.append("")

    _, co_data = _probe_data(report, "cluster_occupancy")
    if co_data and co_data.get("results"):
        lines.extend(
            [
                "## 10. Cluster Occupancy",
                "",
                "| Dynamic SMEM (B) | Cluster Size | Max Active Clusters | Max Active CTAs | Supported |",
                "| ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for row in co_data["results"]:
            if row.get("supported"):
                lines.append(
                    f"| {row.get('smem_bytes')} | {row.get('cluster_size')} | "
                    f"{row.get('max_active_clusters')} | {row.get('max_active_ctas')} | `true` |"
                )
        lines.append("")

    _, xs_data = _probe_data(report, "cross_sm_sync")
    if xs_data and xs_data.get("grid_barrier"):
        lines.extend(
            [
                "## 11. Cross-SM Sync & Publish Latency",
                "",
                f"Dynamic SMEM used to isolate 1 CTA/SM: {_fmt_bytes_kb(int(xs_data.get('dynamic_smem_bytes', 0)))} (`blocks_per_sm={xs_data.get('blocks_per_sm')}`).",
                "",
                "| Grid | Mode | Median (ns) | Min (ns) |",
                "| ---: | --- | ---: | ---: |",
            ]
        )
        for row in xs_data["grid_barrier"]:
            lines.append(
                f"| {row.get('grid')} | `{row.get('mode')}` | {_fmt_num(row.get('median_ns'), 1)} | {_fmt_num(row.get('min_ns'), 1)} |"
            )
        lines.append("")

    return lines


def _render_hints_section(report: CalibrationReport) -> list[str]:
    caps = report.device_caps
    hints: list[str] = []
    if caps.has_block_scaled_mma_sync:
        hints.append(
            "- Use warp-level `mma.sync.aligned` block-scaled instructions (`m16n8k64` `kind::mxf4nvf4.block_scale` and `m16n8k32` `kind::mxf8f6f4.block_scale`); do **not** emit `tcgen05` / TMEM instructions."
        )
    elif caps.has_tcgen05:
        hints.append(
            "- Hardware provides TMEM and `tcgen05.mma`; size accumulator pipelines to TMEM column capacity and cluster multicast limits."
        )
    elif caps.has_wgmma:
        hints.append(
            "- Hardware provides `wgmma` warpgroup tensor instructions without TMEM or `tcgen05`."
        )
    hints.append(
        f"- Cap per-CTA dynamic shared memory at <= 90% of opt-in limit ({_fmt_bytes_kb(int(caps.smem_per_block_optin_bytes * 0.90))}, hard limit {_fmt_bytes_kb(caps.smem_per_block_optin_bytes)})."
    )
    if caps.peak_mem_bw_gb_s > 0:
        hints.append(
            f"- Theoretical DRAM roofline ceiling: {_fmt_num(caps.peak_mem_bw_gb_s, 1)} GB/s; compare against measured `__ldcs` and TMA rates before choosing compute vs memory optimizations."
        )
    return ["## Optimization Constraints Derived From Hardware", "", *hints, ""]


def render_measured_markdown(report: CalibrationReport) -> str:
    """Render sanitized, auto-generated hardware reference Markdown inside marker tags."""
    caps = report.device_caps
    body: list[str] = [
        BEGIN_MARKER,
        f"# Measured Hardware Reference: {caps.arch_family.upper()} (`{caps.device_name}`)",
        "",
        f"> Auto-generated by KernelForge calibration (`schema={report.schema_version}`, `utc={report.created_at_utc}`). Do not edit between marker tags.",
        "",
    ]
    body.extend(_render_device_section(report))
    body.extend(_render_gates_section(report))
    body.extend(_render_mma_section(report))
    body.extend(_render_bw_and_fma_section(report))
    body.extend(_render_tma_section(report))
    body.extend(_render_latency_section(report))
    body.extend(_render_sync_and_cluster_section(report))
    body.extend(_render_hints_section(report))

    skipped = [
        f"- `{name}`: unsupported ({res.data.get('reason', 'arch limit')})"
        for name, res in report.probes.items()
        if not res.supported
    ]
    failed = [
        f"- `{name}`: failed (exit={res.exit_code})"
        for name, res in report.probes.items()
        if res.supported and not res.ok
    ]
    if skipped or failed:
        body.extend(["## Skipped / Failed Probes", "", *skipped, *failed, ""])

    body.append(END_MARKER)
    return "\n".join(body) + "\n"


def write_measured_skill(report: CalibrationReport, skills_root: Path | str) -> Path:
    """Write or update ``<skills_root>/<arch_family>-hardware/reference/measured.md``."""
    target = Path(skills_root) / f"{report.device_caps.arch_family}-hardware" / "reference" / "measured.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    generated = render_measured_markdown(report)

    if target.exists():
        existing = target.read_text(encoding="utf-8")
        start_idx = existing.find(BEGIN_MARKER)
        end_idx = existing.find(END_MARKER)
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            end_after = end_idx + len(END_MARKER)
            if end_after < len(existing) and existing[end_after] == "\n":
                end_after += 1
            updated = existing[:start_idx] + generated + existing[end_after:]
            target.write_text(updated, encoding="utf-8")
            return target
        separator = "\n\n" if existing.strip() else ""
        target.write_text(existing.rstrip() + separator + generated, encoding="utf-8")
        return target

    header = (
        f"<!-- KernelForge auto-calibrated hardware reference for {report.device_caps.arch_family} -->\n\n"
    )
    target.write_text(header + generated, encoding="utf-8")
    return target
