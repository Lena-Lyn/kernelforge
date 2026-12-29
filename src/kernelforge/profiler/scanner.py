# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Stall-reason diagnosis hints adapted from NVlabs/kda (Apache-2.0):
#   upstream/kda/skills/kernel-profiling/reference/ncu.md

"""Roofline hotspot ranking and Markdown scan report rendering."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from .metrics import KernelProfileRecord

STALL_ACTION_MAP: dict[str, str] = {
    "long_scoreboard": (
        "Increase memory-level parallelism (more independent loads in flight, "
        "cp.async/TMA software pipelining, or better L2 locality)."
    ),
    "short_scoreboard": (
        "Reduce shared-memory latency/bank conflicts and interleave independent "
        "instructions between MUFU or shared-memory producer/consumer steps."
    ),
    "wait": (
        "Break fixed-latency dependency chains by unrolling/interleaving independent "
        "accumulators or increasing resident warps."
    ),
    "barrier": (
        "Balance per-warp work before CTA barriers, replace CTA sync with warp-level "
        "primitives where valid, or use fine-grained async mbarriers."
    ),
    "membar": (
        "Narrow fence scopes and hoist unnecessary memory barriers off the critical warp path."
    ),
    "math_pipe_throttle": (
        "Move work off the saturated math pipe (e.g. approximate XU/MUFU ops via FMA "
        "polynomials or hoist address math to the uniform datapath)."
    ),
    "mio_throttle": (
        "Issue fewer, wider shared-memory or MUFU instructions (vectorized ld/st.shared "
        "and register reuse)."
    ),
    "lg_throttle": (
        "Widen global/local loads and stores and eliminate local-memory spills or "
        "runtime-indexed stack arrays."
    ),
    "tex_throttle": (
        "Reduce LSU/texture request pressure via vectorized accesses and shared-memory staging."
    ),
    "not_selected": (
        "Warps are eligible but waiting for issue slots; remove redundant instructions "
        "through fusion, wider vectors, or uniform-datapath hoisting."
    ),
    "branch_resolving": (
        "Simplify loop/control predicates and enforce warp-uniform control flow to avoid "
        "divergence stalls."
    ),
    "dispatch_stall": (
        "Check instruction fetch alignment, pipeline hazards, and reduce register/issue pressure."
    ),
    "drain": (
        "Short kernel or tail drain overhead; fuse adjacent kernels or increase per-CTA work."
    ),
    "no_instruction": (
        "Reduce hot-loop code size (less aggressive unrolling, outline cold paths) to "
        "avoid instruction-cache misses."
    ),
    "sleeping": (
        "Verify backoff/nanosleep durations or warp-specialized producer/consumer balance."
    ),
    "misc": (
        "Inspect per-instruction SASS samples and scheduler stalls for uncategorized hazards."
    ),
}


class ScanHotspot(BaseModel):
    """Ranked kernel optimization opportunity derived from profiler measurements."""

    kernel_name: str
    total_time_us: float
    time_share_pct: float
    dram_pct: float
    sm_pct: float
    headroom_pct: float
    priority_score: float
    dominant_stall: str
    registers: int | None = None
    occupancy_pct: float | None = None
    recommended_actions: list[str] = Field(default_factory=list)


def _weighted_avg(pairs: list[tuple[float, float]]) -> float:
    if not pairs:
        return 0.0
    total_w = sum(w for _, w in pairs if w > 0.0)
    if total_w > 0.0:
        return sum(v * w for v, w in pairs if w > 0.0) / total_w
    return sum(v for v, _ in pairs) / len(pairs)


def _build_actions(
    *,
    dram_pct: float,
    sm_pct: float,
    dominant_stall: str,
    registers: int | None,
    occupancy_pct: float | None,
    local_mem_insts: float,
) -> list[str]:
    actions: list[str] = []
    if sm_pct >= 70.0 and dram_pct < 50.0:
        actions.append("Compute-bound profile: inspect active math/tensor pipe utilization and instruction mix.")
    elif dram_pct >= 70.0 and sm_pct < 50.0:
        actions.append("Memory-bandwidth-bound profile: reduce bytes moved (fusion, quantization, or L2 reuse).")
    elif sm_pct < 40.0 and dram_pct < 40.0:
        actions.append("Low SM and DRAM utilization: focus on latency hiding, grid waves, or kernel fusion.")

    stall_hint = STALL_ACTION_MAP.get(dominant_stall)
    if stall_hint:
        actions.append(stall_hint)

    if local_mem_insts > 0.0:
        actions.append(
            f"Eliminate local-memory traffic ({local_mem_insts:.0f} ld/st insts): check spills and dynamic stack arrays."
        )
    if registers is not None and registers >= 128:
        actions.append(
            f"High register count ({registers} regs/thread): tune launch bounds or shrink live state."
        )
    if occupancy_pct is not None and occupancy_pct < 25.0:
        actions.append(
            f"Low achieved occupancy ({occupancy_pct:.1f}%): check grid size, tail imbalance, or shared-memory/reg limits."
        )
    return actions


def rank_hotspots(
    records: Sequence[KernelProfileRecord],
    top_n: int = 8,
    min_headroom_pct: float = 5.0,
) -> list[ScanHotspot]:
    """Aggregate records by kernel name and rank by roofline-weighted time headroom."""
    if not records or top_n <= 0:
        return []

    grouped: dict[str, list[KernelProfileRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.kernel_name].append(rec)

    totals_by_kernel = {
        name: sum(r.duration_us or 0.0 for r in group)
        for name, group in grouped.items()
    }
    grand_total_us = sum(totals_by_kernel.values())

    hotspots: list[ScanHotspot] = []
    for kernel_name, group in grouped.items():
        total_time_us = totals_by_kernel[kernel_name]
        time_share_pct = (
            100.0 * total_time_us / grand_total_us if grand_total_us > 0.0 else 0.0
        )

        dram_pairs = [
            (r.dram_throughput_pct, r.duration_us or 0.0)
            for r in group
            if r.dram_throughput_pct is not None
        ]
        sm_pairs = [
            (r.sm_throughput_pct, r.duration_us or 0.0)
            for r in group
            if r.sm_throughput_pct is not None
        ]
        occ_pairs = [
            (r.occupancy_pct, r.duration_us or 0.0)
            for r in group
            if r.occupancy_pct is not None
        ]
        dram_pct = _weighted_avg(dram_pairs)
        sm_pct = _weighted_avg(sm_pairs)
        occupancy_pct = _weighted_avg(occ_pairs) if occ_pairs else None
        regs_candidates = [
            r.registers_per_thread for r in group if r.registers_per_thread is not None
        ]
        registers = max(regs_candidates) if regs_candidates else None
        local_mem_total = sum(r.local_mem_insts or 0.0 for r in group)

        peak_util = max(dram_pct, sm_pct)
        headroom_pct = max(0.0, 100.0 - peak_util)
        if headroom_pct < min_headroom_pct:
            continue

        priority_score = max(0.0, time_share_pct * (1.0 - peak_util / 100.0))

        stall_buckets: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for rec in group:
            weight = rec.duration_us or 0.0
            for reason, ratio in rec.warp_stall_ratios.items():
                if reason == "selected":
                    continue
                stall_buckets[reason].append((ratio, weight))

        if stall_buckets:
            dominant_stall = max(
                stall_buckets.items(),
                key=lambda item: _weighted_avg(item[1]),
            )[0]
        else:
            dominant_stall = "unknown"

        actions = _build_actions(
            dram_pct=dram_pct,
            sm_pct=sm_pct,
            dominant_stall=dominant_stall,
            registers=registers,
            occupancy_pct=occupancy_pct,
            local_mem_insts=local_mem_total,
        )

        hotspots.append(
            ScanHotspot(
                kernel_name=kernel_name,
                total_time_us=round(total_time_us, 4),
                time_share_pct=round(time_share_pct, 4),
                dram_pct=round(dram_pct, 2),
                sm_pct=round(sm_pct, 2),
                headroom_pct=round(headroom_pct, 2),
                priority_score=round(priority_score, 4),
                dominant_stall=dominant_stall,
                registers=registers,
                occupancy_pct=round(occupancy_pct, 2) if occupancy_pct is not None else None,
                recommended_actions=actions,
            )
        )

    hotspots.sort(key=lambda h: (h.priority_score, h.total_time_us), reverse=True)
    return hotspots[:top_n]


def render_scan_markdown(
    hotspots: Sequence[ScanHotspot],
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render ranked profiling hotspots into a structured Markdown report."""
    lines = ["# KernelForge Hotspot Scan", ""]
    if metadata:
        lines.append("## Metadata")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        for key, value in metadata.items():
            lines.append(f"| {key} | `{value}` |")
        lines.append("")

    lines.append("## Ranked Hotspots")
    lines.append("")
    if not hotspots:
        lines.append("_No kernels met the minimum headroom threshold._")
        lines.append("")
        return "\n".join(lines)

    lines.append(
        "| Rank | Kernel | Time (us) | Share (%) | DRAM (%) | SM (%) | Headroom (%) | Score | Dominant Stall | Regs | Occ (%) |"
    )
    lines.append(
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"
    )
    for rank, spot in enumerate(hotspots, start=1):
        regs = str(spot.registers) if spot.registers is not None else "-"
        occ = f"{spot.occupancy_pct:.1f}" if spot.occupancy_pct is not None else "-"
        name = spot.kernel_name.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{name}` | {spot.total_time_us:.2f} | {spot.time_share_pct:.2f} "
            f"| {spot.dram_pct:.1f} | {spot.sm_pct:.1f} | {spot.headroom_pct:.1f} "
            f"| {spot.priority_score:.2f} | `{spot.dominant_stall}` | {regs} | {occ} |"
        )
    lines.append("")

    lines.append("## Recommended Actions")
    lines.append("")
    for rank, spot in enumerate(hotspots, start=1):
        lines.append(f"### {rank}. `{spot.kernel_name}`")
        lines.append("")
        if spot.recommended_actions:
            for action in spot.recommended_actions:
                lines.append(f"- {action}")
        else:
            lines.append("- Collect full Nsight Compute section data for instruction-level diagnosis.")
        lines.append("")

    return "\n".join(lines)
