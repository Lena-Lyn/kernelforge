# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Cross-OS Nsight profiling bridge, metric resolver, and hotspot scanner exports."""

from .bridge import (
    ProfilerBridge,
    ProfilerError,
    ProfileResult,
    is_counter_error_output,
)
from .metrics import (
    DRAM_METRIC_ALIASES,
    WARP_STALL_REASONS,
    KernelProfileRecord,
    build_ncu_clock_args,
    build_ncu_metric_list,
    parse_compute_cap,
    parse_ncu_csv,
    parse_ncu_version,
    parse_nsys_stats_csv,
    resolve_dram_metrics,
    sanitize_ncu_sections,
)
from .scanner import (
    STALL_ACTION_MAP,
    ScanHotspot,
    rank_hotspots,
    render_scan_markdown,
)

__all__ = [
    "DRAM_METRIC_ALIASES",
    "KernelProfileRecord",
    "ProfileResult",
    "ProfilerBridge",
    "ProfilerError",
    "STALL_ACTION_MAP",
    "ScanHotspot",
    "WARP_STALL_REASONS",
    "build_ncu_clock_args",
    "build_ncu_metric_list",
    "is_counter_error_output",
    "parse_compute_cap",
    "parse_ncu_csv",
    "parse_ncu_version",
    "parse_nsys_stats_csv",
    "rank_hotspots",
    "render_scan_markdown",
    "resolve_dram_metrics",
    "sanitize_ncu_sections",
]
