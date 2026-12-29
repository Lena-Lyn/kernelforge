# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publication-grade HTML5/SVG/PDF forensic reporting engine for KernelForge."""

from kernelforge.reporting.analyzer import (
    ABSampleGroup,
    AnalysisReport,
    BandwidthPoint,
    CouplingVerdict,
    E2EComparison,
    E2EDimension,
    HardwareSpec,
    KernelAssessment,
    LayoutPoint,
    MeasuredMetric,
    RegisterForensics,
    RejectedRound,
    analyze_report,
    classify_kernel,
    parse_e2e_pair,
    parse_ledger,
    parse_measured_md,
    parse_ptxas_log,
)
from kernelforge.reporting.charts import (
    svg_ab_speedup,
    svg_bw_cliff,
    svg_e2e_scorecard,
    svg_register_spills,
    svg_roofline,
)
from kernelforge.reporting.manual_pdf import (
    ReportResult,
    count_pdf_pages,
    find_chrome_binary,
    render_manual_html,
    render_manual_pdf,
)

__all__ = [
    "ABSampleGroup",
    "AnalysisReport",
    "BandwidthPoint",
    "CouplingVerdict",
    "E2EComparison",
    "E2EDimension",
    "HardwareSpec",
    "KernelAssessment",
    "LayoutPoint",
    "MeasuredMetric",
    "RegisterForensics",
    "RejectedRound",
    "ReportResult",
    "analyze_report",
    "classify_kernel",
    "count_pdf_pages",
    "find_chrome_binary",
    "parse_e2e_pair",
    "parse_ledger",
    "parse_measured_md",
    "parse_ptxas_log",
    "render_manual_html",
    "render_manual_pdf",
    "svg_ab_speedup",
    "svg_bw_cliff",
    "svg_e2e_scorecard",
    "svg_register_spills",
    "svg_roofline",
]
