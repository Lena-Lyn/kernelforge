# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Engine-level acceptance gates: PDL race control, tree audit, KL/thinking diff, and VRAM budget."""

from kernelforge.acceptance.kl_diff_gate import (
    KlGateResult,
    PairedSample,
    SpeedStats,
    bootstrap_speed_stats,
    compute_distribution_kl_js,
    evaluate_http_ab,
    evaluate_offline_pairs,
)
from kernelforge.acceptance.pdl_gate import (
    PdlGateResult,
    arch_flag_from_compute_cap,
    run_pdl_gate,
)
from kernelforge.acceptance.tree_audit import (
    TreeAuditIssue,
    TreeAuditResult,
    audit_tree_records,
    audit_tree_traces,
)
from kernelforge.acceptance.vram_gate import (
    VramGateResult,
    VramSnapshot,
    check_vram_budget,
    parse_nvidia_smi_used_mib,
)

__all__ = [
    "KlGateResult",
    "PairedSample",
    "PdlGateResult",
    "SpeedStats",
    "TreeAuditIssue",
    "TreeAuditResult",
    "VramGateResult",
    "VramSnapshot",
    "arch_flag_from_compute_cap",
    "audit_tree_records",
    "audit_tree_traces",
    "bootstrap_speed_stats",
    "check_vram_budget",
    "compute_distribution_kl_js",
    "evaluate_http_ab",
    "evaluate_offline_pairs",
    "parse_nvidia_smi_used_mib",
    "run_pdl_gate",
]
