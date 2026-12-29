# SPDX-License-Identifier: Apache-2.0
"""Typed Pydantic v2 schemas for KernelForge's 4-stage automation workflows."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HotspotSelection(BaseModel):
    """Structured selection of a kernel hotspot for contract synthesis."""

    kernel_name: str
    operator: str
    source_paths: list[str] = Field(default_factory=list)
    time_share_pct: float = 0.0
    headroom_pct: float = 0.0
    priority_score: float = 0.0
    dominant_stall: str = ""
    rationale: str = ""


class ContractSynthesisOutput(BaseModel):
    """Output emitted by the architect role when synthesizing a task contract."""

    task_name: str
    operator: str
    contract_path: str
    harness_path: str = ""
    holdout_manifest_path: str = ""
    summary: str = ""
    risks: list[str] = Field(default_factory=list)


class ContractReviewVerdict(BaseModel):
    """Fresh read-only review verdict over a synthesized task contract."""

    verdict: Literal["pass", "fix", "blocked"]
    summary: str
    issues: list[str] = Field(default_factory=list)
    evidence_files: list[str] = Field(default_factory=list)
    leak_risk: bool = False
    anti_cheat_gaps: list[str] = Field(default_factory=list)


class OptimizationStepSummary(BaseModel):
    """Summary of one fresh-session optimization round."""

    round_index: int
    role_name: str
    backend: str
    git_sha: str
    accepted: bool
    improved: bool
    geomean_speedup: float | None = None
    best_speedup: float | None = None
    best_sha: str = ""
    reverted: bool = False
    hypothesis: str = ""
    failure_mode: str = ""
    agent_status: str = ""
    judge_feedback: str = ""
    duration_s: float = 0.0
    usage: dict[str, int] = Field(default_factory=dict)


class IntakeVerdict(BaseModel):
    """Read-only cross-model intake verdict before engine integration."""

    verdict: Literal["pass", "reject", "blocked"]
    summary: str
    approved_files: list[str] = Field(default_factory=list)
    excluded_reasons: list[str] = Field(default_factory=list)
    safety_issues: list[str] = Field(default_factory=list)
    precision_risks: list[str] = Field(default_factory=list)
    feature_flag: str = ""


class PilotGateResult(BaseModel):
    """Result of a single acceptance gate executed during Pilot."""

    name: str
    passed: bool
    detail: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)


class PilotVerdict(BaseModel):
    """Combined Pilot validation result on an isolated engine build."""

    passed: bool
    feature_flag: str
    patch_applied: bool
    gates: list[PilotGateResult] = Field(default_factory=list)
    summary: str = ""
    rollback_performed: bool = False


class LandVerdict(BaseModel):
    """Final Compare + Land outcome for integrating a verified kernel."""

    decision: Literal["accept", "reject", "inconclusive"]
    landed: bool
    branch_name: str = ""
    landed_sha: str = ""
    reverted: bool = False
    ab_speedup: float | None = None
    ab_ci_low: float | None = None
    ab_ci_high: float | None = None
    memory_recorded_id: str = ""
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
