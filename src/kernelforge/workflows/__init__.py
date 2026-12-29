# SPDX-License-Identifier: Apache-2.0
"""KernelForge 4-stage automated kernel optimization workflows."""

from __future__ import annotations

from kernelforge.workflows.campaign import CampaignResult, run_campaign
from kernelforge.workflows.engine_to_kernel import EngineToKernelResult, run_engine_to_kernel
from kernelforge.workflows.kernel_to_engine import (
    KernelToEngineResult,
    run_compare_and_land,
    run_intake,
    run_kernel_to_engine,
    run_pilot,
)
from kernelforge.workflows.optimize import FlameChase, OptimizeResult, RalphLoop
from kernelforge.workflows.schemas import (
    ContractReviewVerdict,
    ContractSynthesisOutput,
    HotspotSelection,
    IntakeVerdict,
    LandVerdict,
    OptimizationStepSummary,
    PilotGateResult,
    PilotVerdict,
)

__all__ = [
    "CampaignResult",
    "ContractReviewVerdict",
    "ContractSynthesisOutput",
    "EngineToKernelResult",
    "FlameChase",
    "HotspotSelection",
    "IntakeVerdict",
    "KernelToEngineResult",
    "LandVerdict",
    "OptimizationStepSummary",
    "OptimizeResult",
    "PilotGateResult",
    "PilotVerdict",
    "RalphLoop",
    "run_campaign",
    "run_compare_and_land",
    "run_engine_to_kernel",
    "run_intake",
    "run_kernel_to_engine",
    "run_pilot",
]
