# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Peak VRAM and post-run memory leak acceptance gate."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field


class VramSnapshot(BaseModel):
    """Peak and post-run VRAM usage (in MiB) measured around an engine or benchmark run."""

    peak_used_mib: float
    post_run_used_mib: float
    total_mib: float | None = None


class VramGateResult(BaseModel):
    """Outcome of comparing candidate VRAM footprint and leak delta against baseline."""

    passed: bool
    baseline_peak_mib: float
    candidate_peak_mib: float
    peak_delta_mib: float
    peak_delta_pct: float
    baseline_post_mib: float
    candidate_post_mib: float
    post_delta_mib: float
    failures: list[str] = Field(default_factory=list)


def parse_nvidia_smi_used_mib(output: str) -> float:
    """Parse memory.used output from nvidia-smi --format=csv,noheader,nounits."""
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        token = stripped.split(",")[0].strip()
        return float(token)
    raise ValueError(f"Could not parse VRAM usage in MiB from output: {output!r}")


def check_vram_budget(
    baseline: VramSnapshot,
    candidate: VramSnapshot,
    *,
    max_peak_delta_mib: float = 256.0,
    max_peak_delta_pct: float = 5.0,
    max_post_delta_mib: float = 64.0,
    total_vram_mib: float | None = None,
    max_vram_ratio: float = 0.98,
) -> VramGateResult:
    """Validate candidate peak VRAM and post-run residual delta against baseline."""
    vals = (
        baseline.peak_used_mib,
        baseline.post_run_used_mib,
        candidate.peak_used_mib,
        candidate.post_run_used_mib,
    )
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        raise ValueError("VRAM measurements must be finite non-negative values in MiB")

    peak_delta = candidate.peak_used_mib - baseline.peak_used_mib
    peak_delta_pct = (
        (peak_delta / baseline.peak_used_mib * 100.0)
        if baseline.peak_used_mib > 0.0
        else (0.0 if peak_delta <= 0.0 else float("inf"))
    )
    post_delta = candidate.post_run_used_mib - baseline.post_run_used_mib

    failures: list[str] = []
    if peak_delta > max_peak_delta_mib:
        failures.append(
            f"peak VRAM delta {peak_delta:.1f} MiB exceeds max_peak_delta_mib={max_peak_delta_mib:.1f}"
        )
    if peak_delta_pct > max_peak_delta_pct:
        failures.append(
            f"peak VRAM delta {peak_delta_pct:.2f}% exceeds max_peak_delta_pct={max_peak_delta_pct:.2f}%"
        )
    if post_delta > max_post_delta_mib:
        failures.append(
            f"post-run VRAM delta {post_delta:.1f} MiB exceeds max_post_delta_mib={max_post_delta_mib:.1f} "
            "(possible memory leak)"
        )

    effective_total = (
        total_vram_mib
        if total_vram_mib is not None
        else (candidate.total_mib if candidate.total_mib is not None else baseline.total_mib)
    )
    if effective_total is not None and effective_total > 0.0:
        ceiling = effective_total * max_vram_ratio
        if candidate.peak_used_mib > ceiling:
            failures.append(
                f"candidate peak VRAM {candidate.peak_used_mib:.1f} MiB exceeds ceiling "
                f"{ceiling:.1f} MiB ({max_vram_ratio * 100.0:.1f}% of {effective_total:.1f} MiB)"
            )

    return VramGateResult(
        passed=not failures,
        baseline_peak_mib=baseline.peak_used_mib,
        candidate_peak_mib=candidate.peak_used_mib,
        peak_delta_mib=peak_delta,
        peak_delta_pct=peak_delta_pct,
        baseline_post_mib=baseline.post_run_used_mib,
        candidate_post_mib=candidate.post_run_used_mib,
        post_delta_mib=post_delta,
        failures=failures,
    )
