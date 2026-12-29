# SPDX-License-Identifier: Apache-2.0
"""Stage 3 workflow: kernel_to_engine (Intake -> Pilot -> Compare -> Land)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from kernelforge.acceptance.kl_diff_gate import evaluate_http_ab, evaluate_offline_pairs
from kernelforge.acceptance.pdl_gate import run_pdl_gate
from kernelforge.acceptance.tree_audit import audit_tree_traces
from kernelforge.acceptance.vram_gate import VramSnapshot, check_vram_budget
from kernelforge.agents import build_agent_backend
from kernelforge.agents.base import AgentBackend
from kernelforge.broker.gpu_broker import SingleGpuBroker
from kernelforge.config.models import CampaignSpec, EngineAdapterSpec, MachineProfile
from kernelforge.executors.base import BaseExecutor
from kernelforge.memory.store import ExperimentMemory, RejectedExperiment
from kernelforge.workflows.schemas import IntakeVerdict, LandVerdict, PilotGateResult, PilotVerdict


class KernelToEngineResult(BaseModel):
    """Aggregate artifact of the 4-step kernel_to_engine integration workflow."""

    task_name: str
    candidate_sha: str
    feature_flag: str
    intake_verdict: IntakeVerdict
    pilot_verdict: PilotVerdict | None = None
    land_verdict: LandVerdict | None = None
    passed: bool = False


def _git_run(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _format_feature_flag(adapter: EngineAdapterSpec, task_name: str) -> str:
    clean = "".join(c.upper() if c.isalnum() else "_" for c in task_name).strip("_") or "KERNEL"
    template = adapter.feature_flag_template or "KF_ENABLE_{TASK}"
    if "{TASK}" in template:
        return template.format(TASK=clean, task=clean.lower())
    if "{name}" in template:
        return template.format(name=clean.lower(), NAME=clean)
    return template


def _bootstrap_ci(ratios: list[float], rng_seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    arr = np.asarray(ratios, dtype=np.float64)
    if arr.size == 0:
        return 1.0, 1.0
    if arr.size == 1:
        val = float(arr[0])
        return val, val
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    medians = np.median(arr[idx], axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def _parse_latency_samples(stdout: str) -> list[float]:
    stripped = stdout.strip()
    if not stripped:
        return []
    try:
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            if isinstance(payload.get("samples_us"), list):
                return [float(x) for x in payload["samples_us"]]
            if isinstance(payload.get("samples_ms"), list):
                return [float(x) for x in payload["samples_ms"]]
            if "median_us" in payload:
                return [float(payload["median_us"])]
            if "median_ms" in payload:
                return [float(payload["median_ms"])]
        elif isinstance(payload, list):
            return [float(x) for x in payload]
    except (ValueError, TypeError):
        pass
    vals: list[float] = []
    for line in stripped.splitlines():
        token = line.strip()
        try:
            vals.append(float(token))
        except ValueError:
            continue
    return vals


def run_intake(
    *,
    reviewer: AgentBackend,
    task_name: str,
    candidate_sha: str,
    diff_text: str,
    ledger_summary: str,
    feature_flag: str,
    campaign_dir: Path,
) -> IntakeVerdict:
    """Execute a fresh read-only cross-model intake audit before engine integration."""
    prompt = "\n".join(
        [
            "You are a fresh, strictly READ-ONLY cross-model reviewer for KernelForge kernel_to_engine Intake.",
            "Do NOT edit files or run jobs. Return structured IntakeVerdict ('pass', 'reject', or 'blocked').",
            "",
            f"Task: {task_name}",
            f"Candidate git SHA: {candidate_sha}",
            f"Proposed reversible feature flag: {feature_flag}",
            "",
            "Ledger / Judge Summary:",
            ledger_summary,
            "",
            "Check launch safety, synchronization/PDL hazards, precision/rounding invariants,",
            "layout/aliasing safety, and state handling. Reject unsafe or untraceable candidates.",
            "",
            "Candidate Diff:",
            "```diff",
            diff_text,
            "```",
        ]
    )
    turn = reviewer.run_turn(
        prompt=prompt,
        cwd=campaign_dir,
        mode="plan",
        json_schema=IntakeVerdict,
        allow_writes=False,
    )
    if not turn.ok or turn.structured_output is None:
        verdict = IntakeVerdict(
            verdict="blocked",
            summary=f"Intake reviewer failed ({turn.status}): {turn.raw_stderr}",
            excluded_reasons=[turn.raw_stderr or turn.status],
            feature_flag=feature_flag,
        )
    else:
        verdict = IntakeVerdict.model_validate(turn.structured_output)
        if not verdict.feature_flag:
            verdict.feature_flag = feature_flag
    k2e_dir = campaign_dir / "k2e"
    k2e_dir.mkdir(parents=True, exist_ok=True)
    (k2e_dir / "intake.json").write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
    return verdict


def run_pilot(
    *,
    adapter: EngineAdapterSpec,
    campaign: CampaignSpec,
    executor: BaseExecutor,
    feature_flag: str,
    candidate_sha: str,
    campaign_dir: Path,
    patch_fn: Callable[[str], bool] | None = None,
    rollback_fn: Callable[[], None] | None = None,
    tree_trace_rows: Sequence[dict[str, Any]] | None = None,
    offline_pairs: Sequence[dict[str, Any]] | None = None,
    stock_http_url: str | None = None,
    candidate_http_url: str | None = None,
    http_prompts: Sequence[dict[str, Any]] | None = None,
    vram_baseline_mib: float | None = None,
    vram_candidate_mib: float | None = None,
    vram_baseline_post_run_mib: float | None = None,
    vram_post_run_mib: float | None = None,
    max_vram_delta_mib: float = 128.0,
    pdl_arch_flag: str | None = None,
) -> PilotVerdict:
    """Apply the candidate behind a reversible flag and execute configured acceptance gates."""
    gates: list[PilotGateResult] = []
    patch_applied = False
    rollback_done = False

    if patch_fn is not None:
        patch_applied = bool(patch_fn(feature_flag))
        gates.append(
            PilotGateResult(
                name="apply_patch",
                passed=patch_applied,
                detail="Applied candidate behind reversible flag" if patch_applied else "Patch failed",
            )
        )
        if not patch_applied:
            verdict = PilotVerdict(
                passed=False,
                feature_flag=feature_flag,
                patch_applied=False,
                gates=gates,
                summary=f"Failed to apply candidate {candidate_sha[:12]} behind {feature_flag}",
                rollback_performed=False,
            )
            _save_pilot(campaign_dir, verdict)
            return verdict

    if adapter.build_cmd:
        build_res = executor.run(
            adapter.build_cmd,
            cwd=adapter.repo_path,
            env={**adapter.env_defaults, feature_flag: "1"},
            timeout=1800.0,
            check=False,
        )
        gates.append(
            PilotGateResult(
                name="engine_build",
                passed=build_res.returncode == 0,
                detail=(build_res.stderr or build_res.stdout)[:1000],
            )
        )

    if campaign.require_pdl_gate:
        pdl_out = run_pdl_gate(executor=executor, arch_flag=pdl_arch_flag)
        pdl_ok = bool(pdl_out.get("pass", False)) if isinstance(pdl_out, dict) else bool(getattr(pdl_out, "passed", False))
        gates.append(
            PilotGateResult(
                name="pdl_gate",
                passed=pdl_ok,
                detail=str(pdl_out),
                metrics=pdl_out if isinstance(pdl_out, dict) else pdl_out.model_dump(mode="json"),
            )
        )

    if tree_trace_rows is not None:
        tree_out = audit_tree_traces(list(tree_trace_rows))
        tree_ok = bool(tree_out.get("pass", False)) if isinstance(tree_out, dict) else bool(getattr(tree_out, "passed", False))
        gates.append(
            PilotGateResult(
                name="tree_audit",
                passed=tree_ok,
                detail=str(tree_out),
                metrics=tree_out if isinstance(tree_out, dict) else tree_out.model_dump(mode="json"),
            )
        )

    if campaign.require_kl_gate:
        if offline_pairs is not None:
            kl_out = evaluate_offline_pairs(list(offline_pairs))
            kl_ok = bool(kl_out.get("pass", False)) if isinstance(kl_out, dict) else bool(getattr(kl_out, "passed", False))
            gates.append(
                PilotGateResult(
                    name="kl_diff_gate_offline",
                    passed=kl_ok,
                    detail=str(kl_out),
                    metrics=kl_out if isinstance(kl_out, dict) else kl_out.model_dump(mode="json"),
                )
            )
        elif stock_http_url and candidate_http_url and http_prompts is not None:
            kl_out = evaluate_http_ab(
                baseline_url=stock_http_url,
                candidate_url=candidate_http_url,
                prompts=list(http_prompts),
            )
            kl_ok = bool(kl_out.get("pass", False)) if isinstance(kl_out, dict) else bool(getattr(kl_out, "passed", False))
            gates.append(
                PilotGateResult(
                    name="kl_diff_gate_http",
                    passed=kl_ok,
                    detail=str(kl_out),
                    metrics=kl_out if isinstance(kl_out, dict) else kl_out.model_dump(mode="json"),
                )
            )

    if campaign.require_vram_gate and vram_baseline_mib is not None and vram_candidate_mib is not None:
        baseline_snap = VramSnapshot(
            peak_used_mib=vram_baseline_mib,
            post_run_used_mib=(
                vram_baseline_post_run_mib if vram_baseline_post_run_mib is not None else vram_baseline_mib
            ),
        )
        candidate_snap = VramSnapshot(
            peak_used_mib=vram_candidate_mib,
            post_run_used_mib=vram_post_run_mib if vram_post_run_mib is not None else vram_candidate_mib,
        )
        vram_out = check_vram_budget(
            baseline_snap,
            candidate_snap,
            max_peak_delta_mib=max_vram_delta_mib,
        )
        vram_ok = bool(vram_out.get("pass", False)) if isinstance(vram_out, dict) else bool(getattr(vram_out, "passed", False))
        gates.append(
            PilotGateResult(
                name="vram_gate",
                passed=vram_ok,
                detail=str(vram_out),
                metrics=vram_out if isinstance(vram_out, dict) else vram_out.model_dump(mode="json"),
            )
        )

    all_passed = bool(gates) and all(g.passed for g in gates)
    if not all_passed and rollback_fn is not None:
        rollback_fn()
        rollback_done = True

    verdict = PilotVerdict(
        passed=all_passed,
        feature_flag=feature_flag,
        patch_applied=patch_applied,
        gates=gates,
        summary=(
            f"All {len(gates)} pilot gates passed under {feature_flag}"
            if all_passed
            else f"Pilot failed: {[g.name for g in gates if not g.passed]}"
        ),
        rollback_performed=rollback_done,
    )
    _save_pilot(campaign_dir, verdict)
    return verdict


def _save_pilot(campaign_dir: Path, verdict: PilotVerdict) -> None:
    k2e_dir = campaign_dir / "k2e"
    k2e_dir.mkdir(parents=True, exist_ok=True)
    (k2e_dir / "pilot.json").write_text(verdict.model_dump_json(indent=2), encoding="utf-8")


def run_compare_and_land(
    *,
    adapter: EngineAdapterSpec,
    campaign: CampaignSpec,
    executor: BaseExecutor,
    broker: SingleGpuBroker | None,
    memory: ExperimentMemory,
    engine_repo: Path,
    campaign_dir: Path,
    task_name: str,
    candidate_sha: str,
    arch_family: str,
    feature_flag: str,
    ab_pair_fn: Callable[[], tuple[list[float], list[float]]] | None = None,
    rollback_fn: Callable[[], None] | None = None,
    min_speedup_ratio: float = 1.0,
) -> LandVerdict:
    """Run paired clock-locked A/B comparison, then land to feature branch or revert cleanly."""
    k2e_dir = campaign_dir / "k2e"
    k2e_dir.mkdir(parents=True, exist_ok=True)

    def _measure_pairs() -> tuple[list[float], list[float]]:
        if ab_pair_fn is not None:
            return ab_pair_fn()
        if not adapter.ab_bench_cmd:
            raise ValueError(f"Adapter {adapter.name!r} defines no ab_bench_cmd and no ab_pair_fn was supplied")
        stock_res = executor.run(
            adapter.ab_bench_cmd,
            cwd=adapter.repo_path,
            env={**adapter.env_defaults, feature_flag: "0"},
            timeout=900.0,
            check=True,
        )
        cand_res = executor.run(
            adapter.ab_bench_cmd,
            cwd=adapter.repo_path,
            env={**adapter.env_defaults, feature_flag: "1"},
            timeout=900.0,
            check=True,
        )
        return _parse_latency_samples(stock_res.stdout), _parse_latency_samples(cand_res.stdout)

    if broker is not None:
        with broker.lease(reason=f"ab:{adapter.name}:{task_name}", lock_clocks=True):
            stock_samples, cand_samples = _measure_pairs()
    else:
        stock_samples, cand_samples = _measure_pairs()

    n_pairs = min(len(stock_samples), len(cand_samples))
    if n_pairs == 0:
        if rollback_fn is not None:
            rollback_fn()
        verdict = LandVerdict(
            decision="inconclusive",
            landed=False,
            reverted=rollback_fn is not None,
            summary="No valid paired A/B latency samples were produced",
        )
        (k2e_dir / "land.json").write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
        return verdict

    ratios = [stock_samples[i] / cand_samples[i] for i in range(n_pairs) if cand_samples[i] > 0.0]
    median_speedup = float(np.median(ratios)) if ratios else 0.0
    ci_low, ci_high = _bootstrap_ci(ratios)
    decision_accept = bool(ratios) and median_speedup >= min_speedup_ratio and ci_low >= 1.0

    branch_name = f"{adapter.git_branch_prefix.rstrip('/')}/{campaign.name}/{task_name}"
    if decision_accept:
        landed_sha = candidate_sha
        if (engine_repo / ".git").exists():
            _git_run(engine_repo, "checkout", "-B", branch_name)
            if _git_run(engine_repo, "status", "--porcelain").stdout.strip():
                _git_run(engine_repo, "add", "-A")
                _git_run(
                    engine_repo,
                    "commit",
                    "-m",
                    f"perf({task_name}): land verified kernel behind {feature_flag} ({median_speedup:.4f}x)",
                )
            landed_sha = _git_run(engine_repo, "rev-parse", "HEAD").stdout.strip()
        verdict = LandVerdict(
            decision="accept",
            landed=True,
            branch_name=branch_name,
            landed_sha=landed_sha,
            reverted=False,
            ab_speedup=median_speedup,
            ab_ci_low=ci_low,
            ab_ci_high=ci_high,
            summary=(
                f"Accepted and landed on branch {branch_name} at {landed_sha[:12]} "
                f"(paired median speedup {median_speedup:.4f}x, 95% CI [{ci_low:.4f}, {ci_high:.4f}])"
            ),
            details={"pairs": n_pairs, "stock_median": float(np.median(stock_samples[:n_pairs])), "candidate_median": float(np.median(cand_samples[:n_pairs]))},
        )
    else:
        if rollback_fn is not None:
            rollback_fn()
        elif (engine_repo / ".git").exists():
            _git_run(engine_repo, "reset", "--hard", "HEAD", check=False)
            _git_run(engine_repo, "clean", "-fd", check=False)
        exp_id = f"k2e-rej-{task_name}-{candidate_sha[:8]}"
        decision_str = "reject" if median_speedup < 1.0 else "inconclusive"
        memory.record_rejection(
            RejectedExperiment(
                id=exp_id,
                engine=adapter.name,
                operator=task_name,
                arch=arch_family,
                hypothesis=f"Integrate {candidate_sha[:12]} behind {feature_flag}",
                failure_mode=f"ab_{decision_str}",
                evidence=(
                    f"Paired median speedup {median_speedup:.4f}x "
                    f"(95% CI [{ci_low:.4f}, {ci_high:.4f}]) over {n_pairs} pairs"
                ),
                timestamp=datetime.now(UTC).isoformat(),
                tags=["kernel_to_engine", decision_str, feature_flag],
            )
        )
        verdict = LandVerdict(
            decision=decision_str,
            landed=False,
            branch_name=branch_name,
            reverted=True,
            ab_speedup=median_speedup,
            ab_ci_low=ci_low,
            ab_ci_high=ci_high,
            memory_recorded_id=exp_id,
            summary=(
                f"Reverted {candidate_sha[:12]} ({decision_str}): paired median speedup "
                f"{median_speedup:.4f}x, 95% CI [{ci_low:.4f}, {ci_high:.4f}]"
            ),
            details={"pairs": n_pairs},
        )

    (k2e_dir / "land.json").write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
    return verdict


def run_kernel_to_engine(
    *,
    profile: MachineProfile,
    adapter: EngineAdapterSpec,
    campaign: CampaignSpec,
    executor: BaseExecutor,
    memory: ExperimentMemory,
    engine_repo: Path,
    campaign_dir: Path,
    task_name: str,
    candidate_sha: str,
    diff_text: str,
    ledger_summary: str,
    arch_family: str,
    broker: SingleGpuBroker | None = None,
    reviewer: AgentBackend | None = None,
    patch_fn: Callable[[str], bool] | None = None,
    rollback_fn: Callable[[], None] | None = None,
    ab_pair_fn: Callable[[], tuple[list[float], list[float]]] | None = None,
    tree_trace_rows: Sequence[dict[str, Any]] | None = None,
    offline_pairs: Sequence[dict[str, Any]] | None = None,
    vram_baseline_mib: float | None = None,
    vram_candidate_mib: float | None = None,
    vram_baseline_post_run_mib: float | None = None,
    vram_post_run_mib: float | None = None,
    pdl_arch_flag: str | None = None,
) -> KernelToEngineResult:
    """Execute Intake -> Pilot -> Compare -> Land end-to-end."""
    feature_flag = _format_feature_flag(adapter, task_name)
    if reviewer is None:
        role_spec = profile.agents.get("reviewer")
        if role_spec is None:
            raise ValueError(f"Profile {profile.name!r} requires a 'reviewer' role for Intake")
        reviewer = build_agent_backend(role_spec, name="reviewer")

    intake_verdict = run_intake(
        reviewer=reviewer,
        task_name=task_name,
        candidate_sha=candidate_sha,
        diff_text=diff_text,
        ledger_summary=ledger_summary,
        feature_flag=feature_flag,
        campaign_dir=campaign_dir,
    )
    if intake_verdict.verdict != "pass":
        result = KernelToEngineResult(
            task_name=task_name,
            candidate_sha=candidate_sha,
            feature_flag=intake_verdict.feature_flag or feature_flag,
            intake_verdict=intake_verdict,
            passed=False,
        )
        _save_summary(campaign_dir, result)
        return result

    active_flag = intake_verdict.feature_flag or feature_flag
    pilot_verdict = run_pilot(
        adapter=adapter,
        campaign=campaign,
        executor=executor,
        feature_flag=active_flag,
        candidate_sha=candidate_sha,
        campaign_dir=campaign_dir,
        patch_fn=patch_fn,
        rollback_fn=rollback_fn,
        tree_trace_rows=tree_trace_rows,
        offline_pairs=offline_pairs,
        vram_baseline_mib=vram_baseline_mib,
        vram_candidate_mib=vram_candidate_mib,
        vram_baseline_post_run_mib=vram_baseline_post_run_mib,
        vram_post_run_mib=vram_post_run_mib,
        pdl_arch_flag=pdl_arch_flag,
    )
    if not pilot_verdict.passed:
        exp_id = f"pilot-rej-{task_name}-{candidate_sha[:8]}"
        memory.record_rejection(
            RejectedExperiment(
                id=exp_id,
                engine=adapter.name,
                operator=task_name,
                arch=arch_family,
                hypothesis=f"Pilot {candidate_sha[:12]} behind {active_flag}",
                failure_mode="pilot_gate_failed",
                evidence=pilot_verdict.summary,
                timestamp=datetime.now(UTC).isoformat(),
                tags=["kernel_to_engine", "pilot"],
            )
        )
        result = KernelToEngineResult(
            task_name=task_name,
            candidate_sha=candidate_sha,
            feature_flag=active_flag,
            intake_verdict=intake_verdict,
            pilot_verdict=pilot_verdict,
            passed=False,
        )
        _save_summary(campaign_dir, result)
        return result

    land_verdict = run_compare_and_land(
        adapter=adapter,
        campaign=campaign,
        executor=executor,
        broker=broker,
        memory=memory,
        engine_repo=engine_repo,
        campaign_dir=campaign_dir,
        task_name=task_name,
        candidate_sha=candidate_sha,
        arch_family=arch_family,
        feature_flag=active_flag,
        ab_pair_fn=ab_pair_fn,
        rollback_fn=rollback_fn,
    )
    result = KernelToEngineResult(
        task_name=task_name,
        candidate_sha=candidate_sha,
        feature_flag=active_flag,
        intake_verdict=intake_verdict,
        pilot_verdict=pilot_verdict,
        land_verdict=land_verdict,
        passed=land_verdict.landed,
    )
    _save_summary(campaign_dir, result)
    return result


def _save_summary(campaign_dir: Path, result: KernelToEngineResult) -> None:
    k2e_dir = campaign_dir / "k2e"
    k2e_dir.mkdir(parents=True, exist_ok=True)
    (k2e_dir / "summary.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
