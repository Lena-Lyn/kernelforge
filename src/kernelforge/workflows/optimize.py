# SPDX-License-Identifier: Apache-2.0
"""Stage 2 optimization loops: fresh-session RalphLoop and alternating FlameChase."""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from kernelforge.agents.base import AgentBackend
from kernelforge.judge.contract import TaskContract
from kernelforge.judge.evaluator import IsolatedJudge, JudgeVerdict
from kernelforge.judge.ledger import AppendOnlyLedger
from kernelforge.memory.store import ExperimentMemory, RejectedExperiment
from kernelforge.workflows.schemas import OptimizationStepSummary


class OptimizeResult(BaseModel):
    """Summary of a completed RalphLoop or FlameChase optimization run."""

    mode: str
    task_name: str
    best_sha: str
    best_speedup: float
    rounds_run: int
    stall_count: int
    stop_reason: str
    steps: list[OptimizationStepSummary] = Field(default_factory=list)
    memory_ids_recorded: list[str] = Field(default_factory=list)


def _git(workspace: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _git_head(workspace: Path) -> str:
    return _git(workspace, "rev-parse", "HEAD").stdout.strip()


def _git_is_dirty(workspace: Path) -> bool:
    return bool(_git(workspace, "status", "--porcelain").stdout.strip())


def _git_commit_all(workspace: Path, message: str) -> str:
    if _git_is_dirty(workspace):
        _git(workspace, "add", "-A")
        _git(workspace, "commit", "-m", message)
    return _git_head(workspace)


def _git_reset_hard(workspace: Path, sha: str) -> None:
    _git(workspace, "reset", "--hard", sha)
    _git(workspace, "clean", "-fd")


def _read_optional_text(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").strip()


def _read_recent_ledger_rows(ledger: AppendOnlyLedger, max_rows: int = 10) -> str:
    csv_path = ledger.csv_path if hasattr(ledger, "csv_path") else ledger.path.with_suffix(".csv")
    if csv_path.exists():
        lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if lines:
            header, body = lines[0], lines[1:]
            tail = body[-max_rows:]
            return "\n".join([header, *tail])
    entries = ledger.read_all()
    if not entries:
        return "(no prior ledger entries)"
    tail_entries = entries[-max_rows:]
    return "\n".join(entry.model_dump_json() for entry in tail_entries)


def _classify_failure_mode(verdict: JudgeVerdict) -> str:
    for stage in verdict.stages:
        if stage.status in ("fail", "error"):
            return f"{stage.stage}:{stage.status}"
    if not verdict.cupti_verified:
        return "cupti_unverified"
    if not verdict.rebind_verified:
        return "rebind_failed"
    return "regression"


def _ensure_baseline_snapshot(workspace: Path, campaign_dir: Path, base_sha: str, explicit: Path | None) -> Path:
    """Create or reuse a pristine baseline snapshot outside the mutable candidate tree."""
    if explicit is not None:
        return explicit.resolve()
    snap_dir = (campaign_dir / "baseline_snapshot").resolve()
    marker = snap_dir / ".kf_baseline_sha"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == base_sha:
        return snap_dir
    if snap_dir.exists():
        import shutil

        shutil.rmtree(snap_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "archive", "--format=tar", base_sha],
        cwd=str(workspace),
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["tar", "-xf", "-", "-C", str(snap_dir)],
        input=archive.stdout,
        check=True,
    )
    marker.write_text(base_sha, encoding="utf-8")
    return snap_dir


def _build_round_prompt(
    *,
    contract: TaskContract,
    round_index: int,
    role_name: str,
    mode: str,
    best_sha: str,
    best_speedup: float,
    measured_md: str,
    profiling_skill_md: str,
    ncu_stall_report: str,
    recent_ledger: str,
    memory_text: str,
    last_feedback: str,
    precheck_cmd: str | None = None,
) -> str:
    sections = [
        f"You are running fresh {mode} round {round_index} as role '{role_name}'.",
        "Every round starts with a clean context; trust only verified files on disk and the measurements below.",
        "",
        "## Task Contract",
        f"- Name: {contract.name}",
        f"- Operator: {contract.operator}",
        f"- Runner: {contract.runner} | Timing mode: {contract.timing_mode}",
        f"- Allowed source paths: {contract.allowed_source_paths}",
        f"- Forbidden flags: {contract.forbidden_flags} | allow_fast_math: {contract.allow_fast_math}",
        f"- Max baseline drift: {contract.max_baseline_drift_pct:.2f}%",
        f"- Output tolerances: {list(contract.outputs.keys())}",
        "",
        "## Current Best Verified State",
        f"- Best git commit: {best_sha}",
        f"- Best geomean speedup: {best_speedup:.4f}x",
    ]
    if last_feedback:
        sections.extend(["", "## Previous Round Judge Feedback", last_feedback])
    if measured_md:
        sections.extend(["", "## Hardware Measured Facts", measured_md])
    if profiling_skill_md:
        sections.extend(["", "## Kernel Profiling Skill", profiling_skill_md])
    if ncu_stall_report:
        sections.extend(["", "## Latest NCU Stall Report", ncu_stall_report])
    sections.extend(["", "## Recent Verified Ledger Rows", recent_ledger])
    if memory_text:
        sections.extend(["", "## Rejected Experiments & Verified Patterns (Do Not Repeat)", memory_text])
    if precheck_cmd:
        sections.extend(
            [
                "",
                "## Fast Compile-Only Precheck",
                f"Run `{precheck_cmd}` after editing to verify syntax, template instantiation, "
                "and compiler register/spill diagnostics before finishing. "
                "This precheck compiles only and never runs holdouts or judge timings.",
            ]
        )
    sections.extend(
        [
            "",
            "## Instructions",
            "- Form one crisp hypothesis aimed at the dominant stall or memory/compute bottleneck.",
            "- Edit ONLY files inside allowed_source_paths.",
            "- Never add hardcoded lookup tables, cached outputs, fast-math shortcuts, or judge/holdout accesses.",
            "- Never add output truncation or reasoning-disable configs.",
            "- Summarize your hypothesis clearly in your final response.",
        ]
    )
    return "\n".join(sections)


def _run_alternating_loop(
    *,
    mode: str,
    roles: Sequence[tuple[str, AgentBackend]],
    contract: TaskContract,
    workspace: Path,
    campaign_dir: Path,
    judge: IsolatedJudge,
    ledger: AppendOnlyLedger,
    memory: ExperimentMemory,
    max_rounds: int,
    stall_rounds: int,
    arch_family: str,
    engine_name: str,
    skills_dir: Path | None = None,
    ncu_report_path: Path | None = None,
    holdout_dir: Path | None = None,
    baseline_workspace: Path | None = None,
    repeat_failure_threshold: int = 2,
    precheck_cmd: str | None = None,
) -> OptimizeResult:
    if not roles:
        raise ValueError("At least one configured agent role is required for optimization")
    workspace = workspace.resolve()
    campaign_dir = campaign_dir.resolve()
    rounds_dir = campaign_dir / "rounds"
    rounds_dir.mkdir(parents=True, exist_ok=True)

    initial_sha = _git_head(workspace)
    base_snapshot = _ensure_baseline_snapshot(workspace, campaign_dir, initial_sha, baseline_workspace)
    if holdout_dir is not None and hasattr(judge, "holdout_dir") and judge.holdout_dir is None:
        judge.holdout_dir = holdout_dir.resolve()

    best_entry = ledger.best_for_task(contract.name)
    best_sha = initial_sha
    best_speedup = 1.0
    if best_entry is not None and best_entry.geomean_speedup is not None and best_entry.geomean_speedup > best_speedup:
        best_speedup = best_entry.geomean_speedup
        if best_entry.candidate_git_sha:
            best_sha = best_entry.candidate_git_sha

    measured_path = skills_dir / f"{arch_family}-hardware" / "reference" / "measured.md" if skills_dir else None
    profiling_path = skills_dir / "kernel-profiling" / "SKILL.md" if skills_dir else None
    measured_md = _read_optional_text(measured_path)
    profiling_skill_md = _read_optional_text(profiling_path)
    add_dirs = [skills_dir] if skills_dir is not None and skills_dir.exists() else []

    steps: list[OptimizationStepSummary] = []
    failure_counts: Counter[str] = Counter()
    memory_ids: list[str] = []
    stall_count = 0
    last_feedback = ""
    stop_reason = "max_rounds"

    for round_idx in range(max_rounds):
        role_name, backend = roles[round_idx % len(roles)]
        ncu_text = _read_optional_text(ncu_report_path)
        ledger_text = _read_recent_ledger_rows(ledger)
        memory_text = memory.format_for_prompt(
            engine=engine_name,
            operator=contract.operator,
            arch=arch_family,
        )
        prompt = _build_round_prompt(
            contract=contract,
            round_index=round_idx,
            role_name=role_name,
            mode=mode,
            best_sha=best_sha,
            best_speedup=best_speedup,
            measured_md=measured_md,
            profiling_skill_md=profiling_skill_md,
            ncu_stall_report=ncu_text,
            recent_ledger=ledger_text,
            memory_text=memory_text,
            last_feedback=last_feedback,
            precheck_cmd=precheck_cmd,
        )

        # Fresh session every round; holdout_dir is strictly never shared with optimizer.
        turn = backend.run_turn(
            prompt=prompt,
            cwd=workspace,
            add_dirs=add_dirs,
            mode="auto",
            allow_writes=True,
        )
        hypothesis = turn.text.strip().splitlines()[0][:240] if turn.text.strip() else f"{role_name} round {round_idx}"

        if not turn.ok:
            _git_reset_hard(workspace, best_sha)
            stall_count += 1
            failure_mode = f"agent:{turn.status.lower()}"
            failure_counts[failure_mode] += 1
            step = OptimizationStepSummary(
                round_index=round_idx,
                role_name=role_name,
                backend=backend.name,
                git_sha=best_sha,
                accepted=False,
                improved=False,
                best_speedup=best_speedup,
                best_sha=best_sha,
                reverted=True,
                hypothesis=hypothesis,
                failure_mode=failure_mode,
                agent_status=turn.status,
                judge_feedback=turn.raw_stderr,
                duration_s=turn.duration_s,
                usage=turn.usage,
            )
            steps.append(step)
            (rounds_dir / f"round-{round_idx:03d}.json").write_text(step.model_dump_json(indent=2), encoding="utf-8")
            last_feedback = f"Agent turn failed ({turn.status}): {turn.raw_stderr}"
            if stall_count >= stall_rounds:
                stop_reason = "stall_rounds"
                break
            continue

        candidate_sha = _git_commit_all(workspace, f"kf({contract.name}): {mode} round {round_idx} [{role_name}]")
        diff_text = _git(workspace, "diff", f"{initial_sha}..{candidate_sha}", check=False).stdout
        verdict = judge.evaluate(
            contract=contract,
            candidate_workspace=workspace,
            baseline_workspace=base_snapshot,
            candidate_git_sha=candidate_sha,
            diff_text=diff_text,
        )
        ledger.append(verdict=verdict, task_name=contract.name, candidate_git_sha=candidate_sha)

        speedup = verdict.geomean_speedup
        improved = bool(
            candidate_sha != best_sha
            and verdict.accepted
            and verdict.cupti_verified
            and verdict.rebind_verified
            and speedup is not None
            and speedup > best_speedup
        )

        failure_mode = ""
        reverted = False
        if improved and speedup is not None:
            best_sha = candidate_sha
            best_speedup = speedup
            stall_count = 0
            last_feedback = (
                f"ACCEPTED & IMPROVED to {best_speedup:.4f}x at commit {best_sha[:12]}. "
                f"Judge: {verdict.feedback}"
            )
        else:
            _git_reset_hard(workspace, best_sha)
            reverted = True
            stall_count += 1
            failure_mode = _classify_failure_mode(verdict)
            failure_counts[failure_mode] += 1
            last_feedback = (
                f"REVERTED to {best_sha[:12]} ({best_speedup:.4f}x). "
                f"Failure mode: {failure_mode}. Judge: {verdict.feedback}"
            )
            if failure_counts[failure_mode] >= repeat_failure_threshold or failure_mode.startswith("static"):
                exp_id = f"rej-{contract.name}-r{round_idx}-{candidate_sha[:8]}"
                record = RejectedExperiment(
                    id=exp_id,
                    engine=engine_name,
                    operator=contract.operator,
                    arch=arch_family,
                    hypothesis=hypothesis,
                    failure_mode=failure_mode,
                    evidence=(verdict.feedback or failure_mode),
                    timestamp=datetime.now(UTC).isoformat(),
                    tags=[mode, role_name, failure_mode],
                )
                memory.record_rejection(record)
                memory_ids.append(exp_id)

        step = OptimizationStepSummary(
            round_index=round_idx,
            role_name=role_name,
            backend=backend.name,
            git_sha=candidate_sha,
            accepted=verdict.accepted,
            improved=improved,
            geomean_speedup=speedup,
            best_speedup=best_speedup,
            best_sha=best_sha,
            reverted=reverted,
            hypothesis=hypothesis,
            failure_mode=failure_mode,
            agent_status=turn.status,
            judge_feedback=verdict.feedback,
            duration_s=turn.duration_s,
            usage=turn.usage,
        )
        steps.append(step)
        (rounds_dir / f"round-{round_idx:03d}.json").write_text(step.model_dump_json(indent=2), encoding="utf-8")

        if stall_count >= stall_rounds:
            stop_reason = "stall_rounds"
            break

    result = OptimizeResult(
        mode=mode,
        task_name=contract.name,
        best_sha=best_sha,
        best_speedup=best_speedup,
        rounds_run=len(steps),
        stall_count=stall_count,
        stop_reason=stop_reason,
        steps=steps,
        memory_ids_recorded=memory_ids,
    )
    (campaign_dir / "optimize_result.json").write_text(
        json.dumps(result.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    return result


class RalphLoop:
    """Single-role fresh-session optimization loop with automatic rollback on failure."""

    def __init__(self, role_name: str, backend: AgentBackend) -> None:
        self.role_name = role_name
        self.backend = backend

    def run(
        self,
        *,
        contract: TaskContract,
        workspace: Path,
        campaign_dir: Path,
        judge: IsolatedJudge,
        ledger: AppendOnlyLedger,
        memory: ExperimentMemory,
        max_rounds: int,
        stall_rounds: int,
        arch_family: str,
        engine_name: str,
        skills_dir: Path | None = None,
        ncu_report_path: Path | None = None,
        holdout_dir: Path | None = None,
        baseline_workspace: Path | None = None,
        repeat_failure_threshold: int = 2,
        precheck_cmd: str | None = None,
    ) -> OptimizeResult:
        return _run_alternating_loop(
            mode="ralph_loop",
            roles=[(self.role_name, self.backend)],
            contract=contract,
            workspace=workspace,
            campaign_dir=campaign_dir,
            judge=judge,
            ledger=ledger,
            memory=memory,
            max_rounds=max_rounds,
            stall_rounds=stall_rounds,
            arch_family=arch_family,
            engine_name=engine_name,
            skills_dir=skills_dir,
            ncu_report_path=ncu_report_path,
            holdout_dir=holdout_dir,
            baseline_workspace=baseline_workspace,
            repeat_failure_threshold=repeat_failure_threshold,
            precheck_cmd=precheck_cmd,
        )


class FlameChase:
    """Alternating multi-role fresh-session optimization loop on a shared git cell."""

    def __init__(self, roles: Sequence[tuple[str, AgentBackend]]) -> None:
        if len(roles) < 2:
            raise ValueError("FlameChase requires at least two configured (role_name, backend) entries")
        self.roles = list(roles)

    def run(
        self,
        *,
        contract: TaskContract,
        workspace: Path,
        campaign_dir: Path,
        judge: IsolatedJudge,
        ledger: AppendOnlyLedger,
        memory: ExperimentMemory,
        max_rounds: int,
        stall_rounds: int,
        arch_family: str,
        engine_name: str,
        skills_dir: Path | None = None,
        ncu_report_path: Path | None = None,
        holdout_dir: Path | None = None,
        baseline_workspace: Path | None = None,
        repeat_failure_threshold: int = 2,
        precheck_cmd: str | None = None,
    ) -> OptimizeResult:
        return _run_alternating_loop(
            mode="flame_chase",
            roles=self.roles,
            contract=contract,
            workspace=workspace,
            campaign_dir=campaign_dir,
            judge=judge,
            ledger=ledger,
            memory=memory,
            max_rounds=max_rounds,
            stall_rounds=stall_rounds,
            arch_family=arch_family,
            engine_name=engine_name,
            skills_dir=skills_dir,
            ncu_report_path=ncu_report_path,
            holdout_dir=holdout_dir,
            baseline_workspace=baseline_workspace,
            repeat_failure_threshold=repeat_failure_threshold,
            precheck_cmd=precheck_cmd,
        )
