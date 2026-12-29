# SPDX-License-Identifier: Apache-2.0
"""Top-level end-to-end KernelForge campaign orchestrator."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kernelforge.agents import build_agent_backend
from kernelforge.agents.base import AgentBackend
from kernelforge.broker.gpu_broker import SingleGpuBroker
from kernelforge.calibration.renderer import write_measured_skill
from kernelforge.calibration.runner import (
    CalibrationReport,
    is_calibration_stale,
    load_report,
    run_calibration,
    save_report,
)
from kernelforge.config.models import CampaignSpec, EngineAdapterSpec, MachineProfile
from kernelforge.executors.base import BaseExecutor
from kernelforge.judge.contract import load_contract
from kernelforge.judge.evaluator import IsolatedJudge
from kernelforge.judge.ledger import AppendOnlyLedger
from kernelforge.memory.store import ExperimentMemory
from kernelforge.profiler.bridge import ProfilerBridge
from kernelforge.profiler.scanner import ScanHotspot
from kernelforge.workflows.engine_to_kernel import EngineToKernelResult, run_engine_to_kernel
from kernelforge.workflows.kernel_to_engine import KernelToEngineResult, run_kernel_to_engine
from kernelforge.workflows.optimize import FlameChase, OptimizeResult, RalphLoop


class CampaignResult(BaseModel):
    """Full end-to-end campaign outcome spanning calibration through landing."""

    campaign_name: str
    arch_family: str = ""
    calibration_ran: bool = False
    calibration_report_path: str = ""
    e2k_result: EngineToKernelResult | None = None
    optimize_result: OptimizeResult | None = None
    k2e_result: KernelToEngineResult | None = None
    passed: bool = False
    summary: str = ""


def _default_cpp_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "cpp"


def _default_calibration_build_dir(executor: BaseExecutor, campaign_dir: Path) -> str:
    if executor.os_type == "windows":
        return "C:\\Windows\\Temp\\kf_calibration"
    if executor.name.startswith("local"):
        return str((campaign_dir / "calibration_build").resolve())
    return "/tmp/kf_calibration"


def _probe_driver_version(executor: BaseExecutor, broker: SingleGpuBroker | None) -> str | None:
    if broker is not None:
        try:
            return broker.query_gpu_status().driver_version or None
        except Exception:
            pass
    res = executor.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
        timeout=20.0,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip().splitlines()[0].strip()
    return None


def _resolve_arch_family(report: CalibrationReport | None, fallback: str = "sm120") -> str:
    if report is not None and report.device_caps.arch_family:
        return report.device_caps.arch_family
    return fallback


def _git_diff(repo: Path, base_sha: str, head_sha: str) -> str:
    if not (repo / ".git").exists() or not head_sha:
        return ""
    proc = subprocess.run(
        ["git", "diff", f"{base_sha}..{head_sha}" if base_sha and base_sha != head_sha else f"{head_sha}~1..{head_sha}"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.stdout


def _build_optimizer(profile: MachineProfile, campaign: CampaignSpec, agents: dict[str, AgentBackend] | None):
    def _get(role: str) -> AgentBackend:
        if agents and role in agents:
            return agents[role]
        spec = profile.agents.get(role)
        if spec is None:
            raise ValueError(f"Profile {profile.name!r} missing required role {role!r}")
        return build_agent_backend(spec, name=role)

    if campaign.mode in ("flame_chase", "alternating"):
        first_name = "architect" if (agents and "architect" in agents) or "architect" in profile.agents else "first_chaser"
        second_name = "optimizer" if (agents and "optimizer" in agents) or "optimizer" in profile.agents else "second_chaser"
        return FlameChase(roles=[(first_name, _get(first_name)), (second_name, _get(second_name))])
    return RalphLoop(role_name="optimizer", backend=_get("optimizer"))


def run_campaign(
    *,
    profile: MachineProfile,
    adapter: EngineAdapterSpec,
    campaign: CampaignSpec,
    executor: BaseExecutor,
    workspace: Path,
    campaign_dir: Path,
    broker: SingleGpuBroker | None = None,
    profiler: ProfilerBridge | None = None,
    judge: IsolatedJudge | None = None,
    ledger: AppendOnlyLedger | None = None,
    memory: ExperimentMemory | None = None,
    agents: dict[str, AgentBackend] | None = None,
    calibration_report_path: Path | None = None,
    calibration_build_dir: str | None = None,
    cpp_source_dir: Path | None = None,
    skills_dir: Path | None = None,
    holdout_root: Path | None = None,
    existing_hotspots: list[ScanHotspot] | None = None,
    skip_calibration: bool = False,
    patch_fn: Callable[[str], bool] | None = None,
    rollback_fn: Callable[[], None] | None = None,
    ab_pair_fn: Callable[[], tuple[list[float], list[float]]] | None = None,
    tree_trace_rows: list[dict[str, Any]] | None = None,
    offline_pairs: list[dict[str, Any]] | None = None,
) -> CampaignResult:
    """Run calibration check -> engine_to_kernel -> optimize -> kernel_to_engine."""
    campaign_dir = campaign_dir.resolve()
    campaign_dir.mkdir(parents=True, exist_ok=True)
    eff_skills_dir = (skills_dir or Path(profile.skills_dir)).resolve()
    eff_memory = memory or ExperimentMemory(Path(profile.memory_dir))
    eff_ledger = ledger or AppendOnlyLedger(campaign_dir / "ledger.jsonl")
    eff_judge = judge or IsolatedJudge(executor=executor, broker=broker, holdout_dir=holdout_root)

    cal_path = calibration_report_path or (campaign_dir / "calibration_report.json")
    report: CalibrationReport | None = load_report(cal_path) if cal_path.exists() else None
    calibration_ran = False

    if not skip_calibration:
        driver_ver = _probe_driver_version(executor, broker)
        stale = report is None
        if report is not None:
            stale, _ = is_calibration_stale(report, current_driver_version=driver_ver)
        if stale:
            eff_build_dir = calibration_build_dir or _default_calibration_build_dir(executor, campaign_dir)
            eff_cpp_dir = cpp_source_dir or _default_cpp_dir()
            if broker is not None:
                with broker.lease(reason=f"calibrate:{campaign.name}", lock_clocks=True):
                    report = run_calibration(
                        executor,
                        build_dir=eff_build_dir,
                        cpp_source_dir=eff_cpp_dir,
                    )
            else:
                report = run_calibration(
                    executor,
                    build_dir=eff_build_dir,
                    cpp_source_dir=eff_cpp_dir,
                )
            save_report(report, cal_path)
            write_measured_skill(report, eff_skills_dir)
            calibration_ran = True

    arch_family = _resolve_arch_family(report)
    architect_agent = agents.get("architect") if agents else None
    reviewer_agent = agents.get("reviewer") if agents else None

    e2k_result = run_engine_to_kernel(
        profile=profile,
        adapter=adapter,
        executor=executor,
        campaign_dir=campaign_dir,
        campaign=campaign,
        broker=broker,
        profiler=profiler,
        architect=architect_agent,
        reviewer=reviewer_agent,
        holdout_root=holdout_root,
        skills_dir=eff_skills_dir,
        existing_hotspots=existing_hotspots,
    )
    if not e2k_result.passed or not e2k_result.contract_path:
        result = CampaignResult(
            campaign_name=campaign.name,
            arch_family=arch_family,
            calibration_ran=calibration_ran,
            calibration_report_path=str(cal_path) if report else "",
            e2k_result=e2k_result,
            passed=False,
            summary="Campaign halted: engine_to_kernel review did not pass",
        )
        _save_campaign(campaign_dir, result)
        return result

    contract = load_contract(Path(e2k_result.contract_path))
    initial_sha = ""
    if (workspace / ".git").exists():
        initial_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

    optimizer = _build_optimizer(profile, campaign, agents)
    opt_result = optimizer.run(
        contract=contract,
        workspace=workspace,
        campaign_dir=campaign_dir,
        judge=eff_judge,
        ledger=eff_ledger,
        memory=eff_memory,
        max_rounds=campaign.max_rounds,
        stall_rounds=campaign.stall_rounds,
        arch_family=arch_family,
        engine_name=adapter.name,
        skills_dir=eff_skills_dir,
        ncu_report_path=Path(e2k_result.scan_md_path),
        holdout_dir=Path(e2k_result.holdout_dir) if e2k_result.holdout_dir else None,
    )

    if opt_result.best_speedup <= 1.0 or not opt_result.best_sha or opt_result.best_sha == initial_sha:
        result = CampaignResult(
            campaign_name=campaign.name,
            arch_family=arch_family,
            calibration_ran=calibration_ran,
            calibration_report_path=str(cal_path) if report else "",
            e2k_result=e2k_result,
            optimize_result=opt_result,
            passed=False,
            summary=f"Campaign completed optimization without beating baseline (best={opt_result.best_speedup:.4f}x)",
        )
        _save_campaign(campaign_dir, result)
        return result

    diff_text = _git_diff(workspace, initial_sha, opt_result.best_sha)
    ledger_summary = (
        f"Best commit: {opt_result.best_sha}\n"
        f"Geomean speedup: {opt_result.best_speedup:.4f}x\n"
        f"Rounds run: {opt_result.rounds_run} (stop_reason={opt_result.stop_reason})"
    )
    k2e_result = run_kernel_to_engine(
        profile=profile,
        adapter=adapter,
        campaign=campaign,
        executor=executor,
        memory=eff_memory,
        engine_repo=workspace,
        campaign_dir=campaign_dir,
        task_name=contract.name,
        candidate_sha=opt_result.best_sha,
        diff_text=diff_text,
        ledger_summary=ledger_summary,
        arch_family=arch_family,
        broker=broker,
        reviewer=reviewer_agent,
        patch_fn=patch_fn,
        rollback_fn=rollback_fn,
        ab_pair_fn=ab_pair_fn,
        tree_trace_rows=tree_trace_rows,
        offline_pairs=offline_pairs,
    )

    result = CampaignResult(
        campaign_name=campaign.name,
        arch_family=arch_family,
        calibration_ran=calibration_ran,
        calibration_report_path=str(cal_path) if report else "",
        e2k_result=e2k_result,
        optimize_result=opt_result,
        k2e_result=k2e_result,
        passed=k2e_result.passed,
        summary=(
            f"Campaign {campaign.name!r} landed {opt_result.best_sha[:12]} "
            f"({opt_result.best_speedup:.4f}x kernel, k2e passed={k2e_result.passed})"
        ),
    )
    _save_campaign(campaign_dir, result)
    return result


def _save_campaign(campaign_dir: Path, result: CampaignResult) -> None:
    (campaign_dir / "campaign_result.json").write_text(
        json.dumps(result.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
