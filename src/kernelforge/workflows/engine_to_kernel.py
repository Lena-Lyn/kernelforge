# SPDX-License-Identifier: Apache-2.0
"""Stage 1 workflow: engine_to_kernel (profile -> rank -> synthesize -> review)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from kernelforge.agents import build_agent_backend
from kernelforge.agents.base import AgentBackend
from kernelforge.broker.gpu_broker import SingleGpuBroker
from kernelforge.config.models import (
    CampaignSpec,
    EngineAdapterSpec,
    MachineProfile,
    MicrobenchEntry,
)
from kernelforge.executors.base import BaseExecutor
from kernelforge.judge.contract import TaskContract, load_contract
from kernelforge.profiler.bridge import ProfilerBridge
from kernelforge.profiler.scanner import ScanHotspot, rank_hotspots, render_scan_markdown
from kernelforge.workflows.schemas import (
    ContractReviewVerdict,
    ContractSynthesisOutput,
    HotspotSelection,
)


class EngineToKernelResult(BaseModel):
    """Artifacts and review outcome produced by `run_engine_to_kernel`."""

    campaign_dir: str
    scan_md_path: str
    hotspots_json_path: str
    hotspots: list[dict[str, Any]] = Field(default_factory=list)
    selection: HotspotSelection | None = None
    contract_path: str = ""
    holdout_dir: str = ""
    contract: dict[str, Any] | None = None
    synthesis: ContractSynthesisOutput | None = None
    review_verdict: ContractReviewVerdict | None = None
    review_rounds: int = 0
    used_fallback_profiler: bool = False
    fallback_reason: str | None = None
    passed: bool = False


def _select_microbench(
    adapter: EngineAdapterSpec,
    microbench_name: str | None = None,
) -> MicrobenchEntry:
    if not adapter.microbenches:
        raise ValueError(f"Engine adapter {adapter.name!r} defines no microbenches to scan")
    if microbench_name is None:
        return adapter.microbenches[0]
    for entry in adapter.microbenches:
        if entry.name == microbench_name:
            return entry
    available = ", ".join(entry.name for entry in adapter.microbenches)
    raise ValueError(
        f"Microbench {microbench_name!r} not found in adapter {adapter.name!r} (available: {available})"
    )


def _resolve_role_backend(
    profile: MachineProfile,
    role_name: str,
    explicit: AgentBackend | None,
) -> AgentBackend:
    if explicit is not None:
        return explicit
    spec = profile.agents.get(role_name)
    if spec is None:
        raise ValueError(
            f"Agent role {role_name!r} is missing from profile {profile.name!r} "
            f"(configured roles: {sorted(profile.agents)})"
        )
    return build_agent_backend(spec, name=role_name)


def _resolve_holdout_dir(campaign_dir: Path, holdout_root: Path | None) -> Path:
    workspace_dir = (campaign_dir / "workspace").resolve()
    if holdout_root is not None:
        resolved = holdout_root.resolve()
        if resolved == workspace_dir or resolved.is_relative_to(workspace_dir):
            raise ValueError(
                f"holdout_root ({resolved}) must live strictly outside agent workspace ({workspace_dir})"
            )
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved
    return Path(tempfile.mkdtemp(prefix="kf_holdout_")).resolve()


def _select_hotspot(
    hotspots: list[ScanHotspot],
    target_operator: str | None,
) -> HotspotSelection:
    if not hotspots:
        raise RuntimeError("Profiler scan produced zero qualifying hotspots")
    chosen = hotspots[0]
    if target_operator:
        target_lower = target_operator.lower()
        for spot in hotspots:
            if target_lower in spot.kernel_name.lower():
                chosen = spot
                break
    return HotspotSelection(
        kernel_name=chosen.kernel_name,
        operator=target_operator or chosen.kernel_name,
        time_share_pct=chosen.time_share_pct,
        headroom_pct=chosen.headroom_pct,
        priority_score=chosen.priority_score,
        dominant_stall=chosen.dominant_stall,
        rationale=(
            f"Selected highest-priority hotspot ({chosen.time_share_pct:.1f}% share, "
            f"{chosen.headroom_pct:.1f}% headroom, dominant stall: {chosen.dominant_stall or 'unknown'})."
        ),
    )


def _build_synthesis_prompt(
    *,
    adapter: EngineAdapterSpec,
    selection: HotspotSelection,
    scan_md_path: Path,
    task_dir: Path,
    holdout_dir: Path,
    prior_review: ContractReviewVerdict | None,
    round_idx: int,
) -> str:
    lines = [
        f"You are the KernelForge architect synthesizing an executable TaskContract (round {round_idx}).",
        "",
        f"Engine adapter: {adapter.name} (os={adapter.os_type}, repo={adapter.repo_path})",
        f"Selected hotspot: {selection.kernel_name}",
        f"Operator: {selection.operator}",
        f"Time share: {selection.time_share_pct:.2f}% | Headroom: {selection.headroom_pct:.2f}% | "
        f"Priority score: {selection.priority_score:.2f} | Dominant stall: {selection.dominant_stall}",
        f"Scan report: {scan_md_path}",
        f"Allowed engine source globs: {adapter.allowed_source_globs}",
        "",
        "Deliverables required on disk:",
        f"1. Task contract TOML/JSON at: {task_dir / 'task.toml'}",
        f"2. Isolated CUPTI timing & verification harness under: {task_dir / 'harness'}",
        f"3. Opaque private holdout manifest strictly outside the agent workspace at: {holdout_dir / 'holdout.json'}",
        "",
        "Hard requirements:",
        "- Keep timing_mode='cuda_graph' with graph_rebind perturbation checks when applicable.",
        "- Never expose holdout shapes, seeds, inputs, or paths inside the optimizer workspace.",
        "- Calibrate tolerances against an independent reference; forbid unsafe math shortcuts unless explicitly justified.",
        "- Never add output truncation or reasoning-disable settings anywhere.",
        "- Return structured ContractSynthesisOutput matching the provided JSON schema.",
    ]
    if prior_review is not None:
        lines.extend(
            [
                "",
                "PREVIOUS REVIEW REQUESTED FIXES — address every item below:",
                f"Reviewer summary: {prior_review.summary}",
                f"Issues: {prior_review.issues}",
                f"Anti-cheat gaps: {prior_review.anti_cheat_gaps}",
                f"Leak risk: {prior_review.leak_risk}",
            ]
        )
    return "\n".join(lines)


def _build_review_prompt(
    *,
    selection: HotspotSelection,
    synthesis: ContractSynthesisOutput,
    contract_text: str,
    scan_md_path: Path,
) -> str:
    return "\n".join(
        [
            "You are a fresh, strictly READ-ONLY reviewer auditing a synthesized KernelForge TaskContract.",
            "Do NOT modify files or run jobs. Return verdict 'pass', 'fix', or 'blocked'.",
            "",
            f"Target hotspot: {selection.kernel_name} (operator={selection.operator})",
            f"Scan report: {scan_md_path}",
            f"Contract path: {synthesis.contract_path}",
            f"Harness path: {synthesis.harness_path}",
            f"Architect summary: {synthesis.summary}",
            f"Architect risks: {synthesis.risks}",
            "",
            "Audit checklist:",
            "1. Can a hardcoded answer table or cached CUDA-graph output cheat the judge?",
            "2. Are public workloads, stress probes, and opaque private holdout properly separated?",
            "3. Are output tolerances grounded without allowing precision regressions?",
            "4. Are allowed_source_paths scoped tightly without traversal escapes?",
            "5. Is baseline drift bound (max_baseline_drift_pct) enforced with CUPTI verification?",
            "",
            "Contract contents:",
            "```",
            contract_text,
            "```",
        ]
    )


def _run_profiler_scan(
    *,
    adapter: EngineAdapterSpec,
    broker: SingleGpuBroker | None,
    profiler: ProfilerBridge,
    microbench: MicrobenchEntry,
    campaign_dir: Path,
    top_n: int,
    min_headroom_pct: float,
) -> tuple[list[ScanHotspot], bool, str | None, dict[str, Any]]:
    binary_path = f"{adapter.repo_path.rstrip('/')}/{microbench.binary_rel.lstrip('/')}"
    target_cmd = [binary_path, *microbench.args]
    report_path = str(campaign_dir / "profiles" / f"{microbench.name}.ncu-rep")

    def _exec_scan() -> tuple[Any, bool, str | None]:
        profile_out = profiler.profile_ncu(
            target_cmd,
            cwd=adapter.repo_path,
            env=adapter.env_defaults or None,
            report_path=report_path,
            host_clocks_locked=broker is not None,
        )
        return (
            profile_out.records,
            bool(profile_out.used_fallback),
            profile_out.fallback_reason,
        )

    if broker is not None:
        with broker.lease(reason=f"scan:{adapter.name}:{microbench.name}", lock_clocks=True):
            records, used_fb, fb_reason = _exec_scan()
    else:
        records, used_fb, fb_reason = _exec_scan()

    hotspots = rank_hotspots(records, top_n=top_n, min_headroom_pct=min_headroom_pct)
    meta: dict[str, Any] = {
        "adapter": adapter.name,
        "microbench": microbench.name,
        "operator": microbench.operator,
        "command": " ".join(target_cmd),
        "used_fallback_profiler": used_fb,
        "fallback_reason": fb_reason,
    }
    return hotspots, used_fb, fb_reason, meta


def run_engine_to_kernel(
    *,
    profile: MachineProfile,
    adapter: EngineAdapterSpec,
    executor: BaseExecutor,
    campaign_dir: Path,
    campaign: CampaignSpec | None = None,
    broker: SingleGpuBroker | None = None,
    profiler: ProfilerBridge | None = None,
    architect: AgentBackend | None = None,
    reviewer: AgentBackend | None = None,
    microbench_name: str | None = None,
    target_operator: str | None = None,
    top_n: int | None = None,
    min_headroom_pct: float | None = None,
    max_review_rounds: int = 2,
    holdout_root: Path | None = None,
    skills_dir: Path | None = None,
    existing_hotspots: list[ScanHotspot] | None = None,
) -> EngineToKernelResult:
    """Profile an engine microbench, synthesize a TaskContract, and pass read-only review."""
    campaign_dir = campaign_dir.resolve()
    tasks_dir = campaign_dir / "tasks"
    review_dir = campaign_dir / "review"
    profiles_dir = campaign_dir / "profiles"
    for folder in (campaign_dir, tasks_dir, review_dir, profiles_dir):
        folder.mkdir(parents=True, exist_ok=True)

    holdout_dir = _resolve_holdout_dir(campaign_dir, holdout_root)
    eff_top_n = top_n if top_n is not None else (campaign.top_n_hotspots if campaign else 8)
    eff_min_headroom = (
        min_headroom_pct
        if min_headroom_pct is not None
        else (campaign.min_headroom_pct if campaign else 5.0)
    )

    used_fallback = False
    fallback_reason: str | None = None
    scan_meta: dict[str, Any] = {"adapter": adapter.name, "operator": target_operator or ""}

    if existing_hotspots is not None:
        hotspots = list(existing_hotspots)
    else:
        if profiler is None:
            raise ValueError("profiler is required when existing_hotspots is not provided")
        microbench = _select_microbench(adapter, microbench_name)
        hotspots, used_fallback, fallback_reason, scan_meta = _run_profiler_scan(
            adapter=adapter,
            broker=broker,
            profiler=profiler,
            microbench=microbench,
            campaign_dir=campaign_dir,
            top_n=eff_top_n,
            min_headroom_pct=eff_min_headroom,
        )

    scan_md_path = campaign_dir / "SCAN.md"
    hotspots_json_path = campaign_dir / "hotspots.json"
    scan_md_path.write_text(render_scan_markdown(hotspots, scan_meta), encoding="utf-8")
    hotspots_payload = [spot.model_dump(mode="json") for spot in hotspots]
    hotspots_json_path.write_text(json.dumps(hotspots_payload, indent=2), encoding="utf-8")

    selection = _select_hotspot(hotspots, target_operator)
    task_slug = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in selection.operator).strip("_") or "kernel_task"
    task_dir = tasks_dir / task_slug
    task_dir.mkdir(parents=True, exist_ok=True)

    architect_backend = _resolve_role_backend(profile, "architect", architect)
    reviewer_backend = _resolve_role_backend(profile, "reviewer", reviewer)
    add_dirs = [skills_dir] if skills_dir is not None and skills_dir.exists() else []

    prior_review: ContractReviewVerdict | None = None
    last_synthesis: ContractSynthesisOutput | None = None
    last_contract: TaskContract | None = None
    contract_path_str = ""
    rounds_executed = 0

    for round_idx in range(max_review_rounds + 1):
        rounds_executed = round_idx + 1
        synth_prompt = _build_synthesis_prompt(
            adapter=adapter,
            selection=selection,
            scan_md_path=scan_md_path,
            task_dir=task_dir,
            holdout_dir=holdout_dir,
            prior_review=prior_review,
            round_idx=round_idx,
        )
        synth_turn = architect_backend.run_turn(
            prompt=synth_prompt,
            cwd=campaign_dir,
            add_dirs=[*add_dirs, holdout_dir],
            mode="auto",
            json_schema=ContractSynthesisOutput,
            allow_writes=True,
        )
        if not synth_turn.ok or synth_turn.structured_output is None:
            prior_review = ContractReviewVerdict(
                verdict="blocked",
                summary=f"Architect turn failed (status={synth_turn.status}): {synth_turn.raw_stderr}",
                issues=[synth_turn.raw_stderr or synth_turn.status],
            )
            (review_dir / f"contract-{round_idx}.json").write_text(
                prior_review.model_dump_json(indent=2), encoding="utf-8"
            )
            break

        last_synthesis = ContractSynthesisOutput.model_validate(synth_turn.structured_output)
        contract_path = Path(last_synthesis.contract_path)
        if not contract_path.is_absolute():
            contract_path = (campaign_dir / contract_path).resolve()
        contract_path_str = str(contract_path)

        if not contract_path.exists():
            prior_review = ContractReviewVerdict(
                verdict="fix",
                summary=f"Synthesized contract file does not exist at {contract_path}",
                issues=[f"Missing contract file: {contract_path}"],
            )
            (review_dir / f"contract-{round_idx}.json").write_text(
                prior_review.model_dump_json(indent=2), encoding="utf-8"
            )
            continue

        try:
            last_contract = load_contract(contract_path)
        except Exception as exc:
            prior_review = ContractReviewVerdict(
                verdict="fix",
                summary=f"Contract failed schema parsing: {exc}",
                issues=[str(exc)],
            )
            (review_dir / f"contract-{round_idx}.json").write_text(
                prior_review.model_dump_json(indent=2), encoding="utf-8"
            )
            continue

        contract_text = contract_path.read_text(encoding="utf-8")
        review_prompt = _build_review_prompt(
            selection=selection,
            synthesis=last_synthesis,
            contract_text=contract_text,
            scan_md_path=scan_md_path,
        )
        # Strictly fresh read-only review; holdout_dir is never mounted for reviewer.
        review_turn = reviewer_backend.run_turn(
            prompt=review_prompt,
            cwd=campaign_dir,
            add_dirs=add_dirs,
            mode="plan",
            json_schema=ContractReviewVerdict,
            allow_writes=False,
        )
        if not review_turn.ok or review_turn.structured_output is None:
            prior_review = ContractReviewVerdict(
                verdict="blocked",
                summary=f"Reviewer turn failed (status={review_turn.status}): {review_turn.raw_stderr}",
                issues=[review_turn.raw_stderr or review_turn.status],
            )
            (review_dir / f"contract-{round_idx}.json").write_text(
                prior_review.model_dump_json(indent=2), encoding="utf-8"
            )
            break

        prior_review = ContractReviewVerdict.model_validate(review_turn.structured_output)
        (review_dir / f"contract-{round_idx}.json").write_text(
            prior_review.model_dump_json(indent=2), encoding="utf-8"
        )
        if prior_review.verdict in ("pass", "blocked"):
            break

    passed = prior_review is not None and prior_review.verdict == "pass" and last_contract is not None
    result = EngineToKernelResult(
        campaign_dir=str(campaign_dir),
        scan_md_path=str(scan_md_path),
        hotspots_json_path=str(hotspots_json_path),
        hotspots=hotspots_payload,
        selection=selection,
        contract_path=contract_path_str,
        holdout_dir=str(holdout_dir),
        contract=last_contract.model_dump(mode="json") if last_contract is not None else None,
        synthesis=last_synthesis,
        review_verdict=prior_review,
        review_rounds=rounds_executed,
        used_fallback_profiler=used_fallback,
        fallback_reason=fallback_reason,
        passed=passed,
    )
    (campaign_dir / "engine_to_kernel.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
