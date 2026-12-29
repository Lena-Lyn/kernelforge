# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for AgyBackend CLI contract and end-to-end mocked workflow orchestration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from tests.helpers.scripted_agent import MockBackend

from kernelforge.agents.agy import AgyBackend
from kernelforge.config.models import (
    AgentRoleSpec,
    CampaignSpec,
    EngineAdapterSpec,
    ExecutorSpec,
    MachineProfile,
)
from kernelforge.executors import LocalLinuxExecutor
from kernelforge.judge.contract import (
    OutputTolerance,
    SizePolicy,
    TaskContract,
    WorkloadSpec,
    save_contract,
)
from kernelforge.judge.evaluator import JudgeVerdict, StageResult
from kernelforge.judge.ledger import AppendOnlyLedger
from kernelforge.memory.store import ExperimentMemory
from kernelforge.profiler.scanner import ScanHotspot
from kernelforge.workflows.campaign import run_campaign
from kernelforge.workflows.engine_to_kernel import run_engine_to_kernel
from kernelforge.workflows.kernel_to_engine import run_intake
from kernelforge.workflows.optimize import FlameChase, RalphLoop
from kernelforge.workflows.schemas import (
    ContractReviewVerdict,
    ContractSynthesisOutput,
    IntakeVerdict,
)


def test_agy_backend_cli_contract_and_no_truncation_flags(tmp_path: Path) -> None:
    spec = AgentRoleSpec(
        backend="agy",
        model="configured-model-id",
        effort="xhigh",
        binary_path="agy",
        timeout_s=120.0,
    )
    backend = AgyBackend(spec, name="optimizer")

    schema = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
    argv = backend.build_command(
        prompt="optimize kernel",
        add_dirs=[tmp_path],
        mode="auto",
        json_schema_str=json.dumps(schema),
        timeout_s=90.0,
        allow_writes=True,
    )
    assert "--server" not in argv
    assert argv[-2:] == ["-p", "optimize kernel"]
    assert "--json-schema" in argv
    assert "--dangerously-skip-permissions" in argv
    assert "--effort" in argv and "xhigh" in argv
    for forbidden in ("--max-tokens", "--max-completion-tokens", "--thinking-budget", "--num-predict"):
        assert forbidden not in argv

    # Read-only review maps to --mode plan and omits write permission bypass.
    ro_argv = backend.build_command(
        prompt="audit only",
        mode="auto",
        allow_writes=False,
    )
    assert ro_argv[ro_argv.index("--mode") + 1] == "plan"
    assert "--dangerously-skip-permissions" not in ro_argv
    assert ro_argv[-2:] == ["-p", "audit only"]

    # Rejects --server inside extra_args.
    bad = AgyBackend(AgentRoleSpec(backend="agy", model="m", extra_args=["--server"]), name="bad")
    with pytest.raises(ValueError, match="--server"):
        bad.build_command(prompt="x")

    # Parses verified agy JSON stdout payload cleanly.
    fake_stdout = json.dumps(
        {
            "conversation_id": "conv-1",
            "status": "SUCCESS",
            "response": '{"ok": true}',
            "duration_seconds": 1.5,
            "num_turns": 1,
            "structured_output": {"ok": True},
            "json_schema": schema,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "thinking_tokens": 80,
                "cache_read_tokens": 0,
                "total_tokens": 200,
            },
        }
    )
    fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout=fake_stdout, stderr="")
    with patch("subprocess.run", return_value=fake_proc):
        turn = backend.run_turn("ping", cwd=tmp_path, json_schema=schema, allow_writes=True)
    assert turn.ok is True
    assert turn.structured_output == {"ok": True}
    assert turn.usage["thinking_tokens"] == 80


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "KF Test"], cwd=str(repo), check=True)
    src = repo / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / "k.cu").write_text("// v0\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()


def _make_profile_and_adapter(tmp_path: Path) -> tuple[MachineProfile, EngineAdapterSpec, CampaignSpec]:
    profile = MachineProfile(
        name="mock-profile",
        executors={"local": ExecutorSpec(kind="local_linux")},
        primary_executor="local",
        skills_dir=str(tmp_path / "skills"),
        memory_dir=str(tmp_path / "memory"),
        campaigns_dir=str(tmp_path / "campaigns"),
        agents={
            "architect": AgentRoleSpec(backend="openai_compat", model="test-arch", base_url="http://127.0.0.1:1/v1"),
            "optimizer": AgentRoleSpec(backend="openai_compat", model="test-opt", base_url="http://127.0.0.1:1/v1"),
            "reviewer": AgentRoleSpec(backend="openai_compat", model="test-rev", base_url="http://127.0.0.1:1/v1"),
        },
    )
    adapter = EngineAdapterSpec(
        name="demo-engine",
        executor="local",
        os_type="linux",
        repo_path=str(tmp_path / "engine"),
        build_cmd="true",
        allowed_source_globs=["src/**"],
        feature_flag_template="DEMO_KF_{TASK}",
    )
    campaign = CampaignSpec(name="camp1", max_rounds=3, stall_rounds=2, mode="flame_chase")
    return profile, adapter, campaign


def test_e2e_engine_to_kernel_with_mock_repair_and_review(tmp_path: Path) -> None:
    profile, adapter, campaign = _make_profile_and_adapter(tmp_path)
    campaign_dir = tmp_path / "campaign"
    holdout_root = tmp_path / "holdout_private"
    task_contract_path = campaign_dir / "tasks" / "vec_op" / "task.toml"

    def arch_handler(call):
        contract = TaskContract(
            name="vec_op",
            operator="vec_op",
            runner="python_cupti",
            timing_mode="cuda_graph",
            allowed_source_paths=["src/**"],
            outputs={"y": OutputTolerance(kind="allclose")},
            smoke_ids=["s1"],
            public_workloads=[WorkloadSpec(id="s1", input_seed=1, axis_values={"n": 1024})],
            size_policy=SizePolicy(axis="n", large_min=512, all_large=False),
        )
        save_contract(contract, task_contract_path)
        return ContractSynthesisOutput(
            task_name="vec_op",
            operator="vec_op",
            contract_path=str(task_contract_path),
            harness_path=str(campaign_dir / "tasks" / "vec_op" / "harness"),
            holdout_manifest_path=str(holdout_root / "holdout.json"),
            summary="synthesized contract",
        ).model_dump()

    # First review requests fix, second passes.
    reviewer = MockBackend(
        replies=[
            ContractReviewVerdict(verdict="fix", summary="tighten tolerance", issues=["add stress shape"]).model_dump(),
            ContractReviewVerdict(verdict="pass", summary="approved").model_dump(),
        ],
        name="reviewer",
    )
    architect = MockBackend(handler=arch_handler, name="architect")

    hotspots = [
        ScanHotspot(
            kernel_name="vec_op_kernel",
            total_time_us=120.0,
            time_share_pct=65.0,
            dram_pct=30.0,
            sm_pct=25.0,
            headroom_pct=70.0,
            priority_score=45.5,
            dominant_stall="long_scoreboard",
        )
    ]
    res = run_engine_to_kernel(
        profile=profile,
        adapter=adapter,
        executor=LocalLinuxExecutor(ExecutorSpec(kind="local_linux"), name="local"),
        campaign_dir=campaign_dir,
        campaign=campaign,
        architect=architect,
        reviewer=reviewer,
        target_operator="vec_op",
        holdout_root=holdout_root,
        existing_hotspots=hotspots,
    )
    assert res.passed is True
    assert res.review_rounds == 2
    assert all(not call.allow_writes for call in reviewer.calls)
    assert all(holdout_root not in call.add_dirs for call in reviewer.calls)


def test_flame_chase_and_ralph_loop_with_mock_judge(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    init_sha = _init_git_repo(workspace)
    campaign_dir = tmp_path / "opt_campaign"
    ledger = AppendOnlyLedger(campaign_dir / "ledger.jsonl")
    memory = ExperimentMemory(tmp_path / "mem")
    contract = TaskContract(
        name="vec_op",
        operator="vec_op",
        runner="python_cupti",
        timing_mode="cuda_graph",
        allowed_source_paths=["src/**"],
        outputs={"y": OutputTolerance(kind="allclose")},
    )

    class ScriptedJudge:
        def __init__(self) -> None:
            self.calls = 0

        def evaluate(
            self,
            contract,
            candidate_workspace=None,
            baseline_workspace=None,
            *,
            candidate_dir=None,
            candidate_git_sha="",
            diff_text=None,
            holdout_dir=None,
        ):
            del candidate_workspace, baseline_workspace, candidate_dir, diff_text, holdout_dir
            self.calls += 1
            speedups = [1.25, 0.90, 1.50]
            spd = speedups[min(self.calls - 1, len(speedups) - 1)]
            accepted = spd >= 1.0
            return JudgeVerdict(
                accepted=accepted,
                task_name=contract.name,
                candidate_git_sha=candidate_git_sha,
                env_fingerprint="mock-fp",
                stages=[StageResult(stage="stage4_timing", status="pass" if accepted else "fail")],
                geomean_speedup=spd if accepted else None,
                rebind_verified=True,
                cupti_verified=True,
                feedback="ok" if accepted else "regressed",
            )

    def edit_handler(call):
        (call.cwd / "src" / "k.cu").write_text(f"// opt round {call.index}\n", encoding="utf-8")
        return f"hypothesis round {call.index}"

    role_a = MockBackend(handler=edit_handler, name="architect")
    role_b = MockBackend(handler=edit_handler, name="optimizer")
    fc = FlameChase(roles=[("architect", role_a), ("optimizer", role_b)])
    out = fc.run(
        contract=contract,
        workspace=workspace,
        campaign_dir=campaign_dir,
        judge=ScriptedJudge(),
        ledger=ledger,
        memory=memory,
        max_rounds=3,
        stall_rounds=2,
        arch_family="sm120",
        engine_name="demo",
    )
    assert out.best_speedup == pytest.approx(1.50)
    assert out.best_sha != init_sha
    assert out.rounds_run == 3
    assert [s.role_name for s in out.steps] == ["architect", "optimizer", "architect"]
    assert ledger.verify_chain() is True

    # Verify RalphLoop also runs cleanly on single role.
    rl_out = RalphLoop(role_name="optimizer", backend=MockBackend(handler=edit_handler, name="optimizer")).run(
        contract=contract,
        workspace=workspace,
        campaign_dir=tmp_path / "rl_campaign",
        judge=ScriptedJudge(),
        ledger=AppendOnlyLedger(tmp_path / "rl_campaign" / "ledger.jsonl"),
        memory=memory,
        max_rounds=1,
        stall_rounds=1,
        arch_family="sm120",
        engine_name="demo",
    )
    assert rl_out.rounds_run == 1


def test_intake_runs_strictly_read_only(tmp_path: Path) -> None:
    reviewer = MockBackend(
        replies=[
            IntakeVerdict(
                verdict="pass",
                summary="safe diff",
                approved_files=["src/k.cu"],
                excluded_reasons=[],
                safety_issues=[],
                precision_risks=[],
                feature_flag="DEMO_KF_VEC_OP",
            ).model_dump()
        ],
        name="reviewer",
    )
    verdict = run_intake(
        reviewer=reviewer,
        task_name="vec_op",
        candidate_sha="deadbeef",
        diff_text="+ // safe optimization\n",
        ledger_summary="1.5x verified",
        feature_flag="DEMO_KF_VEC_OP",
        campaign_dir=tmp_path,
    )
    assert verdict.verdict == "pass"
    assert reviewer.calls[0].allow_writes is False
    assert reviewer.calls[0].mode == "plan"


def test_full_campaign_end_to_end_flame_chase_to_land(tmp_path: Path) -> None:
    profile, adapter, _ = _make_profile_and_adapter(tmp_path)
    campaign = CampaignSpec(
        name="e2e-camp",
        max_rounds=2,
        stall_rounds=2,
        mode="flame_chase",
        require_pdl_gate=False,
        require_kl_gate=True,
        require_vram_gate=False,
    )
    workspace = tmp_path / "engine"
    _init_git_repo(workspace)
    campaign_dir = tmp_path / "campaign_e2e"
    holdout_root = tmp_path / "holdout_e2e"
    task_contract_path = campaign_dir / "tasks" / "vec_op" / "task.toml"

    def arch_handler(call):
        if call.json_schema is not None and "contract_path" in call.json_schema.get("properties", {}):
            contract = TaskContract(
                name="vec_op",
                operator="vec_op",
                runner="python_cupti",
                timing_mode="cuda_graph",
                allowed_source_paths=["src/**"],
                outputs={"y": OutputTolerance(kind="allclose")},
                smoke_ids=["s1"],
                public_workloads=[WorkloadSpec(id="s1", input_seed=1, axis_values={"n": 1024})],
                size_policy=SizePolicy(axis="n", large_min=512, all_large=False),
            )
            save_contract(contract, task_contract_path)
            return ContractSynthesisOutput(
                task_name="vec_op",
                operator="vec_op",
                contract_path=str(task_contract_path),
                harness_path=str(campaign_dir / "tasks" / "vec_op" / "harness"),
                holdout_manifest_path=str(holdout_root / "holdout.json"),
                summary="e2e contract",
            ).model_dump()
        (call.cwd / "src" / "k.cu").write_text(f"// arch opt {call.index}\n", encoding="utf-8")
        return f"arch hypothesis {call.index}"

    def opt_handler(call):
        (call.cwd / "src" / "k.cu").write_text(f"// opt {call.index}\n", encoding="utf-8")
        return f"opt hypothesis {call.index}"

    reviewer = MockBackend(
        replies=[
            ContractReviewVerdict(verdict="pass", summary="contract ok").model_dump(),
            IntakeVerdict(
                verdict="pass",
                summary="intake ok",
                approved_files=["src/k.cu"],
                feature_flag="DEMO_KF_VEC_OP",
            ).model_dump(),
        ],
        name="reviewer",
    )

    class WinningJudge:
        def evaluate(
            self,
            contract,
            candidate_workspace=None,
            baseline_workspace=None,
            *,
            candidate_git_sha="",
            diff_text=None,
            holdout_dir=None,
        ):
            del candidate_workspace, baseline_workspace, diff_text, holdout_dir
            return JudgeVerdict(
                accepted=True,
                task_name=contract.name,
                candidate_git_sha=candidate_git_sha,
                env_fingerprint="e2e-fp",
                stages=[StageResult(stage="stage4_timing", status="pass")],
                geomean_speedup=1.40,
                rebind_verified=True,
                cupti_verified=True,
                feedback="accepted 1.40x",
            )

    hotspots = [
        ScanHotspot(
            kernel_name="vec_op_kernel",
            total_time_us=100.0,
            time_share_pct=60.0,
            dram_pct=25.0,
            sm_pct=20.0,
            headroom_pct=75.0,
            priority_score=45.0,
            dominant_stall="long_scoreboard",
        )
    ]

    result = run_campaign(
        profile=profile,
        adapter=adapter,
        campaign=campaign,
        executor=LocalLinuxExecutor(ExecutorSpec(kind="local_linux"), name="local"),
        workspace=workspace,
        campaign_dir=campaign_dir,
        judge=WinningJudge(),
        ledger=AppendOnlyLedger(campaign_dir / "ledger.jsonl"),
        memory=ExperimentMemory(tmp_path / "mem_e2e"),
        agents={
            "architect": MockBackend(handler=arch_handler, name="architect"),
            "optimizer": MockBackend(handler=opt_handler, name="optimizer"),
            "reviewer": reviewer,
        },
        holdout_root=holdout_root,
        existing_hotspots=hotspots,
        skip_calibration=True,
        patch_fn=lambda flag: bool(flag),
        ab_pair_fn=lambda: ([100.0, 102.0, 101.0], [72.0, 73.0, 72.5]),
        offline_pairs=[
            {
                "id": "p1",
                "temperature": 0.0,
                "baseline_text": "exact match",
                "candidate_text": "exact match",
                "baseline_reasoning": "full chain",
                "candidate_reasoning": "full chain",
                "baseline_finish_reason": "stop",
                "candidate_finish_reason": "stop",
                "baseline_logits": [[3.0, 1.0, 0.0]],
                "candidate_logits": [[3.0, 1.0, 0.0]],
            }
        ],
    )
    assert result.passed is True
    assert result.e2k_result is not None and result.e2k_result.passed is True
    assert result.optimize_result is not None and result.optimize_result.best_speedup == pytest.approx(1.40)
    assert result.k2e_result is not None and result.k2e_result.passed is True
    assert result.k2e_result.land_verdict is not None and result.k2e_result.land_verdict.landed is True
    assert all(not call.allow_writes for call in reviewer.calls)
