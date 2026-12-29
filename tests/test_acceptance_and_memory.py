# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for PDL gate, speculative tree audit, KL/full-thinking gate, VRAM gate, and ExperimentMemory."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
import pytest

from kernelforge.acceptance.kl_diff_gate import (
    PairedSample,
    compute_distribution_kl_js,
    evaluate_http_ab,
    evaluate_offline_pairs,
)
from kernelforge.acceptance.pdl_gate import arch_flag_from_compute_cap, run_pdl_gate
from kernelforge.acceptance.tree_audit import audit_tree_records, audit_tree_traces
from kernelforge.acceptance.vram_gate import (
    VramSnapshot,
    check_vram_budget,
    parse_nvidia_smi_used_mib,
)
from kernelforge.config.models import ExecutorSpec
from kernelforge.executors.base import BaseExecutor, ExecResult, OsType
from kernelforge.memory.store import ExperimentMemory, RejectedExperiment, VerifiedPattern


class FakePdlExecutor(BaseExecutor):
    """Fake executor simulating pdl_race_control.cu compile and execution."""

    def __init__(self, json_line: str, rc: int = 0) -> None:
        super().__init__(ExecutorSpec(kind="local_linux"), name="fake_pdl")
        self.json_line = json_line
        self.rc = rc

    @property
    def os_type(self) -> OsType:
        return "linux"

    def run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        del cwd, env, timeout, check
        joined = cmd if isinstance(cmd, str) else " ".join(str(x) for x in cmd)
        if "nvcc" in joined:
            return ExecResult(returncode=0, stdout="", stderr="", duration_s=0.1, command=joined)
        return ExecResult(returncode=self.rc, stdout=self.json_line + "\n", stderr="", duration_s=0.1, command=joined)

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        del local_path, remote_path

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        del remote_path, local_path

    def exists(self, path: str) -> bool:
        del path
        return True

    def read_text(self, path: str) -> str:
        del path
        return ""

    def write_text(self, path: str, content: str) -> None:
        del path, content

    def mkdir(self, path: str) -> None:
        del path


def test_pdl_gate_requires_positive_control(tmp_path: Path) -> None:
    assert arch_flag_from_compute_cap("12.0") == "sm_120a"
    src = tmp_path / "pdl_race_control.cu"
    src.write_text("// stub source\n", encoding="utf-8")

    ok_res = run_pdl_gate(FakePdlExecutor('{"good_errors":0,"broken_errors":42}'), source_path=src, arch_flag="sm_120a")
    assert ok_res.passed is True
    assert ok_res.good_errors == 0
    assert ok_res.broken_errors == 42

    untriggered = run_pdl_gate(FakePdlExecutor('{"good_errors":0,"broken_errors":0}'), source_path=src, arch_flag="sm_120a")
    assert untriggered.passed is False
    assert "race power" in untriggered.message

    racy_good = run_pdl_gate(FakePdlExecutor('{"good_errors":3,"broken_errors":42}'), source_path=src, arch_flag="sm_120a")
    assert racy_good.passed is False


def test_tree_audit_valid_and_invalid_cases(tmp_path: Path) -> None:
    valid_row = {
        "step": 1,
        "rid": "r0",
        "tok": [10, 20, 30],
        "parent": [-1, 0, 1],
        "depth": [0, 1, 2],
        "pred": [20, 30, 40],
        "anc": [1, 3, 7],
        "accepted_mask": [True, True, True],
        "commit_len": 3,
        "out": [20, 30, 40],
    }
    res_ok = audit_tree_records([valid_row])
    assert res_ok.passed is True
    assert res_ok.commit_ok == 1

    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(json.dumps(valid_row) + "\n", encoding="utf-8")
    assert audit_tree_traces(trace_file).passed is True

    assert audit_tree_records([]).passed is False

    bad_parent = dict(valid_row, parent=[-1, 2, 1])
    assert audit_tree_records([bad_parent]).passed is False

    bad_mask = dict(valid_row, accepted_mask=[True, False, True])
    assert audit_tree_records([bad_mask]).passed is False

    neg_tok = dict(valid_row, tok=[10, -5, 30])
    assert audit_tree_records([neg_tok]).passed is False


def test_kl_diff_gate_enforces_full_thinking_and_zero_truncation() -> None:
    kl, js = compute_distribution_kl_js([2.0, 1.0, 0.0], [2.0, 1.0, 0.0])
    assert kl == pytest.approx(0.0, abs=1e-12)
    assert js == pytest.approx(0.0, abs=1e-12)

    clean = PairedSample(
        id="p1",
        temperature=0.0,
        baseline_text="answer is 4",
        candidate_text="answer is 4",
        baseline_reasoning="2 + 2 = 4",
        candidate_reasoning="2 + 2 = 4",
        baseline_finish_reason="stop",
        candidate_finish_reason="stop",
        baseline_logits=[[3.0, 1.0, 0.0]],
        candidate_logits=[[3.0, 1.0, 0.0]],
        baseline_tok_per_s=100.0,
        candidate_tok_per_s=120.0,
    )
    res_ok = evaluate_offline_pairs([clean], require_exact_greedy=True, require_thinking_chain=True)
    assert res_ok.passed is True
    assert res_ok.truncated_count == 0
    assert res_ok.missing_thinking_count == 0
    assert res_ok.speed_stats is not None
    assert res_ok.speed_stats.speedup_ratio == pytest.approx(1.2)

    truncated = clean.model_copy(update={"candidate_finish_reason": "length"})
    res_trunc = evaluate_offline_pairs([truncated], require_thinking_chain=True)
    assert res_trunc.passed is False
    assert res_trunc.truncated_count == 1

    no_think = clean.model_copy(update={"candidate_reasoning": "   "})
    res_no_think = evaluate_offline_pairs([no_think], require_thinking_chain=True)
    assert res_no_think.passed is False
    assert res_no_think.missing_thinking_count == 1


def test_http_ab_sends_zero_truncation_payloads_openai_and_anthropic() -> None:
    captured: list[dict[str, object]] = []
    forbidden_keys = {
        "max_" + "tokens",
        "max_completion_" + "tokens",
        "thinking_" + "budget",
        "num_" + "predict",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if request.url.path.endswith("/v1/messages"):
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "step by step"},
                        {"type": "text", "text": "ok"},
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"output_tokens": 12},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "ok", "reasoning_content": "step by step"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 12},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res_oai = evaluate_http_ab(
        "http://base.invalid",
        "http://cand.invalid",
        ["2+2?"],
        api_format="openai",
        require_thinking_chain=True,
        client=client,
    )
    assert res_oai.passed is True

    res_anth = evaluate_http_ab(
        "http://base.invalid",
        "http://cand.invalid",
        ["2+2?"],
        api_format="anthropic",
        require_thinking_chain=True,
        client=client,
    )
    assert res_anth.passed is True
    assert len(captured) == 4
    for payload in captured:
        assert forbidden_keys.isdisjoint(payload.keys())


def test_vram_gate_and_experiment_memory(tmp_path: Path) -> None:
    assert parse_nvidia_smi_used_mib("28961\n") == pytest.approx(28961.0)
    base = VramSnapshot(peak_used_mib=10000.0, post_run_used_mib=9000.0, total_mib=32607.0)
    good = VramSnapshot(peak_used_mib=10100.0, post_run_used_mib=9020.0, total_mib=32607.0)
    leak = VramSnapshot(peak_used_mib=10100.0, post_run_used_mib=9500.0, total_mib=32607.0)
    assert check_vram_budget(base, good).passed is True
    assert check_vram_budget(base, leak).passed is False

    mem = ExperimentMemory(tmp_path / "mem")
    r1 = RejectedExperiment(
        id="rej-1",
        engine="demo",
        operator="moe_route",
        arch="sm120",
        hypothesis="Use 64-warp tile",
        failure_mode="register_spill",
        evidence="STACK=128",
        tags=["sm120"],
    )
    mem.record_rejection(r1)
    # Duplicate normalized hypothesis must deduplicate cleanly.
    mem.record_rejection(r1.model_copy(update={"id": "rej-2", "hypothesis": "use 64 warp tile!"}))
    assert len(mem.read_rejections()) == 1

    mem.record_pattern(
        VerifiedPattern(
            id="pat-1",
            arch="sm120",
            operator="moe_route",
            title="Warp redux.sync top-k",
            summary="Eliminates shared-memory reduction barrier.",
            measured_speedup=1.35,
            source_ref="campaign-a",
        )
    )
    prompt_block = mem.format_for_prompt(engine="demo", operator="moe_route", arch="sm120")
    assert "Previously Rejected Hypotheses" in prompt_block
    assert "Verified Optimization Patterns" in prompt_block
    assert "redux.sync" in prompt_block
