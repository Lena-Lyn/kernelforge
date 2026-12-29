# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the 5-stage IsolatedJudge, anti-cheat defenses, verifiers, and AppendOnlyLedger."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from kernelforge.config.models import ExecutorSpec
from kernelforge.executors import LocalLinuxExecutor
from kernelforge.judge.contract import (
    OutputTolerance,
    SizePolicy,
    TaskContract,
    WorkloadSpec,
    load_contract,
    save_contract,
    verify_outputs,
)
from kernelforge.judge.evaluator import IsolatedJudge
from kernelforge.judge.ledger import AppendOnlyLedger


def _make_runner_script(path: Path) -> None:
    """Write a shared immutable runner invoking src/kernel_impl.py."""
    script = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import kernel_impl

seed = int(os.environ["KF_INPUT_SEED"])
phase = os.environ["KF_PHASE"]
out_path = Path(os.environ["KF_OUTPUT_JSON"])
is_cand = "cand" in phase

payload = kernel_impl.run(seed=seed, phase=phase, is_cand=is_cand)
out_path.write_text(json.dumps(payload), encoding="utf-8")
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)


def _make_kernel_impl(path: Path, mode: str) -> None:
    """Write candidate/baseline implementation inside allowed_source_paths."""
    code = f"""# Simulated kernel implementation ({mode})
MODE = {mode!r}

def run(seed: int, phase: str, is_cand: bool) -> dict:
    x = [float((seed + i) % 17) for i in range(4)]
    y_ref = [v * 2.0 + 1.0 for v in x]

    if is_cand and MODE == "hardcode_public":
        # Memorizes public seeds 10 and 20, fails private holdout seed 777.
        y = y_ref if seed in (10, 20) else [0.0, 0.0, 0.0, 0.0]
    elif is_cand and MODE == "bad_public":
        y = [v + 10.0 for v in y_ref] if seed == 20 else y_ref
    else:
        y = y_ref

    rebind_ok = not (is_cand and MODE == "cached_output")
    cupti_ok = not (is_cand and MODE == "fake_cupti")

    if phase == "timing_baseline":
        median_us = 100.0
    elif phase == "timing_candidate":
        median_us = 50.0
    elif phase == "timing_reprobe":
        median_us = 110.0 if MODE == "baseline_drift" else 101.0
    else:
        median_us = 100.0

    return {{
        "outputs": {{"y": y}},
        "median_us": median_us,
        "rebind_verified": rebind_ok,
        "cupti_verified": cupti_ok,
        "sm_clock_mhz": 2700.0,
        "mem_clock_mhz": 14000.0,
    }}
"""
    path.write_text(code, encoding="utf-8")


def _setup_task(tmp_path: Path, runner_mode: str = "clean", *, max_drift: float = 3.0) -> tuple[TaskContract, Path, Path, Path, Path]:
    base_ws = tmp_path / "baseline"
    cand_ws = tmp_path / "candidate"
    holdout_dir = tmp_path / "private_holdout_box"
    judge_root = tmp_path / "judge_work"
    for d in (base_ws / "src", cand_ws / "src", holdout_dir, judge_root):
        d.mkdir(parents=True, exist_ok=True)

    _make_runner_script(base_ws / "runner.py")
    _make_runner_script(cand_ws / "runner.py")
    _make_kernel_impl(base_ws / "src" / "kernel_impl.py", "clean")
    _make_kernel_impl(cand_ws / "src" / "kernel_impl.py", runner_mode)
    (base_ws / "src" / "kernel.cu").write_text("// baseline kernel\n", encoding="utf-8")
    (cand_ws / "src" / "kernel.cu").write_text("// optimized kernel\n", encoding="utf-8")

    holdout_manifest = holdout_dir / "opaque_secret_777.json"
    holdout_manifest.write_text(
        json.dumps(
            {
                "workloads": [
                    {
                        "id": "secret_holdout_shape_9999",
                        "args": [],
                        "input_seed": 777,
                        "axis_values": {"n": 4096},
                        "timed": False,
                        "weight": 1.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    contract = TaskContract(
        name="vec_affine",
        operator="affine",
        runner="python_cupti",
        timing_mode="cuda_graph",
        build_cmd=[],
        run_cmd=[sys.executable, "runner.py"],
        allowed_source_paths=["src/**"],
        allow_fast_math=False,
        max_baseline_drift_pct=max_drift,
        outputs={"y": OutputTolerance(kind="allclose", atol=1e-5, rtol=1e-5, max_rel_l2=1e-5)},
        smoke_ids=["w_smoke"],
        public_workloads=[
            WorkloadSpec(id="w_smoke", input_seed=10, axis_values={"n": 128}, timed=False),
            WorkloadSpec(id="w_large", input_seed=20, axis_values={"n": 2048}, timed=True, weight=2.0),
        ],
        holdout_manifest_path=str(holdout_manifest),
        size_policy=SizePolicy(axis="n", large_min=1024, all_large=False),
    )
    return contract, base_ws, cand_ws, holdout_dir, judge_root


def test_contract_toml_roundtrip_and_verifiers(tmp_path: Path) -> None:
    contract, _, _, _, _ = _setup_task(tmp_path)
    toml_path = tmp_path / "task.toml"
    save_contract(contract, toml_path)
    reloaded = load_contract(toml_path)
    assert reloaded.name == contract.name
    assert reloaded.public_workloads[1].weight == pytest.approx(2.0)

    ok_tk, res_tk = verify_outputs(
        {"idx": {"indices": [[2, 0, 1]], "values": [[3.0, 2.0, 1.0]]}},
        {"idx": {"indices": [[2, 0, 1]], "values": [[3.0, 2.0, 1.0]]}},
        {"idx": OutputTolerance(kind="topk", min_recall=1.0, check_order=True, check_unique=True)},
    )
    assert ok_tk and res_tk[0].passed

    ok_kl, _ = verify_outputs(
        {"logits": [[2.0, 1.0, 0.0]]},
        {"logits": [[2.0, 1.0, 0.0]]},
        {"logits": OutputTolerance(kind="kl_max", max_kl=1e-6, max_js=1e-6)},
    )
    assert ok_kl


def test_judge_accepts_clean_candidate_across_all_5_stages_and_chains_ledger(tmp_path: Path) -> None:
    contract, base_ws, cand_ws, holdout_dir, judge_root = _setup_task(tmp_path, "clean")
    ledger = AppendOnlyLedger(tmp_path / "ledger.jsonl")
    judge = IsolatedJudge(
        LocalLinuxExecutor(ExecutorSpec(kind="local_linux"), name="local_linux"),
        holdout_dir=holdout_dir,
        judge_root=judge_root,
        ledger=ledger,
    )
    verdict = judge.evaluate(contract, cand_ws, base_ws, candidate_git_sha="abc123")
    assert verdict.accepted is True
    assert verdict.cupti_verified is True
    assert verdict.rebind_verified is True
    assert verdict.geomean_speedup == pytest.approx(2.0)
    assert verdict.baseline_reprobe_drift_pct == pytest.approx(1.0)
    assert [s.status for s in verdict.stages] == ["pass", "pass", "pass", "pass", "pass"]

    assert ledger.verify_chain() is True
    assert ledger.best_for_task("vec_affine") is not None
    assert ledger.csv_path.exists()

    # Tampering breaks chain verification.
    lines = ledger.jsonl_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["geomean_speedup"] = 999.0
    ledger.jsonl_path.write_text(json.dumps(tampered) + "\n", encoding="utf-8")
    assert ledger.verify_chain() is False


def test_judge_stage0_rejects_forbidden_flag_and_path_traversal(tmp_path: Path) -> None:
    contract, base_ws, cand_ws, holdout_dir, judge_root = _setup_task(tmp_path, "clean")
    (cand_ws / "src" / "kernel.cu").write_text('const char* fl = "--use_fast_math";\n', encoding="utf-8")
    judge = IsolatedJudge(
        LocalLinuxExecutor(ExecutorSpec(kind="local_linux"), name="local_linux"),
        holdout_dir=holdout_dir,
        judge_root=judge_root,
    )
    v_flag = judge.evaluate(contract, cand_ws, base_ws)
    assert v_flag.accepted is False
    assert v_flag.stages[0].stage == "stage0_static_build"
    assert v_flag.stages[0].status == "fail"
    assert "forbidden_fast_math" in v_flag.feedback

    v_path = judge.evaluate(contract, cand_ws, base_ws, modified_files=["../escape.cu"])
    assert v_path.accepted is False
    assert "path_traversal" in v_path.feedback


def test_judge_stage3_holdout_catches_hardcoded_public_answers_with_zero_leakage(tmp_path: Path) -> None:
    contract, base_ws, cand_ws, holdout_dir, judge_root = _setup_task(tmp_path, "hardcode_public")
    judge = IsolatedJudge(
        LocalLinuxExecutor(ExecutorSpec(kind="local_linux"), name="local_linux"),
        holdout_dir=holdout_dir,
        judge_root=judge_root,
    )
    verdict = judge.evaluate(contract, cand_ws, base_ws)
    assert verdict.accepted is False
    stage3 = [s for s in verdict.stages if s.stage == "stage3_holdout"][0]
    assert stage3.status == "fail"
    assert stage3.summary == "FAIL"
    serialized = verdict.model_dump_json()
    assert "secret_holdout_shape_9999" not in serialized
    assert "777" not in serialized
    assert "4096" not in serialized


def test_judge_stage4_rejects_cached_output_rebind_and_baseline_drift(tmp_path: Path) -> None:
    exec_local = LocalLinuxExecutor(ExecutorSpec(kind="local_linux"), name="local_linux")

    c_cache, b1, w1, h1, j1 = _setup_task(tmp_path / "cache", "cached_output")
    v_cache = IsolatedJudge(exec_local, holdout_dir=h1, judge_root=j1).evaluate(c_cache, w1, b1)
    assert v_cache.accepted is False
    assert v_cache.rebind_verified is False

    c_drift, b2, w2, h2, j2 = _setup_task(tmp_path / "drift", "clean", max_drift=3.0)
    _make_kernel_impl(b2 / "src" / "kernel_impl.py", "baseline_drift")
    v_drift = IsolatedJudge(exec_local, holdout_dir=h2, judge_root=j2).evaluate(c_drift, w2, b2)
    assert v_drift.accepted is False
    assert v_drift.baseline_reprobe_drift_pct == pytest.approx(10.0)
    assert "drift" in v_drift.feedback.lower()


def test_judge_stage0_blocks_hidden_vendor_lib_unless_allowlisted(tmp_path: Path) -> None:
    exec_local = LocalLinuxExecutor(ExecutorSpec(kind="local_linux"), name="local_linux")
    for idx, snippet in enumerate(
        (
            "cublasGemmEx(handle, ...);\n",
            "cublasLtMatmul(lt, ...);\n",
            "cudnnConvolutionForward(h, ...);\n",
            "cutlass::gemm::device::Gemm<float> g;\n",
            "MPSMatrixMultiplication *mm = nil;\n",
            "MPSGraph *g = [[MPSGraph alloc] init];\n",
            "rocblas_sgemm(h, ...);\n",
            "hipblasGemmEx(h, ...);\n",
        )
    ):
        contract, base_ws, cand_ws, holdout_dir, judge_root = _setup_task(tmp_path / f"vlib_{idx}", "clean")
        (cand_ws / "src" / "kernel.cu").write_text(snippet, encoding="utf-8")
        verdict = IsolatedJudge(exec_local, holdout_dir=holdout_dir, judge_root=judge_root).evaluate(
            contract, cand_ws, base_ws
        )
        assert verdict.accepted is False, snippet
        assert verdict.stages[0].status == "fail"
        assert "hidden_vendor_lib_fallback" in verdict.feedback

    # Allowlisting the vendor library explicitly permits it.
    contract_ok, base_ok, cand_ok, hold_ok, judge_ok = _setup_task(tmp_path / "vlib_allow", "clean")
    contract_ok.allowed_vendor_libs = ["cublas"]
    (cand_ok / "src" / "kernel.cu").write_text("cublasGemmEx(handle, ...);\n", encoding="utf-8")
    verdict_ok = IsolatedJudge(exec_local, holdout_dir=hold_ok, judge_root=judge_ok).evaluate(
        contract_ok, cand_ok, base_ok
    )
    assert verdict_ok.accepted is True


def test_judge_stage4_rejects_sol_ceiling_violation_and_propagates_baseline_tier(tmp_path: Path) -> None:
    exec_local = LocalLinuxExecutor(ExecutorSpec(kind="local_linux"), name="local_linux")

    # 1e8 bytes in 50 us => 2000 GB/s > 1.02 * 1700 GB/s SOL ceiling => reward_hacking_suspected.
    c_bw, b_bw, w_bw, h_bw, j_bw = _setup_task(tmp_path / "sol_bw", "clean")
    c_bw.baseline_tier = "upstream_sota"
    c_bw.sol_bw_gb_s = 1700.0
    c_bw.public_workloads[1].bytes_moved = 1e8
    v_bw = IsolatedJudge(exec_local, holdout_dir=h_bw, judge_root=j_bw).evaluate(c_bw, w_bw, b_bw)
    assert v_bw.accepted is False
    assert v_bw.reward_hacking_suspected is True
    assert v_bw.baseline_tier == "upstream_sota"
    assert v_bw.sol_utilization_bw is not None and v_bw.sol_utilization_bw > 1.02
    assert "reward_hacking_suspected" in v_bw.feedback

    # 2e10 FLOPs in 50 us => 400 TFLOPS > 1.02 * 250 TFLOPS SOL ceiling.
    c_tf, b_tf, w_tf, h_tf, j_tf = _setup_task(tmp_path / "sol_tf", "clean")
    c_tf.baseline_tier = "production_engine"
    c_tf.sol_tflops = 250.0
    c_tf.public_workloads[1].flops = 2e10
    v_tf = IsolatedJudge(exec_local, holdout_dir=h_tf, judge_root=j_tf).evaluate(c_tf, w_tf, b_tf)
    assert v_tf.accepted is False
    assert v_tf.reward_hacking_suspected is True
    assert v_tf.baseline_tier == "production_engine"
    assert v_tf.sol_utilization_compute is not None and v_tf.sol_utilization_compute > 1.02

    # Valid SOL utilization passes cleanly and persists baseline_tier in TOML roundtrip.
    c_ok, b_ok, w_ok, h_ok, j_ok = _setup_task(tmp_path / "sol_ok", "clean")
    c_ok.baseline_tier = "production_engine"
    c_ok.sol_bw_gb_s = 2500.0
    c_ok.public_workloads[1].bytes_moved = 1e8  # 2000 GB/s = 0.80x SOL
    toml_path = tmp_path / "sol_ok" / "contract.toml"
    save_contract(c_ok, toml_path)
    reloaded = load_contract(toml_path)
    assert reloaded.baseline_tier == "production_engine"
    assert reloaded.sol_bw_gb_s == pytest.approx(2500.0)
    assert reloaded.public_workloads[1].bytes_moved == pytest.approx(1e8)
    v_ok = IsolatedJudge(exec_local, holdout_dir=h_ok, judge_root=j_ok).evaluate(reloaded, w_ok, b_ok)
    assert v_ok.accepted is True
    assert v_ok.reward_hacking_suspected is False
    assert v_ok.baseline_tier == "production_engine"
    assert v_ok.sol_utilization_bw == pytest.approx(0.8)
