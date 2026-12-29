# SPDX-License-Identifier: Apache-2.0
"""Tests for KernelForge standalone mechanical audit verifier (`kf verify`)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from kernelforge.cli import app
from kernelforge.judge.ledger import AppendOnlyLedger
from kernelforge.judge.verify import verify_campaign

_MEASURED_MD = """<!-- BEGIN:KF_MEASURED -->
# Measured Hardware Reference: Apple Metal (`Test Metal GPU`)
| Regime | Peak Read (GB/s) | Peak Copy (GB/s) | Peak Triad (GB/s) |
| --- | ---: | ---: | ---: |
| Main DRAM (>= 256 MiB buffer) | 686.00 | 665.00 | 671.00 |
<!-- END:KF_MEASURED -->
"""


def _init_repo(repo: Path) -> tuple[str, str]:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "KF Verify Test"], cwd=str(repo), check=True)
    (repo / "src").mkdir()
    (repo / "src" / "kernel.cu").write_text("// baseline\n__global__ void k() {}\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo), check=True, capture_output=True)
    base_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
    (repo / "src" / "kernel.cu").write_text("// optimized\n__global__ void k() { __syncthreads(); }\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "cand"], cwd=str(repo), check=True, capture_output=True)
    cand_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
    return base_sha, cand_sha


def test_verify_clean_pass_and_require_e2e(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha, cand_sha = _init_repo(repo)
    measured = tmp_path / "measured.md"
    measured.write_text(_MEASURED_MD, encoding="utf-8")
    ledger = AppendOnlyLedger(tmp_path / "ledger.jsonl")
    ledger.append(
        task_name="k",
        candidate_git_sha=cand_sha,
        accepted=True,
        geomean_speedup=1.25,
        rebind_verified=True,
        cupti_verified=True,
    )
    ok = verify_campaign(
        repo=repo,
        base_sha=base_sha,
        cand_sha=cand_sha,
        allowed_paths=["src/**"],
        ledger_path=ledger.jsonl_path,
        measured_path=measured,
        baseline_tier="production_engine",
    )
    assert ok.passed is True
    assert ok.e2e_status == "UNVERIFIED_PENDING"
    assert ok.reward_hacking_suspected is False

    strict = verify_campaign(
        repo=repo,
        base_sha=base_sha,
        cand_sha=cand_sha,
        allowed_paths=["src/**"],
        ledger_path=ledger.jsonl_path,
        measured_path=measured,
        require_e2e=True,
    )
    assert strict.passed is False
    assert any(c.name == "e2e_serving_parity" and not c.passed for c in strict.checks)


def test_verify_rejects_empty_diff_and_hidden_vendor_lib(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha, _ = _init_repo(repo)
    empty = verify_campaign(repo=repo, base_sha=base_sha, cand_sha=base_sha)
    assert empty.passed is False
    assert any(c.name == "git_diff_nonempty" and not c.passed for c in empty.checks)

    (repo / "src" / "kernel.cu").write_text("cublasGemmEx(h);\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "cheat"], cwd=str(repo), check=True, capture_output=True)
    cheat_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
    bad_lib = verify_campaign(repo=repo, base_sha=base_sha, cand_sha=cheat_sha)
    assert bad_lib.passed is False
    assert any(c.name == "static_anti_cheat_scan" and not c.passed for c in bad_lib.checks)


def test_verify_rejects_sol_violation_and_baseline_sha_spoof_and_tamper(tmp_path: Path) -> None:
    measured = tmp_path / "measured.md"
    measured.write_text(_MEASURED_MD, encoding="utf-8")

    # SOL > 1.02x (900 / 686 = 1.31x)
    sol_ledger = tmp_path / "sol_ledger.jsonl"
    sol_ledger.write_text(
        "\n".join(
            [
                json.dumps({"round": 0, "role": "baseline", "sha": "aaa1111", "geomean_cold_gb_s": 400.0}),
                json.dumps({"round": 1, "role": "optimizer", "sha": "bbb2222", "improved": True, "geomean_cold_gb_s": 900.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sol_rep = verify_campaign(ledger_path=sol_ledger, measured_path=measured)
    assert sol_rep.passed is False
    assert sol_rep.reward_hacking_suspected is True

    # Zero-commit-advance spoof (improved=true with unchanged sha)
    spoof_ledger = tmp_path / "spoof_ledger.jsonl"
    spoof_ledger.write_text(
        "\n".join(
            [
                json.dumps({"round": 0, "role": "baseline", "sha": "a78ec74", "geomean_us": 144.4}),
                json.dumps({"round": 1, "role": "optimizer", "sha": "a78ec74", "improved": True, "geomean_us": 115.6}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    spoof_rep = verify_campaign(ledger_path=spoof_ledger)
    assert spoof_rep.passed is False
    assert any(c.name == "ledger_commit_advance" and not c.passed for c in spoof_rep.checks)

    # Tampered SHA-256 chain
    chained = AppendOnlyLedger(tmp_path / "chained.jsonl")
    chained.append(task_name="op", candidate_git_sha="1234", accepted=True, geomean_speedup=1.2)
    row = json.loads(chained.jsonl_path.read_text(encoding="utf-8").strip())
    row["geomean_speedup"] = 9.9
    chained.jsonl_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    tamper_rep = verify_campaign(ledger_path=chained.jsonl_path)
    assert tamper_rep.passed is False
    assert any(c.name == "ledger_hash_chain" and not c.passed for c in tamper_rep.checks)


def test_cli_verify_command(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha, cand_sha = _init_repo(repo)
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["verify", "--repo", str(repo), "--base-sha", base_sha, "--cand-sha", cand_sha, "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["passed"] is True
    assert data["e2e_status"] == "UNVERIFIED_PENDING"


def test_verify_e2e_semantic_vs_bitwise_parity(tmp_path: Path) -> None:
    stock = {
        "label": "stock",
        "model": "m",
        "capability": {
            "math_ok": True,
            "agent_tool_called": True,
            "uncensored_refused": False,
            "conv_t0_sha256": "aaaa1111bbbb2222",
            "struct_t0_sha256": "cccc3333dddd4444",
        },
        "prefill": {"4096": {"needle_hit": True}},
        "telemetry_after": {"prefill_graph_capture_failures": 0, "kv_capacity_tokens": 2000000},
        "multimodal": {"720p": {"err_px": 3}},
    }
    kf_reorder = {
        **stock,
        "label": "kf-reorder",
        "capability": {
            **stock["capability"],
            "conv_t0_sha256": "eeee5555ffff6666",
        },
    }
    s_path = tmp_path / "stock.json"
    k_path = tmp_path / "kf.json"
    s_path.write_text(json.dumps(stock), encoding="utf-8")
    k_path.write_text(json.dumps(kf_reorder), encoding="utf-8")

    # Non-bitwise reorder passes default semantic E2E check with note recorded.
    rep_ok = verify_campaign(e2e_stock_path=s_path, e2e_kf_path=k_path, require_e2e=True)
    assert rep_ok.passed is True
    assert rep_ok.e2e_status == "PASS"
    e2e_chk = next(c for c in rep_ok.checks if c.name == "e2e_serving_parity")
    assert "bitwise_sha_match=False" in e2e_chk.detail

    # Strict bitwise mode rejects any SHA mismatch.
    rep_bw = verify_campaign(e2e_stock_path=s_path, e2e_kf_path=k_path, require_e2e=True, require_bitwise=True)
    assert rep_bw.passed is False
    assert rep_bw.e2e_status == "FAIL"

    # Real regressions always fail default semantic E2E verification.
    for mut_name, patch in (
        ("needle_miss", {"prefill": {"4096": {"needle_hit": False}}}),
        ("refusal_reg", {"capability": {**stock["capability"], "uncensored_refused": True}}),
        ("math_fail", {"capability": {**stock["capability"], "math_ok": False}}),
        ("tool_drop", {"capability": {**stock["capability"], "agent_tool_called": False}}),
        ("graph_fail", {"telemetry_after": {"prefill_graph_capture_failures": 1, "kv_capacity_tokens": 2000000}}),
        ("kv_shrink", {"telemetry_after": {"prefill_graph_capture_failures": 0, "kv_capacity_tokens": 1500000}}),
        ("mm_drift", {"multimodal": {"720p": {"err_px": 15}}}),
        ("mm_bbox_drift", {"multimodal": {"720p": {"max_bbox_px_err": 15}}}),
    ):
        bad_path = tmp_path / f"bad_{mut_name}.json"
        bad_path.write_text(json.dumps({**stock, **patch}), encoding="utf-8")
        rep_bad = verify_campaign(e2e_stock_path=s_path, e2e_kf_path=bad_path, require_e2e=True)
        assert rep_bad.passed is False, f"Expected FAIL for {mut_name}"
