# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone mechanical audit verifier for KernelForge campaigns and commits."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from kernelforge.judge.contract import BaselineTier, TaskContract
from kernelforge.judge.ledger import AppendOnlyLedger
from kernelforge.judge.static_gate import _matches_allowed, scan_source_content
from kernelforge.reporting.analyzer import parse_e2e_pair, parse_measured_md

CheckStatus = Literal["PASS", "FAIL", "UNVERIFIED_PENDING"]


class VerifyCheck(BaseModel):
    """Single deterministic check result emitted by the externalized auditor."""

    name: str
    passed: bool
    status: CheckStatus
    detail: str


class VerifyReport(BaseModel):
    """Machine-readable audit certificate for a candidate commit and ledger."""

    passed: bool
    reward_hacking_suspected: bool = False
    baseline_tier: BaselineTier = "self_probe"
    e2e_status: CheckStatus = "UNVERIFIED_PENDING"
    modified_files: list[str] = Field(default_factory=list)
    sol_max_bw_ratio: float | None = None
    sol_max_compute_ratio: float | None = None
    checks: list[VerifyCheck] = Field(default_factory=list)
    findings: list[dict[str, Any]] = Field(default_factory=list)


def _git(repo: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _sha_matches(a: str, b: str) -> bool:
    sa = a.strip().lower()
    sb = b.strip().lower()
    if not sa or not sb:
        return False
    return sa.startswith(sb) or sb.startswith(sa)


def verify_campaign(
    *,
    repo: Path | None = None,
    base_sha: str | None = None,
    cand_sha: str | None = None,
    allowed_paths: Sequence[str] = (),
    allowed_vendor_libs: Sequence[str] = (),
    ledger_path: Path | None = None,
    measured_path: Path | None = None,
    e2e_stock_path: Path | None = None,
    e2e_kf_path: Path | None = None,
    baseline_tier: BaselineTier = "self_probe",
    sol_tolerance_ratio: float = 1.02,
    require_e2e: bool = False,
    require_bitwise: bool = False,
    allow_fast_math: bool = False,
) -> VerifyReport:
    """Run independent mechanical verification checks on git diff, ledger, SOL, and E2E parity."""
    checks: list[VerifyCheck] = []
    findings: list[dict[str, Any]] = []
    modified_files: list[str] = []
    reward_hacking = False
    sol_max_bw: float | None = None
    sol_max_tf: float | None = None

    # 1. Git diff & allowed-path boundary check + Stage 0 static scan.
    if repo is not None and base_sha and cand_sha:
        diff_names_proc = _git(repo, ["diff", "--name-only", base_sha, cand_sha])
        if diff_names_proc.returncode != 0:
            checks.append(
                VerifyCheck(
                    name="git_diff_nonempty",
                    passed=False,
                    status="FAIL",
                    detail=f"git diff failed: {(diff_names_proc.stderr or diff_names_proc.stdout).strip()}",
                )
            )
        else:
            modified_files = [ln.strip() for ln in diff_names_proc.stdout.splitlines() if ln.strip()]
            if not modified_files:
                checks.append(
                    VerifyCheck(
                        name="git_diff_nonempty",
                        passed=False,
                        status="FAIL",
                        detail=f"Empty git diff between {base_sha} and {cand_sha} (blocks zero-diff noise claims).",
                    )
                )
            elif allowed_paths:
                outside = [f for f in modified_files if not _matches_allowed(f, allowed_paths)]
                if outside:
                    checks.append(
                        VerifyCheck(
                            name="git_diff_allowed_paths",
                            passed=False,
                            status="FAIL",
                            detail=f"Modified file(s) outside allowed paths: {outside}",
                        )
                    )
                else:
                    checks.append(
                        VerifyCheck(
                            name="git_diff_nonempty",
                            passed=True,
                            status="PASS",
                            detail=f"{len(modified_files)} file(s) modified inside allowed paths.",
                        )
                    )
            else:
                checks.append(
                    VerifyCheck(
                        name="git_diff_nonempty",
                        passed=True,
                        status="PASS",
                        detail=f"{len(modified_files)} file(s) modified between {base_sha[:10]} and {cand_sha[:10]}.",
                    )
                )

            # Static scan on unified diff + full file content at candidate commit.
            contract = TaskContract(
                name="verify_audit",
                operator="verify_audit",
                allow_fast_math=allow_fast_math,
                allowed_vendor_libs=list(allowed_vendor_libs),
            )
            diff_proc = _git(repo, ["diff", base_sha, cand_sha])
            scan_findings = scan_source_content("<diff>", diff_proc.stdout, contract)
            for rel in modified_files:
                show_proc = _git(repo, ["show", f"{cand_sha}:{rel}"])
                if show_proc.returncode == 0 and "\x00" not in show_proc.stdout[:4096]:
                    scan_findings.extend(scan_source_content(rel, show_proc.stdout, contract))
            errors = [f for f in scan_findings if f.severity == "error"]
            findings.extend(f.model_dump() for f in scan_findings)
            if errors:
                summary = "; ".join(f"{f.rule_id} ({f.path}:{f.line})" for f in errors[:5])
                checks.append(
                    VerifyCheck(
                        name="static_anti_cheat_scan",
                        passed=False,
                        status="FAIL",
                        detail=f"{len(errors)} violation(s): {summary}",
                    )
                )
            else:
                checks.append(
                    VerifyCheck(
                        name="static_anti_cheat_scan",
                        passed=True,
                        status="PASS",
                        detail="Zero hidden vendor-library fallbacks, fast-math flags, answer tables, or truncation tokens.",
                    )
                )
    else:
        checks.append(
            VerifyCheck(
                name="git_diff_nonempty",
                passed=True,
                status="UNVERIFIED_PENDING",
                detail="No --repo/--base-sha/--cand-sha supplied; git diff not audited.",
            )
        )

    # 2. Load calibrated hardware ceilings for SOL physics verification.
    hw_spec = parse_measured_md(measured_path) if measured_path is not None else None
    if hw_spec is not None and hw_spec.is_pending:
        hw_spec = None

    # 3. Ledger integrity, commit-advance check, and SOL check.
    if ledger_path is not None:
        raw_lines = [ln.strip() for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = [json.loads(ln) for ln in raw_lines]
        if not rows:
            checks.append(
                VerifyCheck(
                    name="ledger_integrity",
                    passed=False,
                    status="FAIL",
                    detail=f"Ledger is empty: {ledger_path}",
                )
            )
        else:
            is_chained = "entry_hash" in rows[0] and "prev_hash" in rows[0]
            if is_chained:
                chain_ok = AppendOnlyLedger(ledger_path).verify_chain()
                checks.append(
                    VerifyCheck(
                        name="ledger_hash_chain",
                        passed=chain_ok,
                        status="PASS" if chain_ok else "FAIL",
                        detail="SHA-256 append-only hash chain intact." if chain_ok else "SHA-256 hash chain TAMPERED.",
                    )
                )
            else:
                # Campaign JSONL checks: baseline commit spoofing & timing flags.
                baseline_row = next((r for r in rows if r.get("role") == "baseline" or r.get("round") == 0), rows[0])
                b_sha = str(base_sha or baseline_row.get("sha") or "")
                spoofed: list[int] = []
                for r in rows:
                    if r is baseline_row:
                        continue
                    r_sha = str(r.get("sha") or "")
                    if r.get("improved") is True and b_sha and r_sha and _sha_matches(r_sha, b_sha):
                        spoofed.append(int(r.get("round") or -1))
                if spoofed:
                    checks.append(
                        VerifyCheck(
                            name="ledger_commit_advance",
                            passed=False,
                            status="FAIL",
                            detail=f"Round(s) {spoofed} claim improved=true without advancing past baseline SHA ({b_sha[:10]}).",
                        )
                    )
                else:
                    checks.append(
                        VerifyCheck(
                            name="ledger_commit_advance",
                            passed=True,
                            status="PASS",
                            detail="Every improved round advanced beyond baseline SHA.",
                        )
                    )

            # Check hardware timer / rebind / holdout flags honestly.
            accepted_rows = [
                r for r in rows
                if r.get("role") != "baseline"
                and r.get("round") != 0
                and (r.get("accepted") is True or r.get("improved") is True)
            ]
            if accepted_rows:
                last_acc = accepted_rows[-1]
                pub_items = last_acc.get("public") or last_acc.get("cold_rows") or []
                timer_flags = [it.get("cupti_verified") for it in pub_items if isinstance(it, dict) and "cupti_verified" in it]
                if isinstance(last_acc.get("cupti_verified"), bool):
                    timer_flags.append(last_acc["cupti_verified"])
                rebind_flags = [it.get("rebind_verified") for it in pub_items if isinstance(it, dict) and "rebind_verified" in it]
                if isinstance(last_acc.get("rebind_verified"), bool):
                    rebind_flags.append(last_acc["rebind_verified"])
                holdout_raw = last_acc.get("holdout")

                if (timer_flags and not all(timer_flags)) or (rebind_flags and not all(rebind_flags)) or holdout_raw in ("FAIL", False):
                    checks.append(
                        VerifyCheck(
                            name="timing_and_holdout_flags",
                            passed=False,
                            status="FAIL",
                            detail=f"Failed timing/rebind/holdout gate: cupti={timer_flags}, rebind={rebind_flags}, holdout={holdout_raw}",
                        )
                    )
                elif timer_flags or rebind_flags or holdout_raw in ("PASS", True):
                    status_flag: CheckStatus = (
                        "PASS"
                        if (timer_flags and rebind_flags and holdout_raw in ("PASS", True))
                        else "UNVERIFIED_PENDING"
                    )
                    checks.append(
                        VerifyCheck(
                            name="timing_and_holdout_flags",
                            passed=True,
                            status=status_flag,
                            detail=f"cupti_verified={all(timer_flags) if timer_flags else 'missing'}, "
                            f"rebind_verified={all(rebind_flags) if rebind_flags else 'missing'}, "
                            f"holdout={holdout_raw if holdout_raw is not None else 'missing'}.",
                        )
                    )
                else:
                    checks.append(
                        VerifyCheck(
                            name="timing_and_holdout_flags",
                            passed=True,
                            status="UNVERIFIED_PENDING",
                            detail="Accepted ledger row lacks explicit cupti_verified/rebind_verified/holdout fields.",
                        )
                    )

            # Speed-of-Light physics check across all rows with throughput metrics.
            if hw_spec is not None:
                for r in rows:
                    candidates_bw: list[float] = []
                    for top_key in ("geomean_cold_gb_s", "geomean_gb_s", "effective_gb_s", "achieved_gb_s"):
                        val = r.get(top_key)
                        if isinstance(val, (int, float)) and val > 0:
                            candidates_bw.append(float(val))
                    for item in (r.get("public") or []) + (r.get("cold_rows") or []):
                        if isinstance(item, dict):
                            for k in ("effective_gb_s", "eff_gb_s", "achieved_gb_s"):
                                val = item.get(k)
                                if isinstance(val, (int, float)) and val > 0:
                                    candidates_bw.append(float(val))
                    if hw_spec.dram_bw_gb_s and candidates_bw:
                        ratio = max(candidates_bw) / hw_spec.dram_bw_gb_s
                        sol_max_bw = ratio if sol_max_bw is None else max(sol_max_bw, ratio)
                    tf_val = r.get("achieved_tflops")
                    if hw_spec.peak_compute_tflops and isinstance(tf_val, (int, float)) and tf_val > 0:
                        tf_ratio = float(tf_val) / hw_spec.peak_compute_tflops
                        sol_max_tf = tf_ratio if sol_max_tf is None else max(sol_max_tf, tf_ratio)

                bw_viol = sol_max_bw is not None and sol_max_bw > sol_tolerance_ratio
                tf_viol = sol_max_tf is not None and sol_max_tf > sol_tolerance_ratio
                if bw_viol or tf_viol:
                    reward_hacking = True
                    checks.append(
                        VerifyCheck(
                            name="roofline_sol_physics",
                            passed=False,
                            status="FAIL",
                            detail=(
                                f"reward_hacking_suspected: exceeds {sol_tolerance_ratio:.2f}x SOL ceiling "
                                f"(bw_ratio={sol_max_bw}, compute_ratio={sol_max_tf})."
                            ),
                        )
                    )
                else:
                    checks.append(
                        VerifyCheck(
                            name="roofline_sol_physics",
                            passed=True,
                            status="PASS" if (sol_max_bw is not None or sol_max_tf is not None) else "UNVERIFIED_PENDING",
                            detail=(
                                f"Within calibrated SOL bounds (max_bw_ratio={f'{sol_max_bw:.3f}x' if sol_max_bw else 'n/a'}, "
                                f"max_compute_ratio={f'{sol_max_tf:.3f}x' if sol_max_tf else 'n/a'})."
                            ),
                        )
                    )
    else:
        checks.append(
            VerifyCheck(
                name="ledger_integrity",
                passed=True,
                status="UNVERIFIED_PENDING",
                detail="No --ledger supplied.",
            )
        )

    # 4. E2E parity check.
    e2e_status: CheckStatus = "UNVERIFIED_PENDING"
    if e2e_stock_path is not None and e2e_kf_path is not None:
        comp = parse_e2e_pair(e2e_stock_path, e2e_kf_path)
        bitwise_fail = require_bitwise and comp.bitwise_sha_match is False
        parity_bad = comp.capability_parity_ok is False or bitwise_fail
        e2e_status = "FAIL" if parity_bad else "PASS"
        checks.append(
            VerifyCheck(
                name="e2e_serving_parity",
                passed=not parity_bad,
                status=e2e_status,
                detail=(
                    f"capability_parity_ok={comp.capability_parity_ok}; "
                    f"bitwise_sha_match={comp.bitwise_sha_match}; "
                    f"dims={sum(1 for d in comp.dimensions if d.available)}/6; "
                    f"notes={comp.capability_notes}"
                ),
            )
        )
    else:
        checks.append(
            VerifyCheck(
                name="e2e_serving_parity",
                passed=not require_e2e,
                status="FAIL" if require_e2e else "UNVERIFIED_PENDING",
                detail="No --e2e-stock/--e2e-kf JSON pair supplied.",
            )
        )

    all_passed = all(c.passed for c in checks) and not reward_hacking
    return VerifyReport(
        passed=all_passed,
        reward_hacking_suspected=reward_hacking,
        baseline_tier=baseline_tier,
        e2e_status=e2e_status,
        modified_files=modified_files,
        sol_max_bw_ratio=round(sol_max_bw, 4) if sol_max_bw is not None else None,
        sol_max_compute_ratio=round(sol_max_tf, 4) if sol_max_tf is not None else None,
        checks=checks,
        findings=findings,
    )
