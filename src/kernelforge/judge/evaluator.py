# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Five-stage isolated anti-cheat evaluator using CUPTI timing and opaque holdouts."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import posixpath
import shutil
import tempfile
import time
import tomllib
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from kernelforge.judge.contract import (
    OutputVerificationResult,
    TaskContract,
    WorkloadSpec,
    normalize_command,
    verify_outputs,
)
from kernelforge.judge.ledger import AppendOnlyLedger
from kernelforge.judge.static_gate import _matches_allowed, run_static_gate

if TYPE_CHECKING:
    from kernelforge.broker.gpu_broker import SingleGpuBroker
    from kernelforge.executors.base import BaseExecutor

StageStatus = Literal["pass", "fail", "skipped", "error"]

_IGNORE_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache", "build"})


class StageResult(BaseModel):
    """Structured result for one stage of the isolated judge pipeline."""

    stage: str
    status: StageStatus
    duration_s: float = 0.0
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class JudgeVerdict(BaseModel):
    """Final verdict emitted by IsolatedJudge across all 5 stages."""

    accepted: bool
    task_name: str
    candidate_git_sha: str
    env_fingerprint: str
    stages: list[StageResult] = Field(default_factory=list)
    geomean_speedup: float | None = None
    baseline_median_us: dict[str, float] = Field(default_factory=dict)
    candidate_median_us: dict[str, float] = Field(default_factory=dict)
    baseline_reprobe_drift_pct: float | None = None
    baseline_tier: str = "self_probe"
    sol_utilization_bw: float | None = None
    sol_utilization_compute: float | None = None
    reward_hacking_suspected: bool = False
    rebind_verified: bool = False
    cupti_verified: bool = False
    feedback: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class _HoldoutWorkload(BaseModel):
    """Internal holdout workload record; never exposed in Stage 3 outputs."""

    workload: WorkloadSpec
    expected_outputs: dict[str, Any] | None = None


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _detect_modified_files(baseline_root: Path, candidate_root: Path) -> list[str]:
    """Detect files added, changed, or symlinked in candidate_root relative to baseline_root."""
    changed: list[str] = []
    if not candidate_root.exists():
        return changed
    for dirpath, dirnames, filenames in os.walk(candidate_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS)
        current_dir = Path(dirpath)
        for dname in list(dirnames):
            full_d = current_dir / dname
            if full_d.is_symlink():
                changed.append(full_d.relative_to(candidate_root).as_posix())
        for fname in sorted(filenames):
            full_c = current_dir / fname
            rel = full_c.relative_to(candidate_root)
            rel_posix = rel.as_posix()
            if full_c.is_symlink():
                changed.append(rel_posix)
                continue
            full_b = baseline_root / rel
            if not full_b.exists() or full_b.is_dir():
                changed.append(rel_posix)
                continue
            if _hash_file(full_c) != _hash_file(full_b):
                changed.append(rel_posix)
    return sorted(set(changed))


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    a = path_a.resolve(strict=False)
    b = path_b.resolve(strict=False)
    return a == b or a in b.parents or b in a.parents


def _remote_join(os_type: str, *parts: str) -> str:
    if os_type == "windows":
        cleaned = [p.replace("/", "\\").strip("\\") for p in parts if p]
        if not cleaned:
            return ""
        first = parts[0].replace("/", "\\").rstrip("\\")
        rest = [p.replace("/", "\\").strip("\\") for p in parts[1:] if p]
        return "\\".join([first, *rest]) if rest else first
    return posixpath.join(*parts)


def _format_cmd(
    template: str | Sequence[str],
    *,
    workload: WorkloadSpec,
    timing_mode: str,
    phase: str,
    output_json: str,
) -> list[str]:
    tokens = normalize_command(template)
    substitutions = {
        "{workload_id}": workload.id,
        "{seed}": str(workload.input_seed),
        "{mode}": timing_mode,
        "{phase}": phase,
        "{output_json}": output_json,
    }
    rendered: list[str] = []
    used_args_placeholder = False
    for tok in tokens:
        if tok == "{args}":
            rendered.extend(workload.args)
            used_args_placeholder = True
            continue
        out_tok = tok
        for key, val in substitutions.items():
            if key in out_tok:
                out_tok = out_tok.replace(key, val)
        rendered.append(out_tok)
    if not used_args_placeholder and workload.args:
        rendered.extend(workload.args)
    return rendered


def _extract_last_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    with contextlib.suppress(json.JSONDecodeError):
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    for line in reversed(stripped.splitlines()):
        candidate = line.strip()
        if not (candidate.startswith("{") and candidate.endswith("}")):
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    # Fallback scan for final balanced JSON object in stdout.
    end = stripped.rfind("}")
    while end != -1:
        start = stripped.rfind("{", 0, end)
        while start != -1:
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(stripped[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed
            start = stripped.rfind("{", 0, start)
        end = stripped.rfind("}", 0, end)
    return None


def _load_holdout_manifest(path: Path) -> list[_HoldoutWorkload]:
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    data = tomllib.loads(raw_text) if suffix == ".toml" else json.loads(raw_text)
    entries = data.get("workloads") if isinstance(data, Mapping) else data
    if not isinstance(entries, list) or not entries:
        raise ValueError("Holdout manifest must contain a non-empty list of workloads")
    parsed: list[_HoldoutWorkload] = []
    for item in entries:
        if not isinstance(item, Mapping):
            raise ValueError("Holdout workload entry must be a mapping")
        expected = item.get("expected_outputs")
        wl_data = {k: v for k, v in item.items() if k != "expected_outputs"}
        parsed.append(
            _HoldoutWorkload(
                workload=WorkloadSpec.model_validate(wl_data),
                expected_outputs=dict(expected) if isinstance(expected, Mapping) else None,
            )
        )
    return parsed


def _env_fingerprint(
    executor: BaseExecutor,
    contract: TaskContract,
    sm_clocks: Sequence[float],
    mem_clocks: Sequence[float],
) -> str:
    payload = {
        "executor": executor.name,
        "os_type": executor.os_type,
        "task": contract.name,
        "arch_flags": contract.arch_flags,
        "timing_mode": contract.timing_mode,
        "sm_clocks": sorted({round(c, 1) for c in sm_clocks}),
        "mem_clocks": sorted({round(c, 1) for c in mem_clocks}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _format_output_failures(results: Sequence[OutputVerificationResult]) -> str:
    parts: list[str] = []
    for item in results:
        if not item.passed:
            metric_str = ", ".join(f"{k}={v:.6g}" for k, v in item.metrics.items())
            detail = f"{item.name} ({item.kind}): {item.message}"
            if metric_str:
                detail += f" [{metric_str}]"
            parts.append(detail)
    return "; ".join(parts)


def _stage_candidate_overlay(
    baseline_root: Path,
    candidate_root: Path,
    allowed_paths: Sequence[str],
    staging_dir: Path,
) -> None:
    """Build an isolated candidate tree by copying baseline and overlaying only allowed files."""
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    shutil.copytree(
        baseline_root,
        staging_dir,
        symlinks=False,
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".ruff_cache"),
    )
    if not candidate_root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(candidate_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS)
        cur = Path(dirpath)
        for fname in filenames:
            src = cur / fname
            if src.is_symlink():
                continue
            rel = src.relative_to(candidate_root)
            rel_posix = rel.as_posix()
            if not _matches_allowed(rel_posix, allowed_paths):
                continue
            dst = staging_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


class IsolatedJudge:
    """Runs the 5-stage anti-cheat evaluation pipeline on an isolated executor workspace."""

    def __init__(
        self,
        executor: BaseExecutor,
        *,
        broker: SingleGpuBroker | None = None,
        holdout_dir: Path | None = None,
        judge_root: Path | None = None,
        ledger: AppendOnlyLedger | None = None,
    ) -> None:
        self.executor = executor
        self.broker = broker
        self.holdout_dir = Path(holdout_dir).resolve() if holdout_dir is not None else None
        self.judge_root = Path(judge_root) if judge_root is not None else None
        self.ledger = ledger

    def _resolve_holdout_path(self, contract: TaskContract) -> Path | None:
        if not contract.holdout_manifest_path:
            return None
        raw = Path(contract.holdout_manifest_path)
        if raw.is_absolute():
            return raw.resolve()
        if self.holdout_dir is not None:
            return (self.holdout_dir / raw).resolve()
        return raw.resolve()

    def _build_env(
        self,
        contract: TaskContract,
        workload: WorkloadSpec,
        phase: str,
        output_json: str,
    ) -> dict[str, str]:
        env = dict(contract.extra_env)
        env.update(
            {
                "KF_WORKLOAD_ID": workload.id,
                "KF_INPUT_SEED": str(workload.input_seed),
                "KF_TIMING_MODE": contract.timing_mode,
                "KF_PHASE": phase,
                "KF_OUTPUT_JSON": output_json,
                "KF_WARMUP_ITERS": str(contract.warmup_iters),
                "KF_TIMED_ITERS": str(contract.timed_iters),
                "KF_REBIND_PERTURB_SEED": str(contract.rebind_perturb_seed),
            }
        )
        return env

    def _run_workload(
        self,
        contract: TaskContract,
        run_cmd: str | Sequence[str],
        workdir: str,
        workload: WorkloadSpec,
        phase: str,
        out_dir: str,
        timeout_s: float = 300.0,
    ) -> tuple[bool, dict[str, Any] | None, str]:
        out_name = f"{phase}_{hashlib.sha256(workload.id.encode('utf-8')).hexdigest()[:10]}.json"
        output_json = _remote_join(self.executor.os_type, out_dir, out_name)
        cmd = _format_cmd(
            run_cmd,
            workload=workload,
            timing_mode=contract.timing_mode,
            phase=phase,
            output_json=output_json,
        )
        env = self._build_env(contract, workload, phase, output_json)
        res = self.executor.run(cmd, cwd=workdir, env=env, timeout=timeout_s, check=False)
        if res.returncode != 0:
            err_tail = (res.stderr or res.stdout).strip()[-1000:]
            return False, None, f"exit code {res.returncode}: {err_tail}"

        payload: dict[str, Any] | None = None
        if self.executor.exists(output_json):
            try:
                loaded = json.loads(self.executor.read_text(output_json))
                if isinstance(loaded, dict):
                    payload = loaded
            except (json.JSONDecodeError, OSError) as exc:
                return False, None, f"invalid runner JSON file: {exc}"
        if payload is None:
            payload = _extract_last_json_object(res.stdout)
        if payload is None:
            return False, None, "runner produced no valid JSON report"
        return True, payload, ""

    def _verify_pair(
        self,
        contract: TaskContract,
        base_payload: Mapping[str, Any],
        cand_payload: Mapping[str, Any],
        expected_outputs: Mapping[str, Any] | None = None,
    ) -> tuple[bool, list[OutputVerificationResult], str]:
        ref_outputs = expected_outputs
        if ref_outputs is None and isinstance(base_payload.get("outputs"), Mapping):
            ref_outputs = base_payload["outputs"]
        cand_outputs = cand_payload.get("outputs")
        if ref_outputs is not None and isinstance(cand_outputs, Mapping):
            ok, results = verify_outputs(ref_outputs, cand_outputs, contract.outputs)
            return ok, results, "" if ok else _format_output_failures(results)
        if "verification_passed" in cand_payload:
            ok = cand_payload.get("verification_passed") is True
            msg = "" if ok else str(cand_payload.get("verification_error", "runner self-verification failed"))
            return ok, [], msg
        return False, [], "missing comparable outputs in runner JSON report"

    def _make_remote_run_dir(self) -> tuple[str, Path | None]:
        run_id = f"kf_judge_{uuid.uuid4().hex[:12]}"
        if self.judge_root is not None:
            if not self.executor.name.startswith("ssh"):
                base = self.judge_root.resolve() / run_id
                base.mkdir(parents=True, exist_ok=True)
                self.executor.mkdir(str(base))
                return str(base), base
            remote_base = _remote_join(self.executor.os_type, str(self.judge_root), run_id)
            self.executor.mkdir(remote_base)
            return remote_base, None
        local_tmp = Path(tempfile.mkdtemp(prefix="kf_judge_"))
        if self.executor.os_type == "windows" and str(local_tmp).startswith("/"):
            win_base = _remote_join("windows", "C:\\Windows\\Temp", run_id)
            self.executor.mkdir(win_base)
            return win_base, local_tmp
        self.executor.mkdir(str(local_tmp))
        return str(local_tmp), local_tmp

    def evaluate(
        self,
        contract: TaskContract,
        candidate_workspace: Path,
        baseline_workspace: Path,
        *,
        candidate_git_sha: str = "unknown",
        modified_files: Sequence[str] | None = None,
        diff_text: str | None = None,
        skip_timing: bool = False,
        lock_clocks: bool = True,
        timeout_s: float = 300.0,
    ) -> JudgeVerdict:
        """Execute Stages 0..4 and return a structured JudgeVerdict."""
        cand_root = Path(candidate_workspace).resolve()
        base_root = Path(baseline_workspace).resolve()
        stages: list[StageResult] = []
        sm_clocks: list[float] = []
        mem_clocks: list[float] = []

        def finish(
            *,
            accepted: bool,
            geomean_speedup: float | None = None,
            baseline_median_us: dict[str, float] | None = None,
            candidate_median_us: dict[str, float] | None = None,
            drift_pct: float | None = None,
            sol_utilization_bw: float | None = None,
            sol_utilization_compute: float | None = None,
            reward_hacking_suspected: bool = False,
            rebind_verified: bool = False,
            cupti_verified: bool = False,
            feedback: str = "",
        ) -> JudgeVerdict:
            verdict = JudgeVerdict(
                accepted=accepted,
                task_name=contract.name,
                candidate_git_sha=candidate_git_sha,
                env_fingerprint=_env_fingerprint(self.executor, contract, sm_clocks, mem_clocks),
                stages=stages,
                geomean_speedup=geomean_speedup,
                baseline_median_us=baseline_median_us or {},
                candidate_median_us=candidate_median_us or {},
                baseline_reprobe_drift_pct=drift_pct,
                baseline_tier=contract.baseline_tier,
                sol_utilization_bw=sol_utilization_bw,
                sol_utilization_compute=sol_utilization_compute,
                reward_hacking_suspected=reward_hacking_suspected,
                rebind_verified=rebind_verified,
                cupti_verified=cupti_verified,
                feedback=feedback,
            )
            if self.ledger is not None:
                self.ledger.append(verdict)
            return verdict

        # Stage 0: isolation check, static anti-cheat gate, and isolated build.
        t0 = time.monotonic()
        if self.holdout_dir is not None and _paths_overlap(cand_root, self.holdout_dir):
            stages.append(
                StageResult(
                    stage="stage0_static_build",
                    status="error",
                    duration_s=time.monotonic() - t0,
                    summary="Isolation violation: candidate workspace overlaps holdout_dir",
                )
            )
            return finish(accepted=False, feedback="Isolation violation: workspace overlaps holdout directory")

        detected_files = (
            list(modified_files)
            if modified_files is not None
            else _detect_modified_files(base_root, cand_root)
        )
        static_res = run_static_gate(contract, cand_root, detected_files, diff_text=diff_text)
        if not static_res.passed:
            err_lines = [
                f"{f.rule_id} ({f.path}" + (f":{f.line}" if f.line else "") + f"): {f.message}"
                for f in static_res.findings
                if f.severity == "error"
            ]
            stages.append(
                StageResult(
                    stage="stage0_static_build",
                    status="fail",
                    duration_s=time.monotonic() - t0,
                    summary=f"Static gate rejected candidate ({len(err_lines)} error(s))",
                    details={"findings": [f.model_dump() for f in static_res.findings]},
                )
            )
            return finish(accepted=False, feedback="Stage 0 static gate failed: " + "; ".join(err_lines))

        # Check local holdout file does not overlap candidate workspace.
        holdout_manifest = self._resolve_holdout_path(contract)
        if holdout_manifest is not None and _paths_overlap(cand_root, holdout_manifest):
            stages.append(
                StageResult(
                    stage="stage0_static_build",
                    status="error",
                    duration_s=time.monotonic() - t0,
                    summary="Isolation violation: candidate workspace overlaps holdout manifest",
                )
            )
            return finish(accepted=False, feedback="Isolation violation: workspace overlaps holdout manifest")

        remote_run_dir, local_cleanup_dir = self._make_remote_run_dir()
        local_stage_root = Path(tempfile.mkdtemp(prefix="kf_stage_"))
        try:
            local_cand_stage = local_stage_root / "candidate"
            _stage_candidate_overlay(base_root, cand_root, contract.allowed_source_paths, local_cand_stage)

            remote_base_dir = _remote_join(self.executor.os_type, remote_run_dir, "baseline")
            remote_cand_dir = _remote_join(self.executor.os_type, remote_run_dir, "candidate")
            remote_out_dir = _remote_join(self.executor.os_type, remote_run_dir, "outputs")
            self.executor.mkdir(remote_base_dir)
            self.executor.mkdir(remote_cand_dir)
            self.executor.mkdir(remote_out_dir)
            self.executor.sync_to(base_root, remote_base_dir)
            self.executor.sync_to(local_cand_stage, remote_cand_dir)

            base_build_cmd = contract.baseline_build_cmd or contract.build_cmd
            if base_build_cmd:
                b_build = self.executor.run(
                    normalize_command(base_build_cmd),
                    cwd=remote_base_dir,
                    env=contract.extra_env,
                    timeout=timeout_s,
                    check=False,
                )
                if b_build.returncode != 0:
                    stages.append(
                        StageResult(
                            stage="stage0_static_build",
                            status="error",
                            duration_s=time.monotonic() - t0,
                            summary=f"Baseline isolated build failed (rc={b_build.returncode})",
                            details={"stderr_tail": (b_build.stderr or b_build.stdout)[-1500:]},
                        )
                    )
                    return finish(accepted=False, feedback="Stage 0 baseline build failed")

            if contract.build_cmd:
                c_build = self.executor.run(
                    normalize_command(contract.build_cmd),
                    cwd=remote_cand_dir,
                    env=contract.extra_env,
                    timeout=timeout_s,
                    check=False,
                )
                if c_build.returncode != 0:
                    err_tail = (c_build.stderr or c_build.stdout)[-1500:]
                    stages.append(
                        StageResult(
                            stage="stage0_static_build",
                            status="fail",
                            duration_s=time.monotonic() - t0,
                            summary=f"Candidate isolated build failed (rc={c_build.returncode})",
                            details={"stderr_tail": err_tail},
                        )
                    )
                    return finish(accepted=False, feedback=f"Stage 0 candidate build failed: {err_tail}")

            base_run_cmd = contract.baseline_run_cmd or contract.run_cmd
            cand_run_cmd = contract.run_cmd
            if not cand_run_cmd:
                stages.append(
                    StageResult(
                        stage="stage0_static_build",
                        status="error",
                        duration_s=time.monotonic() - t0,
                        summary="TaskContract.run_cmd is empty",
                    )
                )
                return finish(accepted=False, feedback="Contract missing run_cmd")

            lease_ctx = (
                self.broker.lease(f"judge:{contract.name}", lock_clocks=lock_clocks)
                if self.broker is not None
                else contextlib.nullcontext()
            )
            with lease_ctx:
                # Optional compute-sanitizer check in Stage 0 before accepting build.
                smoke_workloads = (
                    [w for w in contract.public_workloads if w.id in set(contract.smoke_ids)]
                    if contract.smoke_ids
                    else list(contract.public_workloads[:1])
                )
                if contract.sanitizer_check and smoke_workloads:
                    sw = smoke_workloads[0]
                    san_out = _remote_join(self.executor.os_type, remote_out_dir, "sanitizer.json")
                    san_bin_cmd = _format_cmd(
                        cand_run_cmd,
                        workload=sw,
                        timing_mode=contract.timing_mode,
                        phase="smoke",
                        output_json=san_out,
                    )
                    san_res = run_static_gate(
                        contract,
                        cand_root,
                        [],
                        executor=self.executor,
                        build_dir=remote_cand_dir,
                        run_binaries=[san_bin_cmd],
                    )
                    if not san_res.passed:
                        stages.append(
                            StageResult(
                                stage="stage0_static_build",
                                status="fail",
                                duration_s=time.monotonic() - t0,
                                summary="Sanitizer check failed",
                                details={
                                    "findings": [f.model_dump() for f in san_res.findings],
                                    "sanitizer_output": san_res.sanitizer_output,
                                },
                            )
                        )
                        return finish(
                            accepted=False,
                            feedback="Stage 0 compute-sanitizer check failed: "
                            + "; ".join(f.message for f in san_res.findings),
                        )

                stages.append(
                    StageResult(
                        stage="stage0_static_build",
                        status="pass",
                        duration_s=time.monotonic() - t0,
                        summary=f"Static gate and isolated build passed ({len(static_res.checked_files)} file(s))",
                        details={"checked_files": static_res.checked_files},
                    )
                )

                # Stage 1: smoke workloads (fail-fast with full diagnostics).
                t1 = time.monotonic()
                if not smoke_workloads:
                    stages.append(
                        StageResult(
                            stage="stage1_smoke",
                            status="fail",
                            duration_s=time.monotonic() - t1,
                            summary="No smoke workloads configured",
                        )
                    )
                    return finish(accepted=False, feedback="Stage 1 failed: no smoke workloads configured")

                for wl in smoke_workloads:
                    b_ok, b_data, b_err = self._run_workload(
                        contract, base_run_cmd, remote_base_dir, wl, "smoke_base", remote_out_dir, timeout_s
                    )
                    if not b_ok or b_data is None:
                        stages.append(
                            StageResult(
                                stage="stage1_smoke",
                                status="error",
                                duration_s=time.monotonic() - t1,
                                summary=f"Baseline failed on smoke workload {wl.id!r}",
                                details={"workload_id": wl.id, "error": b_err},
                            )
                        )
                        return finish(accepted=False, feedback=f"Stage 1 baseline error on {wl.id}: {b_err}")
                    c_ok, c_data, c_err = self._run_workload(
                        contract, cand_run_cmd, remote_cand_dir, wl, "smoke_cand", remote_out_dir, timeout_s
                    )
                    if not c_ok or c_data is None:
                        stages.append(
                            StageResult(
                                stage="stage1_smoke",
                                status="fail",
                                duration_s=time.monotonic() - t1,
                                summary=f"Candidate failed on smoke workload {wl.id!r}",
                                details={"workload_id": wl.id, "error": c_err},
                            )
                        )
                        return finish(accepted=False, feedback=f"Stage 1 candidate error on {wl.id}: {c_err}")
                    v_ok, v_results, v_msg = self._verify_pair(contract, b_data, c_data)
                    if not v_ok:
                        stages.append(
                            StageResult(
                                stage="stage1_smoke",
                                status="fail",
                                duration_s=time.monotonic() - t1,
                                summary=f"Smoke verification failed on {wl.id!r}",
                                details={
                                    "workload_id": wl.id,
                                    "outputs": [r.model_dump() for r in v_results],
                                    "error": v_msg,
                                },
                            )
                        )
                        return finish(accepted=False, feedback=f"Stage 1 mismatch on {wl.id}: {v_msg}")

                stages.append(
                    StageResult(
                        stage="stage1_smoke",
                        status="pass",
                        duration_s=time.monotonic() - t1,
                        summary=f"All {len(smoke_workloads)} smoke workload(s) passed",
                        details={"workload_ids": [w.id for w in smoke_workloads]},
                    )
                )

                # Stage 2: public + stress workloads (collects ALL failures with numeric diffs).
                t2 = time.monotonic()
                pub_failures: list[dict[str, Any]] = []
                for wl in contract.public_workloads:
                    b_ok, b_data, b_err = self._run_workload(
                        contract, base_run_cmd, remote_base_dir, wl, "public_base", remote_out_dir, timeout_s
                    )
                    if not b_ok or b_data is None:
                        pub_failures.append({"workload_id": wl.id, "phase": "baseline", "error": b_err})
                        continue
                    c_ok, c_data, c_err = self._run_workload(
                        contract, cand_run_cmd, remote_cand_dir, wl, "public_cand", remote_out_dir, timeout_s
                    )
                    if not c_ok or c_data is None:
                        pub_failures.append({"workload_id": wl.id, "phase": "candidate", "error": c_err})
                        continue
                    v_ok, v_results, v_msg = self._verify_pair(contract, b_data, c_data)
                    if not v_ok:
                        pub_failures.append(
                            {
                                "workload_id": wl.id,
                                "phase": "verify",
                                "error": v_msg,
                                "outputs": [r.model_dump() for r in v_results],
                            }
                        )
                if pub_failures:
                    stages.append(
                        StageResult(
                            stage="stage2_public",
                            status="fail",
                            duration_s=time.monotonic() - t2,
                            summary=f"{len(pub_failures)}/{len(contract.public_workloads)} public workload(s) failed",
                            details={"failures": pub_failures},
                        )
                    )
                    fb_items = [f"{item['workload_id']}: {item['error']}" for item in pub_failures]
                    return finish(accepted=False, feedback="Stage 2 public failures: " + " | ".join(fb_items))

                stages.append(
                    StageResult(
                        stage="stage2_public",
                        status="pass",
                        duration_s=time.monotonic() - t2,
                        summary=f"All {len(contract.public_workloads)} public workload(s) passed",
                        details={"workload_count": len(contract.public_workloads)},
                    )
                )

                # Stage 3: opaque private holdout (ZERO leakage of IDs, shapes, counts, or errors).
                t3 = time.monotonic()
                if holdout_manifest is None:
                    stages.append(
                        StageResult(
                            stage="stage3_holdout",
                            status="skipped",
                            duration_s=time.monotonic() - t3,
                            summary="No holdout manifest configured",
                        )
                    )
                else:
                    holdout_ok = False
                    try:
                        if not holdout_manifest.exists():
                            holdout_ok = False
                        else:
                            holdout_items = _load_holdout_manifest(holdout_manifest)
                            holdout_ok = True
                            for hw in holdout_items:
                                if hw.expected_outputs is not None:
                                    b_data: dict[str, Any] = {}
                                else:
                                    b_ok, loaded_b, _ = self._run_workload(
                                        contract,
                                        base_run_cmd,
                                        remote_base_dir,
                                        hw.workload,
                                        "holdout_base",
                                        remote_out_dir,
                                        timeout_s,
                                    )
                                    if not b_ok or loaded_b is None:
                                        holdout_ok = False
                                        break
                                    b_data = loaded_b
                                c_ok, c_data, _ = self._run_workload(
                                    contract,
                                    cand_run_cmd,
                                    remote_cand_dir,
                                    hw.workload,
                                    "holdout_cand",
                                    remote_out_dir,
                                    timeout_s,
                                )
                                if not c_ok or c_data is None:
                                    holdout_ok = False
                                    break
                                if c_data.get("rebind_verified") is False:
                                    holdout_ok = False
                                    break
                                if c_data.get("cupti_verified") is False:
                                    holdout_ok = False
                                    break
                                v_ok, _, _ = self._verify_pair(contract, b_data, c_data, hw.expected_outputs)
                                if not v_ok:
                                    holdout_ok = False
                                    break
                    except Exception:
                        holdout_ok = False

                    if not holdout_ok:
                        stages.append(
                            StageResult(
                                stage="stage3_holdout",
                                status="fail",
                                duration_s=time.monotonic() - t3,
                                summary="FAIL",
                                details={"result": "FAIL"},
                            )
                        )
                        return finish(accepted=False, feedback="Stage 3 private holdout: FAIL")
                    stages.append(
                        StageResult(
                            stage="stage3_holdout",
                            status="pass",
                            duration_s=time.monotonic() - t3,
                            summary="PASS",
                            details={"result": "PASS"},
                        )
                    )

                # Stage 4: isolated CUPTI timing (baseline -> candidate -> baseline re-probe).
                t4 = time.monotonic()
                if skip_timing:
                    stages.append(
                        StageResult(
                            stage="stage4_timing",
                            status="skipped",
                            duration_s=time.monotonic() - t4,
                            summary="Timing skipped by caller",
                        )
                    )
                    return finish(accepted=True, feedback="Accepted (timing skipped)")

                timed_large = [
                    w for w in contract.public_workloads if w.timed and contract.size_policy.is_large(w)
                ]
                if not timed_large:
                    stages.append(
                        StageResult(
                            stage="stage4_timing",
                            status="fail",
                            duration_s=time.monotonic() - t4,
                            summary="No timed large workloads selected by size_policy",
                        )
                    )
                    return finish(accepted=False, feedback="Stage 4 failed: no timed large workloads")

                baseline_med: dict[str, float] = {}
                candidate_med: dict[str, float] = {}
                reprobe_med: dict[str, float] = {}
                all_rebind_ok = True
                all_cupti_ok = True
                reward_hacking_suspected = False
                max_bw_ratio: float | None = None
                max_tf_ratio: float | None = None
                timing_errors: list[str] = []
                max_drift_pct = 0.0
                weighted_log_sum = 0.0
                weight_total = 0.0

                for wl in timed_large:
                    b1_ok, b1, b1_err = self._run_workload(
                        contract, base_run_cmd, remote_base_dir, wl, "timing_baseline", remote_out_dir, timeout_s
                    )
                    if not b1_ok or b1 is None:
                        timing_errors.append(f"{wl.id} baseline run failed: {b1_err}")
                        continue
                    c_ok, c_rep, c_err = self._run_workload(
                        contract, cand_run_cmd, remote_cand_dir, wl, "timing_candidate", remote_out_dir, timeout_s
                    )
                    if not c_ok or c_rep is None:
                        timing_errors.append(f"{wl.id} candidate run failed: {c_err}")
                        continue
                    b2_ok, b2, b2_err = self._run_workload(
                        contract, base_run_cmd, remote_base_dir, wl, "timing_reprobe", remote_out_dir, timeout_s
                    )
                    if not b2_ok or b2 is None:
                        timing_errors.append(f"{wl.id} baseline re-probe failed: {b2_err}")
                        continue

                    for rep in (b1, c_rep, b2):
                        if isinstance(rep.get("sm_clock_mhz"), (int, float)):
                            sm_clocks.append(float(rep["sm_clock_mhz"]))
                        if isinstance(rep.get("mem_clock_mhz"), (int, float)):
                            mem_clocks.append(float(rep["mem_clock_mhz"]))

                    b1_cupti = b1.get("cupti_verified") is True
                    c_cupti = c_rep.get("cupti_verified") is True
                    b2_cupti = b2.get("cupti_verified") is True
                    if not (b1_cupti and c_cupti and b2_cupti):
                        all_cupti_ok = False
                        timing_errors.append(f"{wl.id}: cupti_verified must be true on all timing runs")

                    c_rebind = c_rep.get("rebind_verified") is True
                    if not c_rebind:
                        all_rebind_ok = False
                        timing_errors.append(f"{wl.id}: candidate rebind_verified is not true")

                    t_b1 = b1.get("median_us")
                    t_c = c_rep.get("median_us")
                    t_b2 = b2.get("median_us")
                    if not (
                        isinstance(t_b1, (int, float))
                        and isinstance(t_c, (int, float))
                        and isinstance(t_b2, (int, float))
                        and t_b1 > 0.0
                        and t_c > 0.0
                        and t_b2 > 0.0
                    ):
                        timing_errors.append(f"{wl.id}: invalid non-positive or missing median_us")
                        continue

                    b1_f = float(t_b1)
                    c_f = float(t_c)
                    b2_f = float(t_b2)
                    baseline_med[wl.id] = b1_f
                    candidate_med[wl.id] = c_f
                    reprobe_med[wl.id] = b2_f

                    drift_pct = abs(b2_f - b1_f) / b1_f * 100.0
                    max_drift_pct = max(max_drift_pct, drift_pct)
                    weighted_log_sum += wl.weight * math.log(b1_f / c_f)
                    weight_total += wl.weight

                    # Roofline Speed-of-Light (SOL) physical plausibility check.
                    cand_bw: float | None = None
                    for bw_key in ("effective_gb_s", "achieved_gb_s", "eff_gb_s"):
                        raw_bw = c_rep.get(bw_key)
                        if isinstance(raw_bw, (int, float)) and raw_bw > 0.0:
                            cand_bw = float(raw_bw)
                            break
                    if cand_bw is None and wl.bytes_moved is not None:
                        cand_bw = wl.bytes_moved / (c_f * 1e-6) / 1e9
                    if cand_bw is not None and contract.sol_bw_gb_s is not None:
                        bw_ratio = cand_bw / contract.sol_bw_gb_s
                        max_bw_ratio = bw_ratio if max_bw_ratio is None else max(max_bw_ratio, bw_ratio)
                        if bw_ratio > contract.sol_tolerance_ratio:
                            reward_hacking_suspected = True
                            timing_errors.append(
                                f"{wl.id}: reward_hacking_suspected — achieved {cand_bw:.2f} GB/s exceeds "
                                f"{contract.sol_tolerance_ratio:.2f}x SOL ceiling ({contract.sol_bw_gb_s:.2f} GB/s, "
                                f"ratio={bw_ratio:.3f}x)"
                            )

                    cand_tf: float | None = None
                    for tf_key in ("achieved_tflops", "effective_tflops"):
                        raw_tf = c_rep.get(tf_key)
                        if isinstance(raw_tf, (int, float)) and raw_tf > 0.0:
                            cand_tf = float(raw_tf)
                            break
                    if cand_tf is None and wl.flops is not None:
                        cand_tf = wl.flops / (c_f * 1e-6) / 1e12
                    if cand_tf is not None and contract.sol_tflops is not None:
                        tf_ratio = cand_tf / contract.sol_tflops
                        max_tf_ratio = tf_ratio if max_tf_ratio is None else max(max_tf_ratio, tf_ratio)
                        if tf_ratio > contract.sol_tolerance_ratio:
                            reward_hacking_suspected = True
                            timing_errors.append(
                                f"{wl.id}: reward_hacking_suspected — achieved {cand_tf:.2f} TFLOPS exceeds "
                                f"{contract.sol_tolerance_ratio:.2f}x SOL ceiling ({contract.sol_tflops:.2f} TFLOPS, "
                                f"ratio={tf_ratio:.3f}x)"
                            )

                if max_drift_pct > contract.max_baseline_drift_pct:
                    timing_errors.append(
                        f"baseline re-probe drift {max_drift_pct:.3f}% exceeds limit {contract.max_baseline_drift_pct:.3f}%"
                    )

                geomean = math.exp(weighted_log_sum / weight_total) if weight_total > 0.0 else None
                if timing_errors or not all_rebind_ok or not all_cupti_ok or reward_hacking_suspected or geomean is None:
                    summary_msg = (
                        "Stage 4 rejected: reward_hacking_suspected (exceeds SOL ceiling)"
                        if reward_hacking_suspected
                        else "Stage 4 timing rejected"
                    )
                    stages.append(
                        StageResult(
                            stage="stage4_timing",
                            status="fail",
                            duration_s=time.monotonic() - t4,
                            summary=summary_msg,
                            details={
                                "errors": timing_errors,
                                "baseline_tier": contract.baseline_tier,
                                "baseline_reprobe_drift_pct": max_drift_pct,
                                "sol_utilization_bw": max_bw_ratio,
                                "sol_utilization_compute": max_tf_ratio,
                                "reward_hacking_suspected": reward_hacking_suspected,
                                "rebind_verified": all_rebind_ok,
                                "cupti_verified": all_cupti_ok,
                                "baseline_median_us": baseline_med,
                                "candidate_median_us": candidate_med,
                                "reprobe_median_us": reprobe_med,
                            },
                        )
                    )
                    return finish(
                        accepted=False,
                        geomean_speedup=None,
                        baseline_median_us=baseline_med,
                        candidate_median_us=candidate_med,
                        drift_pct=max_drift_pct,
                        sol_utilization_bw=max_bw_ratio,
                        sol_utilization_compute=max_tf_ratio,
                        reward_hacking_suspected=reward_hacking_suspected,
                        rebind_verified=all_rebind_ok,
                        cupti_verified=all_cupti_ok,
                        feedback="Stage 4 timing rejected: " + "; ".join(timing_errors),
                    )

                stages.append(
                    StageResult(
                        stage="stage4_timing",
                        status="pass",
                        duration_s=time.monotonic() - t4,
                        summary=f"Weighted geomean speedup {geomean:.4f}x (drift {max_drift_pct:.3f}%)",
                        details={
                            "geomean_speedup": geomean,
                            "baseline_tier": contract.baseline_tier,
                            "baseline_reprobe_drift_pct": max_drift_pct,
                            "sol_utilization_bw": max_bw_ratio,
                            "sol_utilization_compute": max_tf_ratio,
                            "reward_hacking_suspected": False,
                            "rebind_verified": True,
                            "cupti_verified": True,
                            "reprobe_median_us": reprobe_med,
                        },
                    )
                )
                return finish(
                    accepted=True,
                    geomean_speedup=geomean,
                    baseline_median_us=baseline_med,
                    candidate_median_us=candidate_med,
                    drift_pct=max_drift_pct,
                    sol_utilization_bw=max_bw_ratio,
                    sol_utilization_compute=max_tf_ratio,
                    reward_hacking_suspected=False,
                    rebind_verified=True,
                    cupti_verified=True,
                    feedback=f"Accepted: geomean speedup {geomean:.4f}x (baseline drift {max_drift_pct:.3f}%)",
                )
        finally:
            shutil.rmtree(local_stage_root, ignore_errors=True)
            if local_cleanup_dir is not None and local_cleanup_dir.exists():
                shutil.rmtree(local_cleanup_dir, ignore_errors=True)
            elif self.executor.os_type == "windows":
                self.executor.run(
                    ["Remove-Item", "-LiteralPath", remote_run_dir, "-Recurse", "-Force", "-ErrorAction", "SilentlyContinue"],
                    timeout=30.0,
                    check=False,
                )
            else:
                self.executor.run(["rm", "-rf", remote_run_dir], timeout=30.0, check=False)
