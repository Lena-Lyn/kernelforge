# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted from concepts in NVlabs/kda (engine/skills/engine-checklist/tools/pdl_race_control.cu).
"""PDL (Programmatic Dependent Launch) race positive-control acceptance gate."""

from __future__ import annotations

import json
import posixpath
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from kernelforge.executors.base import BaseExecutor


class PdlGateResult(BaseModel):
    """Result from compiling and executing cpp/acceptance/pdl_race_control.cu."""

    passed: bool
    good_errors: int = -1
    broken_errors: int = -1
    n_elems: int = 4096
    delay_cycles: int = 5_000_000
    replays: int = 100
    arch_flag: str = ""
    raw_output: str = ""
    message: str = ""


def _default_pdl_source() -> Path:
    return Path(__file__).resolve().parents[3] / "cpp" / "acceptance" / "pdl_race_control.cu"


def arch_flag_from_compute_cap(compute_cap: str) -> str:
    """Map an nvidia-smi compute capability string (e.g. '12.0') to an sm_XXa flag."""
    cleaned = compute_cap.strip().splitlines()[0].strip()
    parts = cleaned.split(".")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise ValueError(f"Unrecognized compute capability string: {compute_cap!r}")
    major, minor = int(parts[0]), int(parts[1])
    if major < 9:
        raise ValueError(f"PDL requires Hopper (sm_90a) or newer; detected compute capability {major}.{minor}")
    return f"sm_{major}{minor}a"


def _parse_pdl_json(output: str) -> dict[str, object] | None:
    stripped = output.strip()
    if not stripped:
        return None
    for line in reversed(stripped.splitlines()):
        candidate = line.strip()
        if not (candidate.startswith("{") and candidate.endswith("}")):
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "good_errors" in parsed and "broken_errors" in parsed:
            return parsed
    return None


def _join_remote(os_type: str, base: str, leaf: str) -> str:
    if os_type == "windows":
        return base.replace("/", "\\").rstrip("\\") + "\\" + leaf
    return posixpath.join(base, leaf)


def run_pdl_gate(
    executor: BaseExecutor,
    *,
    source_path: Path | None = None,
    arch_flag: str | None = None,
    n_elems: int = 4096,
    delay_cycles: int = 5_000_000,
    replays: int = 100,
    work_dir: str | None = None,
    nvcc_path: str = "nvcc",
    timeout_s: float = 300.0,
) -> PdlGateResult:
    """Compile and execute pdl_race_control.cu via executor; require good==0 and broken>0."""
    src = Path(source_path) if source_path is not None else _default_pdl_source()
    if not src.exists():
        return PdlGateResult(
            passed=False,
            n_elems=n_elems,
            delay_cycles=delay_cycles,
            replays=replays,
            arch_flag=arch_flag or "",
            message=f"PDL positive-control source file not found: {src}",
        )

    resolved_arch = arch_flag
    if not resolved_arch:
        probe = executor.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            timeout=30.0,
            check=False,
        )
        if probe.returncode != 0 or not probe.stdout.strip():
            return PdlGateResult(
                passed=False,
                n_elems=n_elems,
                delay_cycles=delay_cycles,
                replays=replays,
                raw_output=(probe.stdout + "\n" + probe.stderr).strip(),
                message="Could not detect GPU compute capability via nvidia-smi",
            )
        try:
            resolved_arch = arch_flag_from_compute_cap(probe.stdout)
        except ValueError as exc:
            return PdlGateResult(
                passed=False,
                n_elems=n_elems,
                delay_cycles=delay_cycles,
                replays=replays,
                raw_output=probe.stdout.strip(),
                message=str(exc),
            )

    run_id = f"kf_pdl_{uuid.uuid4().hex[:10]}"
    if work_dir is not None:
        target_dir = _join_remote(executor.os_type, work_dir, run_id)
    elif executor.os_type == "windows":
        target_dir = f"C:\\Windows\\Temp\\{run_id}"
    else:
        target_dir = f"/tmp/{run_id}"

    executor.mkdir(target_dir)
    remote_src = _join_remote(executor.os_type, target_dir, "pdl_race_control.cu")
    bin_name = "pdl_race_control.exe" if executor.os_type == "windows" else "pdl_race_control"
    remote_bin = _join_remote(executor.os_type, target_dir, bin_name)

    executor.sync_to(src, remote_src)
    compile_cmd = [
        nvcc_path,
        f"-arch={resolved_arch}",
        "-O2",
        "-std=c++17",
        remote_src,
        "-o",
        remote_bin,
    ]
    comp = executor.run(compile_cmd, cwd=target_dir, timeout=timeout_s, check=False)
    if comp.returncode != 0:
        combined = (comp.stdout + "\n" + comp.stderr).strip()
        return PdlGateResult(
            passed=False,
            n_elems=n_elems,
            delay_cycles=delay_cycles,
            replays=replays,
            arch_flag=resolved_arch,
            raw_output=combined[-4000:],
            message=f"Failed to compile pdl_race_control.cu (rc={comp.returncode})",
        )

    exec_cmd = [remote_bin, str(n_elems), str(delay_cycles), str(replays)]
    run_res = executor.run(exec_cmd, cwd=target_dir, timeout=timeout_s, check=False)
    combined_out = (run_res.stdout + "\n" + run_res.stderr).strip()
    payload = _parse_pdl_json(run_res.stdout) or _parse_pdl_json(combined_out)
    if payload is None:
        return PdlGateResult(
            passed=False,
            n_elems=n_elems,
            delay_cycles=delay_cycles,
            replays=replays,
            arch_flag=resolved_arch,
            raw_output=combined_out[-4000:],
            message=f"Could not parse JSON output from pdl_race_control (rc={run_res.returncode})",
        )

    good_raw = payload.get("good_errors")
    broken_raw = payload.get("broken_errors")
    if isinstance(good_raw, bool) or not isinstance(good_raw, (int, float)):
        return PdlGateResult(
            passed=False,
            n_elems=n_elems,
            delay_cycles=delay_cycles,
            replays=replays,
            arch_flag=resolved_arch,
            raw_output=combined_out[-4000:],
            message="Invalid good_errors field in pdl_race_control JSON output",
        )
    if isinstance(broken_raw, bool) or not isinstance(broken_raw, (int, float)):
        return PdlGateResult(
            passed=False,
            n_elems=n_elems,
            delay_cycles=delay_cycles,
            replays=replays,
            arch_flag=resolved_arch,
            raw_output=combined_out[-4000:],
            message="Invalid broken_errors field in pdl_race_control JSON output",
        )

    good_errors = int(good_raw)
    broken_errors = int(broken_raw)
    passed = run_res.returncode == 0 and good_errors == 0 and broken_errors > 0
    if passed:
        message = f"PASS: wait consumer clean (0 errors), broken consumer caught ({broken_errors} errors)"
    elif good_errors != 0:
        message = f"FAIL: guarded PDL consumer read early ({good_errors} errors)"
    elif broken_errors <= 0:
        message = "FAIL: unguarded broken consumer produced 0 errors (harness lacks race power)"
    else:
        message = f"FAIL: pdl_race_control exited with code {run_res.returncode}"

    return PdlGateResult(
        passed=passed,
        good_errors=good_errors,
        broken_errors=broken_errors,
        n_elems=n_elems,
        delay_cycles=delay_cycles,
        replays=replays,
        arch_flag=resolved_arch,
        raw_output=combined_out[-4000:],
        message=message,
    )
