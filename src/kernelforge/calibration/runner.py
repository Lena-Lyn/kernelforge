# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Cross-OS hardware calibration runner executing KernelForge C++/CUDA probes."""

from __future__ import annotations

import json
import posixpath
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from pydantic import BaseModel, Field

from kernelforge.executors.base import BaseExecutor

STANDARD_PROBES: tuple[str, ...] = (
    "fixed_costs",
    "op_latency",
    "cluster_sync_latency",
    "ldg_sweep",
    "fma_and_read",
    "launch_cost",
    "cross_sm_sync",
    "cluster_occupancy",
    "tma_sweep",
    "probe_mma_sm120",
    "pdl_race_control",
)

_SM90_PROBES: frozenset[str] = frozenset(
    {"cluster_sync_latency", "tma_sweep", "pdl_race_control"}
)
_SM80_PROBES: frozenset[str] = frozenset({"probe_mma_sm120"})


class DeviceCaps(BaseModel):
    """Structured GPU hardware capabilities reported by ``probe_device_caps``."""

    device_index: int = 0
    device_name: str
    compute_cap: str
    arch_code: str
    arch_family: str
    sm_count: int
    smem_per_sm_bytes: int
    smem_per_block_optin_bytes: int
    l2_cache_bytes: int
    regs_per_sm: int
    max_threads_per_sm: int
    warp_size: int
    mem_bus_width_bits: int
    mem_total_bytes: int
    sm_clock_mhz: float = 0.0
    max_sm_clock_mhz: float = 0.0
    mem_clock_mhz: float = 0.0
    max_mem_clock_mhz: float = 0.0
    peak_mem_bw_gb_s: float = 0.0
    cooperative_launch: bool = False
    cluster_launch: bool = False
    has_tmem: bool = False
    has_tcgen05: bool = False
    has_wgmma: bool = False
    has_block_scaled_mma_sync: bool = False
    cuda_runtime_version: int = 0
    cuda_driver_version: int = 0
    clock_source: str = "unknown"

    @property
    def major_minor(self) -> tuple[int, int]:
        """Return compute capability parsed as ``(major, minor)``."""
        parts = self.compute_cap.split(".")
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return (major, minor)


class ProbeResult(BaseModel):
    """Structured outcome of a single calibration probe invocation."""

    name: str
    ok: bool
    supported: bool = True
    exit_code: int = 0
    duration_s: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)
    raw_stdout: str = ""
    raw_stderr: str = ""
    error: str | None = None


class CalibrationReport(BaseModel):
    """Complete hardware calibration report persisted as JSON."""

    schema_version: str = "1.0"
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    os_type: str
    cuda_arch_flag: str
    driver_version: str = ""
    toolkit_version: str = ""
    device_caps: DeviceCaps
    cupti_selftest_ok: bool = False
    cupti_cheat_caught: bool = False
    cupti_selftest: ProbeResult | None = None
    cupti_cheat_test: ProbeResult | None = None
    probes: dict[str, ProbeResult] = Field(default_factory=dict)

    @property
    def all_required_gates_ok(self) -> bool:
        """Return True when CUPTI self-test and anti-cheat control both passed."""
        return self.cupti_selftest_ok and self.cupti_cheat_caught


def _join_remote(os_type: str, *parts: str) -> str:
    if os_type == "windows":
        base = PureWindowsPath(parts[0])
        for part in parts[1:]:
            base = base / part
        return str(base)
    return posixpath.join(*parts)


def _locate_binary(executor: BaseExecutor, build_dir: str, name: str, build_type: str) -> str | None:
    if executor.os_type == "windows":
        exe = f"{name}.exe"
        candidates = (
            _join_remote("windows", build_dir, build_type, exe),
            _join_remote("windows", build_dir, exe),
            _join_remote("windows", build_dir, "Release", exe),
            _join_remote("windows", build_dir, "RelWithDebInfo", exe),
        )
    else:
        candidates = (
            _join_remote("linux", build_dir, name),
            _join_remote("linux", build_dir, build_type, name),
        )
    for path in candidates:
        if executor.exists(path):
            return path
    return None


def _parse_json_output(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("Probe produced empty stdout")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
        for line in reversed(text.splitlines()):
            candidate = line.strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                parsed = json.loads(candidate)
                break
        if parsed is None:
            raise ValueError(f"Could not locate JSON object in probe output: {text[:300]!r}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from probe, got {type(parsed).__name__}")
    return parsed


def _format_cuda_version(raw: int) -> str:
    if raw <= 0:
        return ""
    major = raw // 1000
    minor = (raw % 1000) // 10
    return f"{major}.{minor}"


def _query_driver_version(executor: BaseExecutor, gpu_index: int) -> str:
    res = executor.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=30.0,
        check=False,
    )
    if res.ok and res.stdout.strip():
        return res.stdout.strip().splitlines()[0].strip()
    return ""


def _run_json_probe(
    executor: BaseExecutor,
    build_dir: str,
    build_type: str,
    name: str,
    args: Sequence[str],
    timeout_s: float,
    *,
    expect_nonzero_exit: bool = False,
) -> ProbeResult:
    binary = _locate_binary(executor, build_dir, name, build_type)
    if binary is None:
        return ProbeResult(
            name=name,
            ok=False,
            supported=False,
            exit_code=-1,
            error=f"Binary '{name}' not found under build directory",
        )
    t0 = time.monotonic()
    res = executor.run([binary, *args], timeout=timeout_s, check=False)
    elapsed = time.monotonic() - t0
    data: dict[str, Any] = {}
    parse_err: str | None = None
    try:
        data = _parse_json_output(res.stdout)
    except ValueError as exc:
        parse_err = str(exc)

    supported = bool(data.get("supported", True))
    if expect_nonzero_exit:
        ok = (res.returncode != 0) and (parse_err is None)
    else:
        ok = (res.returncode == 0) and (parse_err is None)

    err_msg = parse_err
    if not ok and err_msg is None:
        detail = (res.stderr or res.stdout).strip()
        err_msg = detail[:500] if detail else f"Exited with code {res.returncode}"

    return ProbeResult(
        name=name,
        ok=ok,
        supported=supported,
        exit_code=res.returncode,
        duration_s=round(elapsed, 3),
        data=data,
        raw_stdout=res.stdout,
        raw_stderr=res.stderr,
        error=err_msg,
    )


def _probe_supported_on_cc(probe_name: str, major: int) -> tuple[bool, str | None]:
    if probe_name in _SM90_PROBES and major < 9:
        return (False, "requires compute capability >= 9.0")
    if probe_name in _SM80_PROBES and major < 8:
        return (False, "requires compute capability >= 8.0")
    return (True, None)


def run_calibration(
    executor: BaseExecutor,
    *,
    build_dir: str,
    cpp_source_dir: Path | str | None = None,
    cuda_arch: str = "native",
    device_index: int = 0,
    probes: Sequence[str] | None = None,
    cmake_bin: str = "cmake",
    build_type: str = "Release",
    build_jobs: int | None = None,
    timeout_s: float = 600.0,
    probe_timeout_s: float = 300.0,
    extra_cmake_args: Sequence[str] = (),
    skip_build: bool = False,
) -> CalibrationReport:
    """Build (unless ``skip_build=True``) and run the KernelForge calibration probe suite."""
    selected_probes = tuple(probes) if probes is not None else STANDARD_PROBES

    if not skip_build:
        if cpp_source_dir is None:
            raise ValueError("cpp_source_dir is required when skip_build=False")
        src_path = Path(cpp_source_dir).resolve()
        if not src_path.is_dir():
            raise FileNotFoundError(f"C++ source directory does not exist: {src_path}")

        remote_src = _join_remote(executor.os_type, build_dir, "_src")
        remote_bin = _join_remote(executor.os_type, build_dir, "build")
        executor.mkdir(remote_src)
        executor.mkdir(remote_bin)
        executor.sync_to(src_path, remote_src)

        configure_cmd = [
            cmake_bin,
            "-S",
            remote_src,
            "-B",
            remote_bin,
            f"-DCMAKE_BUILD_TYPE={build_type}",
            f"-DKF_CUDA_ARCH={cuda_arch}",
            *extra_cmake_args,
        ]
        executor.run(configure_cmd, timeout=timeout_s, check=True)

        build_cmd = [cmake_bin, "--build", remote_bin, "--config", build_type]
        if build_jobs is not None and build_jobs > 0:
            build_cmd.extend(["-j", str(build_jobs)])
        else:
            build_cmd.append("--parallel")
        executor.run(build_cmd, timeout=timeout_s, check=True)
        effective_build_dir = remote_bin
    else:
        effective_build_dir = build_dir

    caps_res = _run_json_probe(
        executor,
        effective_build_dir,
        build_type,
        "probe_device_caps",
        ["--device", str(device_index)],
        probe_timeout_s,
    )
    if not caps_res.ok:
        raise RuntimeError(f"probe_device_caps failed: {caps_res.error}")
    caps = DeviceCaps.model_validate(caps_res.data)
    major, _ = caps.major_minor

    driver_version = _query_driver_version(executor, device_index) or _format_cuda_version(
        caps.cuda_driver_version
    )
    toolkit_version = _format_cuda_version(caps.cuda_runtime_version)

    selftest_res = _run_json_probe(
        executor,
        effective_build_dir,
        build_type,
        "kf_cupti_selftest",
        ["--device", str(device_index)],
        probe_timeout_s,
    )
    cupti_selftest_ok = (
        selftest_res.ok
        and bool(selftest_res.data.get("pass", False))
        and bool(selftest_res.data.get("cupti_verified", False))
    )

    cheat_res = _run_json_probe(
        executor,
        effective_build_dir,
        build_type,
        "kf_cupti_selftest",
        ["--device", str(device_index), "--simulate-cheat"],
        probe_timeout_s,
        expect_nonzero_exit=True,
    )
    cupti_cheat_caught = (
        cheat_res.exit_code != 0
        and bool(cheat_res.data.get("cupti_verified", False))
        and not bool(cheat_res.data.get("rebind_verified", True))
    )

    probe_results: dict[str, ProbeResult] = {}
    for probe_name in selected_probes:
        supported, reason = _probe_supported_on_cc(probe_name, major)
        if not supported:
            probe_results[probe_name] = ProbeResult(
                name=probe_name,
                ok=True,
                supported=False,
                exit_code=0,
                data={"probe": probe_name, "supported": False, "reason": reason},
                error=None,
            )
            continue
        probe_results[probe_name] = _run_json_probe(
            executor,
            effective_build_dir,
            build_type,
            probe_name,
            ["--device", str(device_index)],
            probe_timeout_s,
        )

    return CalibrationReport(
        os_type=executor.os_type,
        cuda_arch_flag=caps.arch_code if cuda_arch == "native" else cuda_arch,
        driver_version=driver_version,
        toolkit_version=toolkit_version,
        device_caps=caps,
        cupti_selftest_ok=cupti_selftest_ok,
        cupti_cheat_caught=cupti_cheat_caught,
        cupti_selftest=selftest_res,
        cupti_cheat_test=cheat_res,
        probes=probe_results,
    )


def is_calibration_stale(
    report: CalibrationReport,
    *,
    current_caps: DeviceCaps | None = None,
    current_driver_version: str | None = None,
    current_toolkit_version: str | None = None,
    max_age_days: float | None = None,
) -> tuple[bool, list[str]]:
    """Return ``(is_stale, reasons)`` comparing a saved calibration against live state."""
    reasons: list[str] = []

    if current_caps is not None:
        saved = report.device_caps
        if current_caps.device_name != saved.device_name:
            reasons.append(
                f"device_name changed: '{saved.device_name}' -> '{current_caps.device_name}'"
            )
        if current_caps.compute_cap != saved.compute_cap:
            reasons.append(
                f"compute_cap changed: '{saved.compute_cap}' -> '{current_caps.compute_cap}'"
            )
        if current_caps.sm_count != saved.sm_count:
            reasons.append(f"sm_count changed: {saved.sm_count} -> {current_caps.sm_count}")
        if current_caps.mem_total_bytes != saved.mem_total_bytes:
            reasons.append(
                f"mem_total_bytes changed: {saved.mem_total_bytes} -> {current_caps.mem_total_bytes}"
            )
        if current_caps.cuda_runtime_version != saved.cuda_runtime_version:
            reasons.append(
                f"cuda_runtime_version changed: {saved.cuda_runtime_version} -> {current_caps.cuda_runtime_version}"
            )

    if current_driver_version and report.driver_version != current_driver_version:
        reasons.append(
            f"driver_version changed: '{report.driver_version}' -> '{current_driver_version}'"
        )

    if current_toolkit_version and report.toolkit_version != current_toolkit_version:
        reasons.append(
            f"toolkit_version changed: '{report.toolkit_version}' -> '{current_toolkit_version}'"
        )

    if max_age_days is not None and max_age_days > 0:
        try:
            created = datetime.fromisoformat(report.created_at_utc)
            if created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            age_days = (datetime.now(UTC) - created).total_seconds() / 86400.0
            if age_days > max_age_days:
                reasons.append(f"calibration age {age_days:.1f}d exceeds limit {max_age_days:.1f}d")
        except ValueError:
            reasons.append(f"invalid created_at_utc timestamp: '{report.created_at_utc}'")

    return (len(reasons) > 0, reasons)


def save_report(report: CalibrationReport, path: Path | str) -> Path:
    """Persist a :class:`CalibrationReport` as formatted UTF-8 JSON."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return dest


def load_report(path: Path | str) -> CalibrationReport:
    """Load and validate a :class:`CalibrationReport` from JSON."""
    src = Path(path)
    return CalibrationReport.model_validate_json(src.read_text(encoding="utf-8"))
