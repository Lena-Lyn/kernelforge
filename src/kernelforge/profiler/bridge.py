# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Nsight Compute counter diagnostics and 2026.3+ CLI semantics adapted from
# NVlabs/kda (Apache-2.0): upstream/kda/skills/kernel-profiling/reference/ncu.md

"""Cross-OS Nsight Compute / Nsight Systems bridge with Windows native fallback."""

from __future__ import annotations

import logging
import posixpath
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field

from kernelforge.config.models import ProfilerSpec
from kernelforge.executors.base import BaseExecutor

from .metrics import (
    KernelProfileRecord,
    build_ncu_clock_args,
    build_ncu_metric_list,
    parse_ncu_csv,
    parse_nsys_stats_csv,
    sanitize_ncu_sections,
)

logger = logging.getLogger(__name__)

_COUNTER_ERROR_PATTERNS: tuple[tuple[str, str], ...] = (
    ("err_nvgpuctrperm", "ERR_NVGPUCTRPERM: performance counter permission denied"),
    ("rmprofilingadminonly", "RmProfilingAdminOnly restricts performance counter access"),
    ("restrictprofiling", "NVreg_RestrictProfilingToAdminUsers restricts counter access"),
    ("permission denied", "Permission denied accessing GPU performance counters"),
    ("unable to access performance counters", "Unable to access hardware performance counters"),
    ("failed to initialize perf", "Failed to initialize hardware performance counter library"),
    ("hardware performance counters", "Hardware performance counters unavailable"),
    ("counter not supported", "Requested performance counter unsupported on device/virtual GPU"),
    ("not supported under wsl", "Performance counter collection unsupported under WSL2"),
    ("not supported on this device", "Profiling counters unsupported on this device"),
    ("/dev/dxg", "WSL2 /dev/dxg paravirtualized GPU interface rejected counter access"),
    ("no counters", "No hardware performance counters available"),
)


class ProfilerError(RuntimeError):
    """Raised when profiling fails and no valid fallback executor succeeds."""


class ProfileResult(BaseModel):
    """Result returned by :meth:`ProfilerBridge.profile_ncu` or ``profile_nsys``."""

    records: list[KernelProfileRecord] = Field(default_factory=list)
    raw_output: str = ""
    command: str = ""
    executor_name: str = ""
    used_fallback: bool = False
    fallback_reason: str | None = None
    ncu_version: str | None = None
    clock_args: list[str] = Field(default_factory=list)
    report_path: str | None = None


def is_counter_error_output(stderr: str, stdout: str) -> str | None:
    """Return a concise reason string if profiler output indicates counter denial/unavailability."""
    combined = f"{stderr}\n{stdout}".lower()
    for needle, label in _COUNTER_ERROR_PATTERNS:
        if needle in combined:
            return label
    return None


def _resolve_tool_path(configured: str, executor: BaseExecutor, default_win: str) -> str:
    if executor.os_type != "windows":
        return configured
    low = configured.strip().lower()
    base = posixpath.basename(configured.replace("\\", "/")).lower()
    if low == default_win.removesuffix(".exe"):
        return default_win
    if configured.startswith("/") and base in {
        default_win.removesuffix(".exe"),
        default_win,
    }:
        return default_win
    return configured


def resolve_windows_ncu_candidates(configured: str) -> list[str]:
    """Return ordered Windows Nsight Compute binary candidates (exe/bat/target)."""
    cleaned = configured.strip().strip('"')
    candidates: list[str] = []

    def _add(item: str) -> None:
        if item and item not in candidates:
            candidates.append(item)

    _add(cleaned)
    low = cleaned.lower()
    if low.endswith(r"\ncu.exe"):
        base_dir = cleaned[: -len(r"\ncu.exe")]
        _add(rf"{base_dir}\ncu.bat")
        _add(rf"{base_dir}\target\windows-desktop-win7-x64\ncu.exe")
    elif low.endswith(r"\ncu.bat"):
        base_dir = cleaned[: -len(r"\ncu.bat")]
        _add(rf"{base_dir}\target\windows-desktop-win7-x64\ncu.exe")
        _add(rf"{base_dir}\ncu.exe")
    return candidates


class ProfilerBridge:
    """Run ``ncu`` / ``nsys`` with transparent WSL2->Windows counter-error fallback."""

    def __init__(
        self,
        spec: ProfilerSpec,
        primary_executor: BaseExecutor,
        *,
        fallback_windows_executor: BaseExecutor | None = None,
        host_clocks_locked: bool = False,
        compute_cap: str | float | tuple[int, int] | None = None,
    ) -> None:
        self.spec = spec
        self.primary_executor = primary_executor
        self.fallback_windows_executor = fallback_windows_executor
        self.host_clocks_locked = host_clocks_locked
        self.compute_cap = compute_cap
        self._version_cache: dict[str, str | None] = {}
        self._tool_cache: dict[str, str] = {}

    def _pick_ncu_tool(self, executor: BaseExecutor) -> str:
        if executor.name in self._tool_cache:
            return self._tool_cache[executor.name]
        tool = _resolve_tool_path(self.spec.ncu_path, executor, "ncu.exe")
        if executor.os_type == "windows":
            candidates = resolve_windows_ncu_candidates(tool)
            for cand in candidates:
                if cand != "ncu.exe" and executor.exists(cand):
                    self._tool_cache[executor.name] = cand
                    return cand
            # If the configured path was bare `ncu.exe` (or missing), try PATH then standard layout.
            if tool.lower() == "ncu.exe" and executor.exists(r"C:\Program Files\NVIDIA Corporation"):
                probe = executor.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        "$p = Get-ChildItem -Path 'C:\\Program Files\\NVIDIA Corporation' "
                        "-Filter 'ncu.exe' -Recurse -ErrorAction SilentlyContinue "
                        "| Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName; "
                        "if (-not $p) { $p = Get-ChildItem -Path 'C:\\Program Files\\NVIDIA Corporation' "
                        "-Filter 'ncu.bat' -Recurse -ErrorAction SilentlyContinue "
                        "| Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName }; "
                        "if ($p) { [Console]::Out.Write($p) }",
                    ],
                    timeout=15.0,
                    check=False,
                )
                found = probe.stdout.strip().splitlines()
                if probe.returncode == 0 and found and found[-1].strip():
                    self._tool_cache[executor.name] = found[-1].strip()
                    return self._tool_cache[executor.name]
        self._tool_cache[executor.name] = tool
        return tool

    def detect_ncu_version(self, executor: BaseExecutor | None = None) -> str | None:
        """Query and cache ``ncu --version`` on the requested executor."""
        target = executor or self.primary_executor
        if target.name in self._version_cache:
            return self._version_cache[target.name]
        tool = self._pick_ncu_tool(target)
        res = target.run([tool, "--version"], timeout=20.0, check=False)
        version_str = (res.stdout or res.stderr).strip() if res.returncode == 0 else None
        self._version_cache[target.name] = version_str or None
        return self._version_cache[target.name]

    def build_ncu_command(
        self,
        target_cmd: Sequence[str],
        *,
        executor: BaseExecutor,
        kernel_filter: str | None = None,
        skip_launches: int = 0,
        max_launches: int | None = None,
        sections: Sequence[str] | None = None,
        host_clocks_locked: bool | None = None,
        report_path: str | None = None,
        ncu_version: str | None = None,
    ) -> tuple[list[str], list[str]]:
        """Construct the ``ncu`` argv vector and the selected ``--clock-control`` flags."""
        tool = self._pick_ncu_tool(executor)
        locked = self.host_clocks_locked if host_clocks_locked is None else host_clocks_locked
        clock_args = build_ncu_clock_args(ncu_version, locked)
        cmd = [tool, "--csv", "--page", "raw", *clock_args]

        if report_path:
            cmd.extend(["-f", "-o", report_path])
        if kernel_filter:
            cmd.extend(["-k", f"regex:{kernel_filter}"])
        if skip_launches > 0:
            cmd.extend(["-s", str(skip_launches)])
        launches = self.spec.max_kernel_launches if max_launches is None else max_launches
        if launches > 0:
            cmd.extend(["-c", str(launches)])

        if sections:
            for sec in sanitize_ncu_sections(sections, ncu_version):
                cmd.extend(["--section", sec])
        elif self.spec.ncu_metrics_preset == "full":
            cmd.extend(["--set", "full"])
        else:
            metrics = build_ncu_metric_list(
                self.spec.ncu_metrics_preset,
                compute_cap=self.compute_cap,
                custom_metrics=self.spec.custom_metrics,
            )
            if metrics:
                cmd.extend(["--metrics", ",".join(metrics)])

        cmd.extend(str(part) for part in target_cmd)
        return cmd, clock_args

    def _empty_counters_reason(
        self,
        records: list[KernelProfileRecord],
        sections: Sequence[str] | None,
    ) -> str | None:
        if not records or sections:
            return None
        if self.spec.ncu_metrics_preset == "custom":
            return None
        all_missing = all(
            rec.sm_throughput_pct is None
            and rec.dram_throughput_pct is None
            and not rec.warp_stall_ratios
            for rec in records
        )
        if all_missing:
            return "ncu returned kernel rows with all throughput and stall counters missing/N/A"
        return None

    def profile_ncu(
        self,
        target_cmd: Sequence[str],
        *,
        kernel_filter: str | None = None,
        skip_launches: int = 0,
        max_launches: int | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        sections: Sequence[str] | None = None,
        fallback_cmd: Sequence[str] | None = None,
        fallback_cwd: str | None = None,
        fallback_env: Mapping[str, str] | None = None,
        host_clocks_locked: bool | None = None,
        timeout: float = 600.0,
        report_path: str | None = None,
    ) -> ProfileResult:
        """Profile ``target_cmd`` via ``ncu``, falling back to native Windows ``ncu.exe`` if needed."""
        primary_version = self.detect_ncu_version(self.primary_executor)
        cmd, clock_args = self.build_ncu_command(
            target_cmd,
            executor=self.primary_executor,
            kernel_filter=kernel_filter,
            skip_launches=skip_launches,
            max_launches=max_launches,
            sections=sections,
            host_clocks_locked=host_clocks_locked,
            report_path=report_path,
            ncu_version=primary_version,
        )
        res = self.primary_executor.run(cmd, cwd=cwd, env=env, timeout=timeout, check=False)
        records = parse_ncu_csv(res.stdout, compute_cap=self.compute_cap)

        reason = is_counter_error_output(res.stderr, res.stdout)
        if reason is None and res.returncode == 0:
            reason = self._empty_counters_reason(records, sections)

        if reason is not None:
            can_fallback = (
                self.spec.auto_fallback_on_counter_error
                and self.fallback_windows_executor is not None
            )
            if can_fallback and self.fallback_windows_executor is not None:
                logger.warning(
                    "Primary ncu profiling on '%s' hit counter error (%s); "
                    "routing to fallback executor '%s'.",
                    self.primary_executor.name,
                    reason,
                    self.fallback_windows_executor.name,
                )
                fb_exec = self.fallback_windows_executor
                fb_version = self.detect_ncu_version(fb_exec)
                fb_target = list(fallback_cmd) if fallback_cmd is not None else list(target_cmd)
                fb_cmd, fb_clock_args = self.build_ncu_command(
                    fb_target,
                    executor=fb_exec,
                    kernel_filter=kernel_filter,
                    skip_launches=skip_launches,
                    max_launches=max_launches,
                    sections=sections,
                    host_clocks_locked=host_clocks_locked,
                    report_path=None,
                    ncu_version=fb_version,
                )
                fb_res = fb_exec.run(
                    fb_cmd,
                    cwd=fallback_cwd,
                    env=fallback_env,
                    timeout=timeout,
                    check=False,
                )
                if fb_res.returncode != 0:
                    raise ProfilerError(
                        f"Primary ncu failed ({reason}) and Windows fallback "
                        f"'{fb_exec.name}' also failed (rc={fb_res.returncode}): "
                        f"{(fb_res.stderr or fb_res.stdout).strip()}"
                    )
                fb_records = parse_ncu_csv(fb_res.stdout, compute_cap=self.compute_cap)
                return ProfileResult(
                    records=fb_records,
                    raw_output=fb_res.stdout,
                    command=fb_res.command,
                    executor_name=fb_exec.name,
                    used_fallback=True,
                    fallback_reason=reason,
                    ncu_version=fb_version,
                    clock_args=fb_clock_args,
                    report_path=None,
                )
            raise ProfilerError(
                f"ncu counter collection failed on '{self.primary_executor.name}': {reason}. "
                "Enable GPU performance counter permissions (driver/admin setting) or "
                "configure profiler.fallback_windows_executor."
            )

        if res.returncode != 0:
            raise ProfilerError(
                f"ncu failed on '{self.primary_executor.name}' (rc={res.returncode}): "
                f"{(res.stderr or res.stdout).strip()}"
            )

        return ProfileResult(
            records=records,
            raw_output=res.stdout,
            command=res.command,
            executor_name=self.primary_executor.name,
            used_fallback=False,
            fallback_reason=None,
            ncu_version=primary_version,
            clock_args=clock_args,
            report_path=report_path,
        )

    def profile_nsys(
        self,
        target_cmd: Sequence[str],
        *,
        output_prefix: str = "kf_nsys",
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        fallback_cmd: Sequence[str] | None = None,
        fallback_cwd: str | None = None,
        fallback_env: Mapping[str, str] | None = None,
        timeout: float = 600.0,
    ) -> ProfileResult:
        """Capture an Nsight Systems timeline and parse ``cuda_gpu_kern_sum`` stats."""
        tool = _resolve_tool_path(self.spec.nsys_path, self.primary_executor, "nsys.exe")
        cmd = [
            tool,
            "profile",
            "-o",
            output_prefix,
            "--force-overwrite=true",
            "--stats=true",
            "--trace=cuda,nvtx",
            "--format",
            "csv",
            *[str(part) for part in target_cmd],
        ]
        res = self.primary_executor.run(cmd, cwd=cwd, env=env, timeout=timeout, check=False)
        reason = is_counter_error_output(res.stderr, res.stdout)
        if reason is not None:
            can_fallback = (
                self.spec.auto_fallback_on_counter_error
                and self.fallback_windows_executor is not None
            )
            if can_fallback and self.fallback_windows_executor is not None:
                fb_exec = self.fallback_windows_executor
                fb_tool = _resolve_tool_path(self.spec.nsys_path, fb_exec, "nsys.exe")
                fb_target = list(fallback_cmd) if fallback_cmd is not None else list(target_cmd)
                fb_cmd = [
                    fb_tool,
                    "profile",
                    "-o",
                    output_prefix,
                    "--force-overwrite=true",
                    "--stats=true",
                    "--trace=cuda,nvtx",
                    "--format",
                    "csv",
                    *[str(part) for part in fb_target],
                ]
                fb_res = fb_exec.run(
                    fb_cmd,
                    cwd=fallback_cwd,
                    env=fallback_env,
                    timeout=timeout,
                    check=False,
                )
                if fb_res.returncode != 0:
                    raise ProfilerError(
                        f"Primary nsys failed ({reason}) and fallback '{fb_exec.name}' failed "
                        f"(rc={fb_res.returncode}): {(fb_res.stderr or fb_res.stdout).strip()}"
                    )
                return ProfileResult(
                    records=parse_nsys_stats_csv(fb_res.stdout),
                    raw_output=fb_res.stdout,
                    command=fb_res.command,
                    executor_name=fb_exec.name,
                    used_fallback=True,
                    fallback_reason=reason,
                    report_path=f"{output_prefix}.nsys-rep",
                )
            raise ProfilerError(f"nsys failed on '{self.primary_executor.name}': {reason}")

        if res.returncode != 0:
            raise ProfilerError(
                f"nsys failed on '{self.primary_executor.name}' (rc={res.returncode}): "
                f"{(res.stderr or res.stdout).strip()}"
            )

        return ProfileResult(
            records=parse_nsys_stats_csv(res.stdout),
            raw_output=res.stdout,
            command=res.command,
            executor_name=self.primary_executor.name,
            used_fallback=False,
            fallback_reason=None,
            report_path=f"{output_prefix}.nsys-rep",
        )
