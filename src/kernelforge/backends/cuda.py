# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA backend wrapping existing KernelForge calibration and Nsight profiling."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kernelforge.backends.base import HardwareBackend
from kernelforge.calibration.renderer import write_measured_skill
from kernelforge.calibration.runner import CalibrationReport, run_calibration, save_report
from kernelforge.config.models import ProfilerSpec
from kernelforge.executors.base import BaseExecutor
from kernelforge.profiler.bridge import ProfilerBridge

_WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"


class CudaBackend(HardwareBackend):
    """NVIDIA CUDA / Nsight implementation of :class:`HardwareBackend`."""

    kind: str = "cuda"

    def __init__(
        self,
        profiler_spec: ProfilerSpec | None = None,
        *,
        fallback_windows_executor: BaseExecutor | None = None,
        cuda_arch: str = "native",
        device_index: int = 0,
        cpp_dir: Path | None = None,
        skills_dir: Path | None = None,
        report_path: Path | None = None,
        build_type: str = "Release",
        cmake_bin: str = "cmake",
        skip_build: bool = False,
        host_clocks_locked: bool = False,
        compute_cap: str | float | tuple[int, int] | None = None,
    ) -> None:
        self.profiler_spec = profiler_spec or ProfilerSpec()
        self.fallback_windows_executor = fallback_windows_executor
        self.cuda_arch = cuda_arch
        self.device_index = device_index
        self.cpp_dir = cpp_dir
        self.skills_dir = skills_dir
        self.report_path = report_path
        self.build_type = build_type
        self.cmake_bin = cmake_bin
        self.skip_build = skip_build
        self.host_clocks_locked = host_clocks_locked
        self.compute_cap = compute_cap

    def detect(self, executor: BaseExecutor) -> bool:
        """Return True when ``nvidia-smi`` reports at least one accessible CUDA GPU."""
        candidates = ["nvidia-smi"]
        if executor.os_type == "linux":
            candidates.append(_WSL_NVIDIA_SMI)
        for binary in candidates:
            try:
                res = executor.run(
                    [binary, "--query-gpu=name", "--format=csv,noheader"],
                    timeout=15.0,
                    check=False,
                )
            except OSError:
                continue
            if res.ok and res.stdout.strip():
                return True
        return False

    def calibrate(
        self,
        executor: BaseExecutor,
        *,
        work_dir: str,
        repo_root: Path,
    ) -> CalibrationReport:
        """Build and run C++/CUDA calibration probes via :func:`run_calibration`."""
        eff_cpp_dir = (self.cpp_dir or (repo_root / "cpp")).resolve()
        report = run_calibration(
            executor,
            build_dir=work_dir,
            cpp_source_dir=eff_cpp_dir,
            cuda_arch=self.cuda_arch,
            device_index=self.device_index,
            cmake_bin=self.cmake_bin,
            build_type=self.build_type,
            skip_build=self.skip_build,
        )
        if self.report_path is not None:
            save_report(report, self.report_path)
        if self.skills_dir is not None:
            write_measured_skill(report, self.skills_dir)
        return report

    def profile(
        self,
        executor: BaseExecutor,
        command: Sequence[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Profile ``command`` with Nsight Compute (or Nsight Systems when ``tool='nsys'``)."""
        tool = str(kwargs.pop("tool", "ncu")).lower()
        fallback_exec = kwargs.pop("fallback_windows_executor", self.fallback_windows_executor)
        spec = kwargs.pop("profiler_spec", self.profiler_spec)
        host_clocks_locked = kwargs.pop("host_clocks_locked", self.host_clocks_locked)
        compute_cap = kwargs.pop("compute_cap", self.compute_cap)

        bridge = ProfilerBridge(
            spec=spec,
            primary_executor=executor,
            fallback_windows_executor=fallback_exec,
            host_clocks_locked=host_clocks_locked,
            compute_cap=compute_cap,
        )
        if tool == "nsys":
            result = bridge.profile_nsys(command, **kwargs)
        elif tool == "ncu":
            result = bridge.profile_ncu(command, host_clocks_locked=host_clocks_locked, **kwargs)
        else:
            raise ValueError(f"Unsupported CUDA profiler tool: {tool!r} (expected 'ncu' or 'nsys')")
        return result.model_dump(mode="json")

    def skill_dir_name(self, caps: Any = None) -> str:
        """Return ``<arch_family>-hardware`` derived from ``caps``, defaulting to ``sm120-hardware``."""
        arch_family: str | None = None
        if isinstance(caps, dict):
            raw = caps.get("arch_family")
            if isinstance(raw, str) and raw.strip():
                arch_family = raw.strip()
        elif caps is not None:
            raw = getattr(caps, "arch_family", None)
            if isinstance(raw, str) and raw.strip():
                arch_family = raw.strip()
        if arch_family:
            return f"{arch_family}-hardware"
        return "sm120-hardware"
