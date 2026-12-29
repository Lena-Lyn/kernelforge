# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Abstract hardware backend contract for CUDA, Apple Metal, and AMD ROCm/HIP."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kernelforge.executors.base import BaseExecutor


class HardwareBackend(ABC):
    """Uniform backend interface for device detection, calibration, profiling, and skills."""

    kind: str = ""

    @abstractmethod
    def detect(self, executor: BaseExecutor) -> bool:
        """Return True when this backend's hardware/toolchain is reachable on ``executor``."""

    @abstractmethod
    def calibrate(
        self,
        executor: BaseExecutor,
        *,
        work_dir: str,
        repo_root: Path,
    ) -> Any:
        """Compile and execute backend calibration probes, returning a structured report."""

    @abstractmethod
    def profile(
        self,
        executor: BaseExecutor,
        command: Sequence[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run the backend profiler against ``command`` and return structured results."""

    @abstractmethod
    def skill_dir_name(self, caps: Any = None) -> str:
        """Return the skill directory name under ``skills/`` matching ``caps``."""
