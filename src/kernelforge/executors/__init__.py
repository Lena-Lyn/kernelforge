# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Executor exports and factory."""

from __future__ import annotations

from kernelforge.config.models import ExecutorSpec

from .base import BaseExecutor, ExecResult, ExecutorError
from .docker import DockerExecutor
from .local import LocalLinuxExecutor, LocalMacosExecutor, LocalWindowsExecutor
from .ssh import SshLinuxExecutor, SshWindowsExecutor


def build_executor(spec: ExecutorSpec, name: str = "default") -> BaseExecutor:
    """Instantiate the concrete :class:`BaseExecutor` matching ``spec.kind``."""
    match spec.kind:
        case "local_linux":
            return LocalLinuxExecutor(spec, name=name)
        case "local_windows":
            return LocalWindowsExecutor(spec, name=name)
        case "local_macos":
            return LocalMacosExecutor(spec, name=name)
        case "ssh_linux":
            return SshLinuxExecutor(spec, name=name)
        case "ssh_windows":
            return SshWindowsExecutor(spec, name=name)
        case "docker":
            return DockerExecutor(spec, name=name)
        case _:
            raise ValueError(f"Unsupported executor kind: {spec.kind!r}")


__all__ = [
    "BaseExecutor",
    "DockerExecutor",
    "ExecResult",
    "ExecutorError",
    "LocalLinuxExecutor",
    "LocalMacosExecutor",
    "LocalWindowsExecutor",
    "SshLinuxExecutor",
    "SshWindowsExecutor",
    "build_executor",
]
