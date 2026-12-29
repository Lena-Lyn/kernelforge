# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Abstract executor interface and execution result models."""

from __future__ import annotations

import shlex
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from kernelforge.config.models import ExecutorSpec, OsType


class ExecResult(BaseModel):
    """Structured result returned by every executor invocation."""

    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    command: str

    @property
    def ok(self) -> bool:
        """Return True when the command exited with status code 0."""
        return self.returncode == 0


class ExecutorError(RuntimeError):
    """Raised on failed command execution (when ``check=True``) or file-transfer errors."""

    def __init__(self, message: str, result: ExecResult | None = None) -> None:
        super().__init__(message)
        self.result = result


def format_cmd_display(cmd: str | Sequence[str]) -> str:
    """Render a shell string or argv sequence for logging and diagnostics."""
    if isinstance(cmd, str):
        return cmd
    return shlex.join(str(part) for part in cmd)


def ps_quote(value: str) -> str:
    """Quote a string safely as a single-quoted PowerShell literal."""
    return "'" + value.replace("'", "''") + "'"


def cmd_quote(value: str) -> str:
    """Quote a string for Windows cmd.exe invocation."""
    if not value or any(ch in value for ch in ' \t"^&|<>()%!'):
        return '"' + value.replace('"', '""') + '"'
    return value


def normalize_windows_scp_path(path: str) -> str:
    """Convert a Windows filesystem path into an OpenSSH-compatible slash path."""
    cleaned = path.replace("\\", "/")
    if cleaned.startswith("/") and len(cleaned) >= 3 and cleaned[2] == ":":
        return cleaned[1:]
    return cleaned


def merge_env(
    base_env: Mapping[str, str],
    override_env: Mapping[str, str] | None,
) -> dict[str, str]:
    """Merge executor-level and call-level environment variables."""
    merged = dict(base_env)
    if override_env:
        merged.update(override_env)
    return merged


class BaseExecutor(ABC):
    """Uniform command and file-transfer interface across Linux, Windows, SSH, and Docker."""

    def __init__(self, spec: ExecutorSpec, name: str = "default") -> None:
        self.spec = spec
        self._name = name

    @property
    def name(self) -> str:
        """Logical executor name from the active machine profile."""
        return self._name

    @property
    @abstractmethod
    def os_type(self) -> OsType:
        """Operating system targeted by this executor (``linux`` or ``windows``)."""
        ...

    @abstractmethod
    def run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        """Execute a command on the target environment and return :class:`ExecResult`."""
        ...

    @abstractmethod
    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        """Copy a local file or directory tree to ``remote_path`` on the target."""
        ...

    @abstractmethod
    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        """Copy a file or directory tree from ``remote_path`` to ``local_path``."""
        ...

    @abstractmethod
    def exists(self, path: str) -> bool:
        """Return True when ``path`` exists on the target filesystem."""
        ...

    @abstractmethod
    def read_text(self, path: str) -> str:
        """Read UTF-8 text contents of ``path`` from the target filesystem."""
        ...

    @abstractmethod
    def write_text(self, path: str, content: str) -> None:
        """Write UTF-8 text ``content`` to ``path`` (creating parent directories)."""
        ...

    @abstractmethod
    def mkdir(self, path: str) -> None:
        """Create directory ``path`` and any missing parent directories."""
        ...

    def _finalize_result(self, result: ExecResult, check: bool) -> ExecResult:
        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise ExecutorError(
                f"[{self.name}] command exited with {result.returncode}: {result.command}"
                + (f"\n{detail}" if detail else ""),
                result=result,
            )
        return result
