# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Local Linux, macOS, and Windows executor implementations."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from kernelforge.config.models import ExecutorSpec, OsType

from .base import (
    BaseExecutor,
    ExecResult,
    ExecutorError,
    cmd_quote,
    format_cmd_display,
    merge_env,
)


def _copy_entry(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Source path does not exist: {src}")
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _decode_timeout_stream(raw: str | bytes | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


class LocalLinuxExecutor(BaseExecutor):
    """Execute commands and file operations directly on the local POSIX host."""

    def __init__(self, spec: ExecutorSpec, name: str = "local_linux") -> None:
        super().__init__(spec, name=name)

    @property
    def os_type(self) -> OsType:
        return "linux"

    def run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        work_dir = cwd if cwd is not None else self.spec.default_cwd
        full_env = dict(os.environ)
        full_env.update(merge_env(self.spec.env, env))
        display_cmd = format_cmd_display(cmd)

        argv: str | list[str]
        use_shell = False
        if self.spec.shell_prefix:
            raw_cmd = cmd if isinstance(cmd, str) else shlex.join(str(p) for p in cmd)
            prefix = [str(p) for p in self.spec.shell_prefix]
            if len(prefix) == 1:
                argv = f"{prefix[0]} {raw_cmd}"
                use_shell = True
            else:
                argv = [*prefix, raw_cmd]
        elif isinstance(cmd, str):
            argv = cmd
            use_shell = True
        else:
            argv = [str(p) for p in cmd]

        start = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                shell=use_shell,
                cwd=work_dir,
                env=full_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            result = ExecResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        except FileNotFoundError as exc:
            if work_dir is not None and not Path(work_dir).exists():
                raise
            result = ExecResult(
                returncode=127,
                stdout="",
                stderr=str(exc),
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        except subprocess.TimeoutExpired as exc:
            result = ExecResult(
                returncode=124,
                stdout=_decode_timeout_stream(exc.stdout),
                stderr=(
                    _decode_timeout_stream(exc.stderr)
                    + f"\nCommand timed out after {timeout:.1f}s."
                ).strip(),
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        return self._finalize_result(result, check)

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        try:
            _copy_entry(Path(local_path), Path(remote_path))
        except OSError as exc:
            raise ExecutorError(
                f"[{self.name}] failed to copy {local_path} -> {remote_path}: {exc}"
            ) from exc

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        try:
            _copy_entry(Path(remote_path), Path(local_path))
        except OSError as exc:
            raise ExecutorError(
                f"[{self.name}] failed to copy {remote_path} -> {local_path}: {exc}"
            ) from exc

    def exists(self, path: str) -> bool:
        return Path(path).exists()

    def read_text(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8")

    def write_text(self, path: str, content: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def mkdir(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)


def _macos_effective_env(
    spec_env: Mapping[str, str],
    call_env: Mapping[str, str] | None,
) -> dict[str, str]:
    """Merge macOS tool paths into ``PATH`` without clobbering explicit user overrides."""
    merged = merge_env(spec_env, call_env)
    if "PATH" in merged:
        return merged
    path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    for candidate in ("/opt/homebrew/bin", "/usr/local/bin"):
        if candidate not in path_parts and Path(candidate).is_dir():
            path_parts.append(candidate)
    if path_parts:
        merged["PATH"] = os.pathsep.join(path_parts)
    return merged


class LocalMacosExecutor(LocalLinuxExecutor):
    """Execute commands and file operations directly on a local macOS host."""

    def __init__(self, spec: ExecutorSpec, name: str = "local_macos") -> None:
        super().__init__(spec, name=name)

    @property
    def os_type(self) -> OsType:
        return "macos"

    def run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        effective_env = _macos_effective_env(self.spec.env, env)
        return super().run(cmd, cwd=cwd, env=effective_env, timeout=timeout, check=check)


class LocalWindowsExecutor(BaseExecutor):
    """Execute commands directly on a local Windows host with optional MSVC ``vcvars`` setup."""

    def __init__(self, spec: ExecutorSpec, name: str = "local_windows") -> None:
        super().__init__(spec, name=name)

    @property
    def os_type(self) -> OsType:
        return "windows"

    def run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        work_dir = cwd if cwd is not None else self.spec.default_cwd
        full_env = dict(os.environ)
        full_env.update(merge_env(self.spec.env, env))
        display_cmd = format_cmd_display(cmd)
        cmd_line = cmd if isinstance(cmd, str) else subprocess.list2cmdline([str(p) for p in cmd])

        temp_bat: Path | None = None
        if self.spec.vcvars_bat:
            fd, bat_name = tempfile.mkstemp(prefix="kf_vcvars_", suffix=".cmd")
            os.close(fd)
            temp_bat = Path(bat_name)
            bat_body = (
                "@echo off\r\n"
                f"call {cmd_quote(self.spec.vcvars_bat)} >nul || exit /b %ERRORLEVEL%\r\n"
                f"{cmd_line}\r\n"
                "exit /b %ERRORLEVEL%\r\n"
            )
            temp_bat.write_text(bat_body, encoding="utf-8")
            argv: str | list[str] = ["cmd.exe", "/d", "/c", str(temp_bat)]
            use_shell = False
        elif self.spec.shell_prefix:
            prefix = [str(p) for p in self.spec.shell_prefix]
            argv = [*prefix, cmd_line]
            use_shell = False
        elif isinstance(cmd, str):
            argv = cmd
            use_shell = True
        else:
            argv = [str(p) for p in cmd]
            use_shell = False

        start = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                shell=use_shell,
                cwd=work_dir,
                env=full_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            result = ExecResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        except FileNotFoundError as exc:
            if work_dir is not None and not Path(work_dir).exists():
                raise
            result = ExecResult(
                returncode=127,
                stdout="",
                stderr=str(exc),
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        except subprocess.TimeoutExpired as exc:
            result = ExecResult(
                returncode=124,
                stdout=_decode_timeout_stream(exc.stdout),
                stderr=(
                    _decode_timeout_stream(exc.stderr)
                    + f"\nCommand timed out after {timeout:.1f}s."
                ).strip(),
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        finally:
            if temp_bat is not None and temp_bat.exists():
                temp_bat.unlink(missing_ok=True)
        return self._finalize_result(result, check)

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        try:
            _copy_entry(Path(local_path), Path(remote_path))
        except OSError as exc:
            raise ExecutorError(
                f"[{self.name}] failed to copy {local_path} -> {remote_path}: {exc}"
            ) from exc

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        try:
            _copy_entry(Path(remote_path), Path(local_path))
        except OSError as exc:
            raise ExecutorError(
                f"[{self.name}] failed to copy {remote_path} -> {local_path}: {exc}"
            ) from exc

    def exists(self, path: str) -> bool:
        return Path(path).exists()

    def read_text(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8")

    def write_text(self, path: str, content: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def mkdir(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
