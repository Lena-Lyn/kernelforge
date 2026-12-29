# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""SSH executors for remote Linux/WSL2 and Windows hosts."""

from __future__ import annotations

import base64
import os
import posixpath
import shlex
import shutil
import subprocess
import sys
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
    normalize_windows_scp_path,
    ps_quote,
)


def _ssh_target(spec: ExecutorSpec) -> str:
    if not spec.host:
        raise ExecutorError("SSH executor requires 'host' to be configured.")
    return f"{spec.user}@{spec.host}" if spec.user else spec.host


def _ssh_transport_opts(spec: ExecutorSpec, *, control_master: bool) -> list[str]:
    opts = [
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={max(1, int(round(spec.connect_timeout_s)))}",
    ]
    if control_master and sys.platform != "win32":
        has_custom_ctrl = any("controlpath" in opt.lower() for opt in spec.ssh_options)
        if not has_custom_ctrl:
            ctrl_dir = Path("/tmp") / f"kf-{os.getuid()}"
            if len(str(ctrl_dir)) > 32:
                ctrl_dir = Path(tempfile.gettempdir()) / "kf"
            ctrl_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            ctrl_path = str(ctrl_dir / "%C")
            opts.extend([
                "-o",
                "ControlMaster=auto",
                "-o",
                "ControlPersist=60s",
                "-o",
                f"ControlPath={ctrl_path}",
            ])
    if spec.identity_file:
        opts.extend(["-i", spec.identity_file])
    opts.extend(spec.ssh_options)
    return opts


def _build_ssh_argv(spec: ExecutorSpec, remote_cmd: str) -> list[str]:
    argv = ["ssh", *_ssh_transport_opts(spec, control_master=True)]
    if spec.port is not None:
        argv.extend(["-p", str(spec.port)])
    argv.append(_ssh_target(spec))
    argv.append(remote_cmd)
    return argv


def _build_scp_argv(spec: ExecutorSpec, src: str, dst: str, *, recursive: bool = True) -> list[str]:
    argv = ["scp", "-q", *_ssh_transport_opts(spec, control_master=False)]
    if recursive:
        argv.append("-r")
    if spec.port is not None:
        argv.extend(["-P", str(spec.port)])
    argv.extend([src, dst])
    return argv


def _decode_stream(raw: str | bytes | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


class SshLinuxExecutor(BaseExecutor):
    """Execute commands and sync files on a remote Linux/WSL2 host over SSH."""

    def __init__(self, spec: ExecutorSpec, name: str = "ssh_linux") -> None:
        super().__init__(spec, name=name)

    @property
    def os_type(self) -> OsType:
        return "linux"

    def _wrap_remote_shell(
        self,
        cmd: str | Sequence[str],
        cwd: str | None,
        env: Mapping[str, str] | None,
    ) -> str:
        raw_cmd = cmd if isinstance(cmd, str) else shlex.join(str(p) for p in cmd)
        parts: list[str] = []
        merged = merge_env(self.spec.env, env)
        for key, value in merged.items():
            parts.append(f"export {key}={shlex.quote(value)}")
        work_dir = cwd if cwd is not None else self.spec.default_cwd
        if work_dir:
            parts.append(f"cd -- {shlex.quote(work_dir)}")
        if self.spec.shell_prefix:
            prefix = shlex.join(str(p) for p in self.spec.shell_prefix)
            parts.append(f"{prefix} {raw_cmd}")
        else:
            parts.append(raw_cmd)
        return " && ".join(parts)

    def _run_ssh_raw(
        self,
        remote_cmd: str,
        *,
        display_cmd: str,
        stdin_text: str | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        argv = _build_ssh_argv(self.spec, remote_cmd)
        start = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                input=stdin_text,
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
        except subprocess.TimeoutExpired as exc:
            result = ExecResult(
                returncode=124,
                stdout=_decode_stream(exc.stdout),
                stderr=(
                    _decode_stream(exc.stderr)
                    + f"\nSSH command timed out after {timeout:.1f}s."
                ).strip(),
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        return self._finalize_result(result, check)

    def run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        display_cmd = format_cmd_display(cmd)
        wrapped = self._wrap_remote_shell(cmd, cwd, env)
        return self._run_ssh_raw(
            f"sh -c {shlex.quote(wrapped)}",
            display_cmd=display_cmd,
            timeout=timeout,
            check=check,
        )

    def _rsync_transport(self) -> str:
        ssh_parts = ["ssh", *_ssh_transport_opts(self.spec, control_master=True)]
        if self.spec.port is not None:
            ssh_parts.extend(["-p", str(self.spec.port)])
        return shlex.join(ssh_parts)

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        src = Path(local_path)
        if not src.exists():
            raise ExecutorError(f"[{self.name}] local source does not exist: {src}")
        target = _ssh_target(self.spec)
        parent = remote_path if src.is_dir() else posixpath.dirname(remote_path)
        if parent:
            self.mkdir(parent)

        if src.is_dir() and shutil.which("rsync"):
            rsync_cmd = [
                "rsync",
                "-az",
                "-e",
                self._rsync_transport(),
                f"{src}/",
                f"{target}:{remote_path.rstrip('/')}/",
            ]
            proc = subprocess.run(
                rsync_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode == 0:
                return
            if proc.returncode not in (12, 127):
                raise ExecutorError(
                    f"[{self.name}] rsync to {remote_path} failed: {proc.stderr.strip()}"
                )

        if src.is_dir():
            scp_src = f"{src}/."
            scp_dst = f"{target}:{remote_path}"
        else:
            scp_src = str(src)
            scp_dst = f"{target}:{remote_path}"
        argv = _build_scp_argv(self.spec, scp_src, scp_dst, recursive=src.is_dir())
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise ExecutorError(
                f"[{self.name}] scp {src} -> {remote_path} failed: {proc.stderr.strip()}"
            )

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        dst = Path(local_path)
        target = _ssh_target(self.spec)
        check_dir = self._run_ssh_raw(
            f"test -d {shlex.quote(remote_path)}",
            display_cmd=f"test -d {remote_path}",
            timeout=self.spec.connect_timeout_s + 10.0,
        )
        is_dir = check_dir.returncode == 0
        if is_dir:
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)

        if is_dir and shutil.which("rsync"):
            rsync_cmd = [
                "rsync",
                "-az",
                "-e",
                self._rsync_transport(),
                f"{target}:{remote_path.rstrip('/')}/",
                f"{dst}/",
            ]
            proc = subprocess.run(
                rsync_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode == 0:
                return
            if proc.returncode not in (12, 127):
                raise ExecutorError(
                    f"[{self.name}] rsync from {remote_path} failed: {proc.stderr.strip()}"
                )

        scp_src = f"{target}:{remote_path.rstrip('/')}/." if is_dir else f"{target}:{remote_path}"
        argv = _build_scp_argv(self.spec, scp_src, str(dst), recursive=is_dir)
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise ExecutorError(
                f"[{self.name}] scp {remote_path} -> {dst} failed: {proc.stderr.strip()}"
            )

    def exists(self, path: str) -> bool:
        res = self._run_ssh_raw(
            f"test -e {shlex.quote(path)}",
            display_cmd=f"test -e {path}",
            timeout=self.spec.connect_timeout_s + 15.0,
        )
        return res.returncode == 0

    def read_text(self, path: str) -> str:
        res = self._run_ssh_raw(
            f"cat -- {shlex.quote(path)}",
            display_cmd=f"cat -- {path}",
            timeout=self.spec.connect_timeout_s + 60.0,
            check=True,
        )
        return res.stdout

    def write_text(self, path: str, content: str) -> None:
        parent = posixpath.dirname(path)
        prefix = f"mkdir -p -- {shlex.quote(parent)} && " if parent else ""
        self._run_ssh_raw(
            f"{prefix}cat > {shlex.quote(path)}",
            display_cmd=f"write_text {path}",
            stdin_text=content,
            timeout=self.spec.connect_timeout_s + 60.0,
            check=True,
        )

    def mkdir(self, path: str) -> None:
        self._run_ssh_raw(
            f"mkdir -p -- {shlex.quote(path)}",
            display_cmd=f"mkdir -p {path}",
            timeout=self.spec.connect_timeout_s + 30.0,
            check=True,
        )


class SshWindowsExecutor(BaseExecutor):
    """Execute commands on a remote Windows host via encoded or piped PowerShell.

    When the base64-encoded UTF-16LE script fits within 6500 characters,
    ``_run_powershell`` invokes ``powershell -NoProfile -NonInteractive
    -EncodedCommand <b64>``; larger scripts fall back to piping the script via
    ``powershell -NoProfile -NonInteractive -Command -`` on stdin (terminated
    by ``\\n\\n``). Explicit UTF-8 encoding setup and exit-code propagation
    eliminate Windows OpenSSH command-line quoting bugs.
    """

    def __init__(self, spec: ExecutorSpec, name: str = "ssh_windows") -> None:
        super().__init__(spec, name=name)

    @property
    def os_type(self) -> OsType:
        return "windows"

    def _run_powershell(
        self,
        body_lines: list[str],
        *,
        display_cmd: str,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        # Keep the try/catch block free of blank lines so PowerShell -Command -
        # parses the entire block as a single execution unit across PS 5.1 and 7+.
        script_lines = [
            "[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)",
            "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)",
            "$OutputEncoding = [System.Text.UTF8Encoding]::new($false)",
            "$ProgressPreference = 'SilentlyContinue'",
            "$ErrorActionPreference = 'Stop'",
            "$kfExit = 0",
            "$global:LASTEXITCODE = 0",
            "try {",
            *[f"  {line}" for line in body_lines if line.strip()],
            "} catch {",
            "  [Console]::Error.WriteLine($_.Exception.Message)",
            "  if ($kfExit -eq 0) { $kfExit = 1 }",
            "}",
            "exit $kfExit",
        ]
        script = "\n".join(script_lines) + "\n"
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        if len(encoded) <= 6500:
            argv = _build_ssh_argv(
                self.spec,
                f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}",
            )
            stdin_payload: str | None = None
        else:
            argv = _build_ssh_argv(
                self.spec,
                "powershell -NoProfile -NonInteractive -Command -",
            )
            stdin_payload = script + "\n\n"
        start = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                input=stdin_payload,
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
        except subprocess.TimeoutExpired as exc:
            result = ExecResult(
                returncode=124,
                stdout=_decode_stream(exc.stdout),
                stderr=(
                    _decode_stream(exc.stderr)
                    + f"\nSSH Windows command timed out after {timeout:.1f}s."
                ).strip(),
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        return self._finalize_result(result, check)

    def run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        display_cmd = format_cmd_display(cmd)
        work_dir = cwd if cwd is not None else self.spec.default_cwd
        merged = merge_env(self.spec.env, env)
        body: list[str] = []
        for key, value in merged.items():
            body.append(f"$env:{key} = {ps_quote(value)}")
        if work_dir:
            body.append(f"Set-Location -LiteralPath {ps_quote(work_dir)}")

        if self.spec.vcvars_bat:
            raw_line = (
                cmd
                if isinstance(cmd, str)
                else " ".join(cmd_quote(str(part)) for part in cmd)
            )
            bat_content = (
                "@echo off\r\n"
                f"call {cmd_quote(self.spec.vcvars_bat)} >nul || exit /b %ERRORLEVEL%\r\n"
                f"{raw_line}\r\n"
                "exit /b %ERRORLEVEL%\r\n"
            )
            bat_b64 = base64.b64encode(bat_content.encode("utf-8")).decode("ascii")
            body.extend([
                "$kfBat = Join-Path ([System.IO.Path]::GetTempPath()) ('kf_vc_' + [guid]::NewGuid().ToString('N') + '.cmd')",
                f"[System.IO.File]::WriteAllBytes($kfBat, [System.Convert]::FromBase64String({ps_quote(bat_b64)}))",
                "$ErrorActionPreference = 'Continue'",
                "try {",
                "  & cmd.exe /d /c $kfBat",
                "  $kfExit = $LASTEXITCODE",
                "} finally {",
                "  Remove-Item -LiteralPath $kfBat -Force -ErrorAction SilentlyContinue",
                "}",
            ])
        elif isinstance(cmd, str):
            if self.spec.shell_prefix:
                prefix = " ".join(ps_quote(str(part)) for part in self.spec.shell_prefix)
                cmd_expr = f"& {prefix} {ps_quote(cmd)}"
            else:
                cmd_b64 = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
                body.append(
                    f"$kfUserCmd = [System.Text.Encoding]::UTF8.GetString("
                    f"[System.Convert]::FromBase64String({ps_quote(cmd_b64)}))"
                )
                cmd_expr = "Invoke-Expression $kfUserCmd"
            body.extend([
                "$ErrorActionPreference = 'Continue'",
                cmd_expr,
                "if (-not $?) { if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) { $kfExit = $LASTEXITCODE } else { $kfExit = 1 } }",
                "elseif ($null -ne $LASTEXITCODE) { $kfExit = $LASTEXITCODE }",
            ])
        else:
            argv_tokens = [*self.spec.shell_prefix, *[str(part) for part in cmd]]
            exe = ps_quote(argv_tokens[0])
            args = " ".join(ps_quote(arg) for arg in argv_tokens[1:])
            body.extend([
                "$ErrorActionPreference = 'Continue'",
                f"& {exe} {args}".rstrip(),
                "if ($null -ne $LASTEXITCODE) { $kfExit = $LASTEXITCODE } elseif (-not $?) { $kfExit = 1 }",
            ])

        return self._run_powershell(
            body,
            display_cmd=display_cmd,
            timeout=timeout,
            check=check,
        )

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        src = Path(local_path)
        if not src.exists():
            raise ExecutorError(f"[{self.name}] local source does not exist: {src}")
        target = _ssh_target(self.spec)
        norm_remote = normalize_windows_scp_path(remote_path)
        if src.is_dir():
            self.mkdir(remote_path)
            scp_src = f"{src}/."
            scp_dst = f"{target}:{norm_remote}"
        else:
            parent = posixpath.dirname(norm_remote)
            if parent and parent != "/":
                self.mkdir(parent.replace("/", "\\"))
            scp_src = str(src)
            scp_dst = f"{target}:{norm_remote}"
        argv = _build_scp_argv(self.spec, scp_src, scp_dst, recursive=src.is_dir())
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise ExecutorError(
                f"[{self.name}] scp {src} -> {remote_path} failed: {proc.stderr.strip()}"
            )

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        dst = Path(local_path)
        target = _ssh_target(self.spec)
        norm_remote = normalize_windows_scp_path(remote_path)
        is_dir_res = self._run_powershell(
            [
                f"if (Test-Path -LiteralPath {ps_quote(remote_path)} -PathType Container) {{ $kfExit = 0 }} else {{ $kfExit = 1 }}",
            ],
            display_cmd=f"Test-Path Container {remote_path}",
            timeout=self.spec.connect_timeout_s + 15.0,
        )
        is_dir = is_dir_res.returncode == 0
        if is_dir:
            dst.mkdir(parents=True, exist_ok=True)
            scp_src = f"{target}:{norm_remote.rstrip('/')}/."
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            scp_src = f"{target}:{norm_remote}"
        argv = _build_scp_argv(self.spec, scp_src, str(dst), recursive=is_dir)
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise ExecutorError(
                f"[{self.name}] scp {remote_path} -> {dst} failed: {proc.stderr.strip()}"
            )

    def exists(self, path: str) -> bool:
        res = self._run_powershell(
            [
                f"if (Test-Path -LiteralPath {ps_quote(path)}) {{ $kfExit = 0 }} else {{ $kfExit = 1 }}",
            ],
            display_cmd=f"Test-Path {path}",
            timeout=self.spec.connect_timeout_s + 15.0,
        )
        return res.returncode == 0

    def read_text(self, path: str) -> str:
        res = self._run_powershell(
            [
                f"$kfBytes = [System.IO.File]::ReadAllBytes({ps_quote(path)})",
                "[Console]::Out.Write([System.Convert]::ToBase64String($kfBytes))",
            ],
            display_cmd=f"read_text {path}",
            timeout=self.spec.connect_timeout_s + 60.0,
            check=True,
        )
        payload = "".join(res.stdout.split())
        if not payload:
            return ""
        return base64.b64decode(payload.encode("ascii")).decode("utf-8")

    def write_text(self, path: str, content: str) -> None:
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        self._run_powershell(
            [
                f"$kfPath = {ps_quote(path)}",
                "$kfParent = [System.IO.Path]::GetDirectoryName($kfPath)",
                "if ($kfParent) { [System.IO.Directory]::CreateDirectory($kfParent) | Out-Null }",
                f"$kfData = [System.Convert]::FromBase64String({ps_quote(encoded)})",
                "[System.IO.File]::WriteAllBytes($kfPath, $kfData)",
            ],
            display_cmd=f"write_text {path}",
            timeout=self.spec.connect_timeout_s + 60.0,
            check=True,
        )

    def mkdir(self, path: str) -> None:
        self._run_powershell(
            [
                f"[System.IO.Directory]::CreateDirectory({ps_quote(path)}) | Out-Null",
            ],
            display_cmd=f"mkdir {path}",
            timeout=self.spec.connect_timeout_s + 30.0,
            check=True,
        )
