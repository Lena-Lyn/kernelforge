# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Docker container executor with GPU lease passthrough and bind-mount resolution."""

from __future__ import annotations

import posixpath
import shlex
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from kernelforge.config.models import ExecutorSpec, OsType

from .base import BaseExecutor, ExecResult, ExecutorError, format_cmd_display, merge_env


def _parse_mount(spec_entry: str) -> tuple[Path, str]:
    """Parse ``host_path:container_path[:options]`` bind-mount entries."""
    parts = spec_entry.split(":")
    if len(parts) < 2:
        raise ExecutorError(f"Invalid docker mount specification: {spec_entry!r}")
    # Preserve Windows drive letter host paths such as C:\src:/work:rw.
    if len(parts[0]) == 1 and parts[0].isalpha() and len(parts) >= 3:
        host_str = f"{parts[0]}:{parts[1]}"
        container_str = parts[2]
    else:
        host_str = parts[0]
        container_str = parts[1]
    return Path(host_str), posixpath.normpath(container_str)


def _decode_stream(raw: str | bytes | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


class DockerExecutor(BaseExecutor):
    """Run commands inside a GPU-enabled Docker container using configured bind mounts."""

    def __init__(self, spec: ExecutorSpec, name: str = "docker") -> None:
        super().__init__(spec, name=name)
        if not spec.docker_image:
            raise ExecutorError(f"[{name}] DockerExecutor requires 'docker_image'.")
        self._mounts: list[tuple[Path, str]] = [
            _parse_mount(entry) for entry in spec.docker_mounts
        ]

    @property
    def os_type(self) -> OsType:
        return "linux"

    def _resolve_host_path(self, container_path: str) -> Path | None:
        norm = posixpath.normpath(container_path)
        best_match: tuple[int, Path, str] | None = None
        for host_root, container_root in self._mounts:
            if norm == container_root or norm.startswith(container_root.rstrip("/") + "/"):
                score = len(container_root)
                if best_match is None or score > best_match[0]:
                    best_match = (score, host_root, container_root)
        if best_match is None:
            return None
        _, host_root, container_root = best_match
        rel = posixpath.relpath(norm, container_root)
        return host_root if rel == "." else host_root / rel

    def _build_docker_run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None,
        env: Mapping[str, str] | None,
        interactive: bool = False,
    ) -> list[str]:
        argv = ["docker", "run", "--rm"]
        if interactive:
            argv.append("-i")
        if self.spec.docker_runtime:
            argv.extend(["--runtime", self.spec.docker_runtime])
        if self.spec.docker_gpus:
            argv.extend(["--gpus", self.spec.docker_gpus])
        for mount in self.spec.docker_mounts:
            argv.extend(["-v", mount])
        merged = merge_env(self.spec.env, env)
        for key, value in merged.items():
            argv.extend(["-e", f"{key}={value}"])
        work_dir = cwd if cwd is not None else self.spec.default_cwd
        if work_dir:
            argv.extend(["-w", work_dir])
        argv.append(str(self.spec.docker_image))
        raw_cmd = cmd if isinstance(cmd, str) else shlex.join(str(p) for p in cmd)
        if self.spec.shell_prefix:
            prefix = shlex.join(str(p) for p in self.spec.shell_prefix)
            raw_cmd = f"{prefix} {raw_cmd}"
        argv.extend(["sh", "-lc", raw_cmd])
        return argv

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
        argv = self._build_docker_run(cmd, cwd=cwd, env=env)
        start = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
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
                    + f"\nDocker command timed out after {timeout:.1f}s."
                ).strip(),
                duration_s=time.monotonic() - start,
                command=display_cmd,
            )
        return self._finalize_result(result, check)

    def _require_host_path(self, container_path: str, operation: str) -> Path:
        host_path = self._resolve_host_path(container_path)
        if host_path is None:
            raise ExecutorError(
                f"[{self.name}] {operation} requires '{container_path}' to reside "
                "inside a configured docker_mounts bind mount."
            )
        return host_path

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        src = Path(local_path)
        if not src.exists():
            raise ExecutorError(f"[{self.name}] local source does not exist: {src}")
        host_dst = self._require_host_path(remote_path, "sync_to")
        if src.is_dir():
            shutil.copytree(src, host_dst, dirs_exist_ok=True)
        else:
            host_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, host_dst)

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        host_src = self._require_host_path(remote_path, "sync_from")
        if not host_src.exists():
            raise ExecutorError(f"[{self.name}] remote source does not exist: {remote_path}")
        dst = Path(local_path)
        if host_src.is_dir():
            shutil.copytree(host_src, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(host_src, dst)

    def exists(self, path: str) -> bool:
        host_path = self._resolve_host_path(path)
        if host_path is not None:
            return host_path.exists()
        res = self.run(f"test -e {shlex.quote(path)}", timeout=60.0)
        return res.returncode == 0

    def read_text(self, path: str) -> str:
        host_path = self._resolve_host_path(path)
        if host_path is not None:
            return host_path.read_text(encoding="utf-8")
        res = self.run(f"cat -- {shlex.quote(path)}", timeout=60.0, check=True)
        return res.stdout

    def write_text(self, path: str, content: str) -> None:
        host_path = self._require_host_path(path, "write_text")
        host_path.parent.mkdir(parents=True, exist_ok=True)
        host_path.write_text(content, encoding="utf-8")

    def mkdir(self, path: str) -> None:
        host_path = self._require_host_path(path, "mkdir")
        host_path.mkdir(parents=True, exist_ok=True)
