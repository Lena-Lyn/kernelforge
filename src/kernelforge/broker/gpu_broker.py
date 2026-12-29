# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Atomic cross-process single-GPU lease broker with clock locking and service hooks."""

from __future__ import annotations

import contextlib
import logging
import os
import posixpath
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import FrameType
from typing import IO, Any

import httpx
from pydantic import BaseModel

from kernelforge.config.models import GpuBrokerSpec
from kernelforge.executors.base import BaseExecutor

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows runtime only
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX runtime only
    msvcrt = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}

DEFAULT_WDDM_ALLOWLIST: tuple[str, ...] = (
    "applicationframehost.exe",
    "crossdeviceresume.exe",
    "csrss.exe",
    "dwm.exe",
    "explorer.exe",
    "lockapp.exe",
    "logonui.exe",
    "msedgewebview2.exe",
    "nvcontainer.exe",
    "nvidia overlay.exe",
    "searchhost.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "systemsettings.exe",
    "taskmgr.exe",
    "textinputhost.exe",
    "widgets.exe",
    "widgetservice.exe",
    "winlogon.exe",
)

_GPU_QUERY_FIELDS = (
    "name,driver_version,memory.total,memory.free,memory.used,"
    "compute_cap,clocks.current.sm,clocks.current.memory,"
    "clocks.max.sm,clocks.max.memory,pstate"
)
_PROC_QUERY_FIELDS = "pid,process_name,used_memory"


class GpuBrokerError(RuntimeError):
    """Raised when the broker cannot acquire a clean GPU lease or control clocks."""


class GpuStatus(BaseModel):
    """Parsed snapshot from ``nvidia-smi --query-gpu=...``."""

    index: int
    name: str
    driver_version: str
    memory_total_mib: float
    memory_free_mib: float
    memory_used_mib: float
    compute_cap: str
    sm_clock_mhz: int | None = None
    mem_clock_mhz: int | None = None
    max_sm_clock_mhz: int | None = None
    max_mem_clock_mhz: int | None = None
    pstate: str = ""

    @property
    def free_vram_ratio(self) -> float:
        """Fraction of device VRAM currently reported free."""
        if self.memory_total_mib <= 0.0:
            return 0.0
        return self.memory_free_mib / self.memory_total_mib


class GpuProcess(BaseModel):
    """Parsed compute-process row from ``nvidia-smi --query-compute-apps=...``."""

    pid: int
    process_name: str
    used_memory_mib: float | None = None


class GpuLease(BaseModel):
    """Active lease metadata yielded by :meth:`SingleGpuBroker.lease`."""

    reason: str
    gpu_index: int
    lock_file: str
    acquired_at: float
    clocks_locked: bool = False
    locked_sm_clock_mhz: int | None = None
    locked_mem_clock_mhz: int | None = None
    service_paused: bool = False
    gpu_status: GpuStatus | None = None


def _get_thread_lock(lock_path: Path) -> threading.Lock:
    key = str(lock_path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


def _parse_float(raw: str) -> float | None:
    text = raw.strip()
    if not text or text.startswith("[") or text.lower() in {"n/a", "na", "not supported"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_int(raw: str) -> int | None:
    val = _parse_float(raw)
    return int(round(val)) if val is not None else None


def _basename_lower(proc_name: str) -> str:
    normalized = proc_name.replace("\\", "/").strip()
    return posixpath.basename(normalized).lower()


def _is_unsupported_error(text: str) -> bool:
    low = text.lower()
    return any(
        needle in low
        for needle in (
            "not supported",
            "setting memory clocks is not",
            "unsupported",
            "feature is not available",
        )
    )


def _acquire_file_lock(handle: IO[bytes]) -> None:
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return
    if msvcrt is not None:  # pragma: no cover - Windows runtime only
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)


def _release_file_lock(handle: IO[bytes]) -> None:
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return
    if msvcrt is not None:  # pragma: no cover - Windows runtime only
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


class SingleGpuBroker:
    """Serialize exclusive access to a single GPU across processes, threads, and services."""

    def __init__(
        self,
        spec: GpuBrokerSpec,
        executor: BaseExecutor,
        control_executor: BaseExecutor | None = None,
        *,
        http_client: httpx.Client | None = None,
        nvidia_smi_path: str = "nvidia-smi",
        poll_interval_s: float = 1.0,
    ) -> None:
        self.spec = spec
        self.executor = executor
        self.control_executor = control_executor or executor
        self._http_client = http_client
        self._nvidia_smi_path = nvidia_smi_path
        self._poll_interval_s = max(0.05, poll_interval_s)
        self.lock_path = (
            Path(spec.lock_file).expanduser().resolve()
            if spec.lock_file
            else Path(tempfile.gettempdir()) / f"kernelforge-gpu-{spec.gpu_index}.lock"
        )

    def _run_nvidia_smi(
        self,
        args: list[str],
        *,
        executor: BaseExecutor,
        timeout: float = 30.0,
    ) -> Any:
        cmd = [self._nvidia_smi_path, *args]
        res = executor.run(cmd, timeout=timeout, check=False)
        if (
            res.returncode != 0
            and self._nvidia_smi_path == "nvidia-smi"
            and executor.os_type == "linux"
            and (res.returncode == 127 or "not found" in res.stderr.lower())
        ):
            res = executor.run([_WSL_NVIDIA_SMI, *args], timeout=timeout, check=False)
        return res

    def query_gpu_status(self, executor: BaseExecutor | None = None) -> GpuStatus:
        """Query GPU state, VRAM utilization, and clock telemetry via ``nvidia-smi``."""
        target = executor or self.executor
        args = [
            "-i",
            str(self.spec.gpu_index),
            f"--query-gpu={_GPU_QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
        ]
        res = self._run_nvidia_smi(args, executor=target, timeout=30.0)
        if res.returncode != 0:
            raise GpuBrokerError(
                f"nvidia-smi GPU query failed on '{target.name}' "
                f"(rc={res.returncode}): {(res.stderr or res.stdout).strip()}"
            )
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if not lines:
            raise GpuBrokerError(
                f"nvidia-smi returned empty GPU status for index {self.spec.gpu_index}."
            )
        cols = [col.strip() for col in lines[0].split(",")]
        if len(cols) < 11:
            raise GpuBrokerError(
                f"Unexpected nvidia-smi GPU query output ({len(cols)} cols): {lines[0]!r}"
            )
        return GpuStatus(
            index=self.spec.gpu_index,
            name=cols[0],
            driver_version=cols[1],
            memory_total_mib=_parse_float(cols[2]) or 0.0,
            memory_free_mib=_parse_float(cols[3]) or 0.0,
            memory_used_mib=_parse_float(cols[4]) or 0.0,
            compute_cap=cols[5],
            sm_clock_mhz=_parse_int(cols[6]),
            mem_clock_mhz=_parse_int(cols[7]),
            max_sm_clock_mhz=_parse_int(cols[8]),
            max_mem_clock_mhz=_parse_int(cols[9]),
            pstate=cols[10],
        )

    def query_processes(self, executor: BaseExecutor | None = None) -> list[GpuProcess]:
        """List active compute processes reported on the brokered GPU."""
        target = executor or self.executor
        args = [
            "-i",
            str(self.spec.gpu_index),
            f"--query-compute-apps={_PROC_QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
        ]
        res = self._run_nvidia_smi(args, executor=target, timeout=30.0)
        if res.returncode != 0:
            raise GpuBrokerError(
                f"nvidia-smi process query failed on '{target.name}' "
                f"(rc={res.returncode}): {(res.stderr or res.stdout).strip()}"
            )
        processes: list[GpuProcess] = []
        for raw_line in res.stdout.splitlines():
            line = raw_line.strip()
            if not line or line.lower().startswith("no running processes"):
                continue
            cols = [col.strip() for col in line.split(",")]
            if len(cols) < 2:
                continue
            pid = _parse_int(cols[0])
            if pid is None:
                continue
            used = _parse_float(cols[2]) if len(cols) >= 3 else None
            processes.append(GpuProcess(pid=pid, process_name=cols[1], used_memory_mib=used))
        return processes

    def _is_allowed_process(self, proc: GpuProcess) -> bool:
        allowed = {entry.strip().lower() for entry in self.spec.process_allowlist if entry.strip()}
        if self.spec.allow_wddm_desktop_holders:
            allowed.update(DEFAULT_WDDM_ALLOWLIST)
        proc_full = proc.process_name.replace("\\", "/").strip().lower()
        proc_base = _basename_lower(proc.process_name)
        return proc_base in allowed or proc_full in allowed

    def _disallowed_processes(self) -> list[GpuProcess]:
        return [proc for proc in self.query_processes() if not self._is_allowed_process(proc)]

    def resolve_target_clocks(self) -> tuple[int | None, int | None]:
        """Resolve configured SM/memory clock targets (supporting ``auto_max_stable``)."""
        sm_target = self.spec.sm_clock_mhz
        mem_target = self.spec.mem_clock_mhz
        status: GpuStatus | None = None
        if sm_target == "auto_max_stable" or mem_target == "auto_max_stable":
            status = self.query_gpu_status(executor=self.control_executor)
        resolved_sm = (
            status.max_sm_clock_mhz if sm_target == "auto_max_stable" and status else sm_target
        )
        resolved_mem = (
            status.max_mem_clock_mhz if mem_target == "auto_max_stable" and status else mem_target
        )
        final_sm = resolved_sm if isinstance(resolved_sm, int) else None
        final_mem = resolved_mem if isinstance(resolved_mem, int) else None
        return final_sm, final_mem

    def lock_clocks(
        self,
        sm_clock_mhz: int | None = None,
        mem_clock_mhz: int | None = None,
    ) -> tuple[int | None, int | None]:
        """Lock SM (and optionally memory) clocks via ``control_executor``."""
        auto_sm, auto_mem = self.resolve_target_clocks()
        sm_val = sm_clock_mhz if sm_clock_mhz is not None else auto_sm
        mem_val = mem_clock_mhz if mem_clock_mhz is not None else auto_mem
        locked_sm: int | None = None
        locked_mem: int | None = None

        if sm_val is not None:
            res = self._run_nvidia_smi(
                ["-i", str(self.spec.gpu_index), "-lgc", f"{sm_val},{sm_val}"],
                executor=self.control_executor,
                timeout=30.0,
            )
            if res.returncode != 0:
                raise GpuBrokerError(
                    f"Failed to lock SM clock to {sm_val} MHz on GPU {self.spec.gpu_index} "
                    f"via '{self.control_executor.name}': {(res.stderr or res.stdout).strip()}"
                )
            locked_sm = sm_val

        if mem_val is not None:
            res = self._run_nvidia_smi(
                ["-i", str(self.spec.gpu_index), "-lmc", f"{mem_val},{mem_val}"],
                executor=self.control_executor,
                timeout=30.0,
            )
            if res.returncode == 0:
                locked_mem = mem_val
            else:
                detail = (res.stderr or res.stdout).strip()
                if _is_unsupported_error(detail):
                    logger.warning(
                        "Memory clock lock (-lmc %d) unsupported on GPU %d; keeping SM lock only.",
                        mem_val,
                        self.spec.gpu_index,
                    )
                else:
                    if locked_sm is not None:
                        self.unlock_clocks(unlock_mem=False)
                    raise GpuBrokerError(
                        f"Failed to lock memory clock to {mem_val} MHz on GPU "
                        f"{self.spec.gpu_index}: {detail}"
                    )

        return locked_sm, locked_mem

    def unlock_clocks(self, *, unlock_sm: bool = True, unlock_mem: bool = True) -> None:
        """Reset SM and/or memory clock locks on ``control_executor``."""
        if unlock_sm:
            res = self._run_nvidia_smi(
                ["-i", str(self.spec.gpu_index), "-rgc"],
                executor=self.control_executor,
                timeout=30.0,
            )
            if res.returncode != 0:
                logger.warning(
                    "Failed to reset SM clock lock (-rgc) on GPU %d: %s",
                    self.spec.gpu_index,
                    (res.stderr or res.stdout).strip(),
                )
        if unlock_mem:
            res = self._run_nvidia_smi(
                ["-i", str(self.spec.gpu_index), "-rmc"],
                executor=self.control_executor,
                timeout=30.0,
            )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout).strip()
                if not _is_unsupported_error(detail):
                    logger.warning(
                        "Failed to reset memory clock lock (-rmc) on GPU %d: %s",
                        self.spec.gpu_index,
                        detail,
                    )

    def _http_call(self, method: str, url: str, timeout: float) -> httpx.Response:
        if self._http_client is not None:
            return self._http_client.request(method, url, timeout=timeout)
        with httpx.Client(timeout=timeout) as client:
            return client.request(method, url)

    def _pause_service(self) -> None:
        hook = self.spec.service_hook
        if hook is None:
            return
        if hook.pause_http_url:
            resp = self._http_call(hook.pause_http_method, hook.pause_http_url, timeout=30.0)
            if resp.status_code >= 400:
                raise GpuBrokerError(
                    f"Service pause HTTP hook returned {resp.status_code}: {hook.pause_http_url}"
                )
        if hook.pause_cmd:
            res = self.executor.run(hook.pause_cmd, timeout=60.0, check=False)
            if res.returncode != 0:
                raise GpuBrokerError(
                    f"Service pause command failed (rc={res.returncode}): "
                    f"{(res.stderr or res.stdout).strip()}"
                )
        if hook.drain_wait_s > 0.0:
            time.sleep(hook.drain_wait_s)

    def _resume_service(self) -> None:
        hook = self.spec.service_hook
        if hook is None:
            return
        if hook.resume_cmd:
            res = self.executor.run(hook.resume_cmd, timeout=60.0, check=False)
            if res.returncode != 0:
                logger.warning(
                    "Service resume command failed (rc=%d): %s",
                    res.returncode,
                    (res.stderr or res.stdout).strip(),
                )
        if hook.resume_http_url:
            try:
                resp = self._http_call(hook.resume_http_method, hook.resume_http_url, timeout=30.0)
                if resp.status_code >= 400:
                    logger.warning(
                        "Service resume HTTP hook returned %d: %s",
                        resp.status_code,
                        hook.resume_http_url,
                    )
            except httpx.HTTPError as exc:
                logger.warning("Service resume HTTP hook failed: %s", exc)
        if hook.health_url:
            self._wait_for_health(hook.health_url, hook.health_timeout_s)

    def _wait_for_health(self, url: str, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        last_error = ""
        while time.monotonic() < deadline:
            try:
                resp = self._http_call("GET", url, timeout=min(5.0, max(1.0, deadline - time.monotonic())))
                if 200 <= resp.status_code < 300:
                    return
                last_error = f"HTTP {resp.status_code}"
            except httpx.HTTPError as exc:
                last_error = str(exc)
            time.sleep(self._poll_interval_s)
        logger.warning(
            "Service health endpoint %s did not become ready within %.1fs (last: %s).",
            url,
            timeout_s,
            last_error,
        )

    def _wait_for_vram_and_idle(self) -> GpuStatus:
        deadline = time.monotonic() + self.spec.settle_timeout_s
        last_status: GpuStatus | None = None
        last_foreign: list[GpuProcess] = []
        while True:
            last_status = self.query_gpu_status()
            last_foreign = self._disallowed_processes()
            vram_ok = last_status.free_vram_ratio >= self.spec.min_free_vram_ratio
            if vram_ok and not last_foreign:
                return last_status
            if time.monotonic() >= deadline:
                details = [
                    f"free_vram_ratio={last_status.free_vram_ratio:.3f} "
                    f"(required>={self.spec.min_free_vram_ratio:.3f}, "
                    f"{last_status.memory_free_mib:.0f}/{last_status.memory_total_mib:.0f} MiB free)"
                ]
                if last_foreign:
                    procs = ", ".join(
                        f"{p.process_name}(pid={p.pid}, mem={p.used_memory_mib})"
                        for p in last_foreign
                    )
                    details.append(f"disallowed_processes=[{procs}]")
                raise GpuBrokerError(
                    f"Timed out after {self.spec.settle_timeout_s:.1f}s waiting for GPU "
                    f"{self.spec.gpu_index} to become idle: " + "; ".join(details)
                )
            time.sleep(self._poll_interval_s)

    @contextlib.contextmanager
    def lease(self, reason: str, *, lock_clocks: bool = True) -> Iterator[GpuLease]:
        """Acquire an exclusive, signal-safe single-GPU lease."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        thread_lock = _get_thread_lock(self.lock_path)
        state: dict[str, Any] = {
            "clocks_locked": False,
            "locked_sm": None,
            "locked_mem": None,
            "service_paused": False,
            "pre_hook_ran": False,
            "cleaned": False,
        }
        prev_sigint: Any = None
        prev_sigterm: Any = None
        signals_installed = False

        def _cleanup() -> None:
            if state["cleaned"]:
                return
            state["cleaned"] = True
            if state["clocks_locked"]:
                self.unlock_clocks(
                    unlock_sm=state["locked_sm"] is not None,
                    unlock_mem=state["locked_mem"] is not None,
                )
                state["clocks_locked"] = False
            if state["service_paused"]:
                self._resume_service()
                state["service_paused"] = False
            if state["pre_hook_ran"] and self.spec.post_lease_hook:
                res = self.executor.run(self.spec.post_lease_hook, timeout=60.0, check=False)
                if res.returncode != 0:
                    logger.warning(
                        "post_lease_hook failed (rc=%d): %s",
                        res.returncode,
                        (res.stderr or res.stdout).strip(),
                    )
                state["pre_hook_ran"] = False

        def _signal_handler(signum: int, frame: FrameType | None) -> None:
            _cleanup()
            if signum == signal.SIGINT:
                raise KeyboardInterrupt("Interrupted while holding GPU lease.")
            raise SystemExit(128 + signum)

        with thread_lock, self.lock_path.open("a+b") as handle:
            _acquire_file_lock(handle)
            try:
                handle.seek(0)
                handle.truncate()
                handle.write(f"{os.getpid()} {reason}\n".encode("utf-8", errors="replace"))
                handle.flush()

                if threading.current_thread() is threading.main_thread():
                    prev_sigint = signal.getsignal(signal.SIGINT)
                    prev_sigterm = signal.getsignal(signal.SIGTERM)
                    signal.signal(signal.SIGINT, _signal_handler)
                    signal.signal(signal.SIGTERM, _signal_handler)
                    signals_installed = True

                if self.spec.pre_lease_hook:
                    res = self.executor.run(self.spec.pre_lease_hook, timeout=60.0, check=False)
                    if res.returncode != 0:
                        raise GpuBrokerError(
                            f"pre_lease_hook failed (rc={res.returncode}): "
                            f"{(res.stderr or res.stdout).strip()}"
                        )
                    state["pre_hook_ran"] = True

                if self.spec.service_hook is not None:
                    state["service_paused"] = True
                    self._pause_service()

                status = self._wait_for_vram_and_idle()

                locked_sm: int | None = None
                locked_mem: int | None = None
                if lock_clocks:
                    locked_sm, locked_mem = self.lock_clocks()
                    state["locked_sm"] = locked_sm
                    state["locked_mem"] = locked_mem
                    state["clocks_locked"] = locked_sm is not None or locked_mem is not None

                lease_obj = GpuLease(
                    reason=reason,
                    gpu_index=self.spec.gpu_index,
                    lock_file=str(self.lock_path),
                    acquired_at=time.time(),
                    clocks_locked=bool(state["clocks_locked"]),
                    locked_sm_clock_mhz=locked_sm,
                    locked_mem_clock_mhz=locked_mem,
                    service_paused=bool(state["service_paused"]),
                    gpu_status=status,
                )
                yield lease_obj
            finally:
                try:
                    _cleanup()
                finally:
                    if signals_installed:
                        signal.signal(signal.SIGINT, prev_sigint)
                        if sys.platform != "win32" or prev_sigterm is not None:
                            signal.signal(signal.SIGTERM, prev_sigterm)
                    _release_file_lock(handle)
