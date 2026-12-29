# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for SingleGpuBroker leasing, clock locking, WDDM allowlist, and cleanup guarantees."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from kernelforge.broker.gpu_broker import GpuBrokerError, SingleGpuBroker
from kernelforge.config.models import ExecutorSpec, GpuBrokerSpec, ServiceHookSpec
from kernelforge.executors.base import BaseExecutor, ExecResult, OsType


class FakeExecutor(BaseExecutor):
    """In-memory executor recording commands and returning scripted nvidia-smi outputs."""

    def __init__(
        self,
        name: str = "fake",
        os_type: OsType = "linux",
        *,
        free_mib: float = 31000.0,
        total_mib: float = 32607.0,
        processes_csv: str = "",
        lock_rc: int = 0,
        lmc_stderr: str = "",
        pause_rc: int = 0,
    ) -> None:
        super().__init__(
            ExecutorSpec(kind="local_linux" if os_type == "linux" else "local_windows"),
            name=name,
        )
        self._os_type = os_type
        self.free_mib = free_mib
        self.total_mib = total_mib
        self.processes_csv = processes_csv
        self.lock_rc = lock_rc
        self.lmc_stderr = lmc_stderr
        self.pause_rc = pause_rc
        self.commands: list[list[str] | str] = []

    @property
    def os_type(self) -> OsType:
        return self._os_type

    def run(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        check: bool = False,
    ) -> ExecResult:
        del cwd, env, timeout
        rec = cmd if isinstance(cmd, str) else [str(c) for c in cmd]
        self.commands.append(rec)
        joined = rec if isinstance(rec, str) else " ".join(rec)

        if "pause_svc" in joined:
            return ExecResult(returncode=self.pause_rc, stdout="", stderr="", duration_s=0.01, command=joined)
        if "resume_svc" in joined:
            return ExecResult(returncode=0, stdout="", stderr="", duration_s=0.01, command=joined)
        if "--query-gpu=" in joined:
            used = self.total_mib - self.free_mib
            csv_out = f"RTX Test GPU, 590.0, {self.total_mib:.0f}, {self.free_mib:.0f}, {used:.0f}, 12.0, 1800, 14000, 2910, 14001, P0\n"
            return ExecResult(returncode=0, stdout=csv_out, stderr="", duration_s=0.01, command=joined)
        if "--query-compute-apps=" in joined:
            return ExecResult(returncode=0, stdout=self.processes_csv, stderr="", duration_s=0.01, command=joined)
        if "-lgc" in joined:
            return ExecResult(returncode=self.lock_rc, stdout="", stderr="lock failed" if self.lock_rc else "", duration_s=0.01, command=joined)
        if "-lmc" in joined:
            rc = 1 if self.lmc_stderr else 0
            return ExecResult(returncode=rc, stdout="", stderr=self.lmc_stderr, duration_s=0.01, command=joined)
        if "-rgc" in joined or "-rmc" in joined:
            return ExecResult(returncode=0, stdout="", stderr="", duration_s=0.01, command=joined)
        return ExecResult(returncode=0, stdout="", stderr="", duration_s=0.01, command=joined)

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        del local_path, remote_path

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        del remote_path, local_path

    def exists(self, path: str) -> bool:
        del path
        return False

    def read_text(self, path: str) -> str:
        del path
        return ""

    def write_text(self, path: str, content: str) -> None:
        del path, content

    def mkdir(self, path: str) -> None:
        del path


def test_broker_lease_pauses_locks_via_control_executor_and_restores_on_error(tmp_path: Path) -> None:
    primary = FakeExecutor(
        name="wsl",
        os_type="linux",
        processes_csv="100, C:\\Windows\\System32\\dwm.exe, 128\n",
    )
    control = FakeExecutor(name="win_host", os_type="windows")
    spec = GpuBrokerSpec(
        gpu_index=0,
        lock_file=str(tmp_path / "gpu0.lock"),
        min_free_vram_ratio=0.85,
        sm_clock_mhz="auto_max_stable",
        allow_wddm_desktop_holders=True,
        service_hook=ServiceHookSpec(
            pause_cmd="pause_svc",
            resume_cmd="resume_svc",
            drain_wait_s=0.0,
        ),
    )
    broker = SingleGpuBroker(spec=spec, executor=primary, control_executor=control, poll_interval_s=0.05)

    with (
        pytest.raises(RuntimeError, match="boom"),
        broker.lease("unit-test", lock_clocks=True) as lease,
    ):
        assert lease.clocks_locked is True
        assert lease.locked_sm_clock_mhz == 2910
        assert lease.service_paused is True
        raise RuntimeError("boom")

    ctrl_joined = [" ".join(c) if isinstance(c, list) else c for c in control.commands]
    prim_joined = [" ".join(c) if isinstance(c, list) else c for c in primary.commands]
    assert any("-lgc 2910,2910" in c for c in ctrl_joined)
    assert any("-rgc" in c for c in ctrl_joined)
    assert "pause_svc" in prim_joined
    assert "resume_svc" in prim_joined
    assert prim_joined.index("pause_svc") < prim_joined.index("resume_svc")


def test_broker_rejects_disallowed_foreign_process_on_timeout(tmp_path: Path) -> None:
    primary = FakeExecutor(
        name="linux",
        processes_csv="999, /opt/other/rogue_compute_job, 4096\n",
    )
    spec = GpuBrokerSpec(
        gpu_index=0,
        lock_file=str(tmp_path / "gpu0.lock"),
        min_free_vram_ratio=0.5,
        allow_wddm_desktop_holders=True,
        settle_timeout_s=0.15,
    )
    broker = SingleGpuBroker(spec=spec, executor=primary, poll_interval_s=0.05)
    with (
        pytest.raises(GpuBrokerError, match="rogue_compute_job"),
        broker.lease("blocked-test", lock_clocks=False),
    ):
        pytest.fail("lease must not be yielded when foreign process remains active")


def test_broker_tolerates_unsupported_lmc_while_keeping_sm_lock(tmp_path: Path) -> None:
    primary = FakeExecutor(
        name="linux",
        lmc_stderr="Setting memory clocks is not supported for GPU 0",
    )
    spec = GpuBrokerSpec(
        gpu_index=0,
        lock_file=str(tmp_path / "gpu0.lock"),
        sm_clock_mhz=2700,
        mem_clock_mhz=14000,
    )
    broker = SingleGpuBroker(spec=spec, executor=primary, poll_interval_s=0.05)
    locked_sm, locked_mem = broker.lock_clocks()
    assert locked_sm == 2700
    assert locked_mem is None
