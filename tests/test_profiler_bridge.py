# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for GB202 metric aliasing, ncu 2026.3+ clock flags, fallback bridge, and hotspot ranking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from kernelforge.config.models import ExecutorSpec, ProfilerSpec
from kernelforge.executors.base import BaseExecutor, ExecResult, OsType
from kernelforge.profiler.bridge import (
    ProfilerBridge,
    ProfilerError,
    resolve_windows_ncu_candidates,
)
from kernelforge.profiler.metrics import (
    KernelProfileRecord,
    build_ncu_clock_args,
    parse_ncu_csv,
    resolve_dram_metrics,
    sanitize_ncu_sections,
)
from kernelforge.profiler.scanner import rank_hotspots, render_scan_markdown

_GB202_CSV = "\n".join(
    [
        "==PROF== Connected to process 123",
        '"ID","Kernel Name","Block Size","Grid Size","gpu__time_duration.sum","sm__cycles_elapsed.avg.per_second","dram__bytes_op_read.sum","dram__bytes_op_write.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","sm__warps_active.avg.pct_of_peak_sustained_active","launch__registers_per_thread","smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"',
        '"","","","" ,"usecond","cycle/nsecond","Kbyte","Kbyte","%","%","%","register/thread","ratio"',
        '"0","kernel_decode_attn","256","680","42.5","2.70","512","64","28.0","40.0","52.0","64","4.2"',
    ]
)


class ScriptedProfilerExecutor(BaseExecutor):
    """Minimal executor returning scripted ncu outputs for bridge tests."""

    def __init__(
        self,
        name: str,
        os_type: OsType,
        *,
        version: str = "NVIDIA Nsight Compute Version 2026.3.1",
        rc: int = 0,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(
            ExecutorSpec(kind="local_linux" if os_type == "linux" else "local_windows"),
            name=name,
        )
        self._os_type = os_type
        self.version = version
        self.rc = rc
        self.stdout = stdout
        self.stderr = stderr
        self.calls: list[list[str]] = []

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
        del cwd, env, timeout, check
        argv = [str(c) for c in cmd] if not isinstance(cmd, str) else cmd.split()
        self.calls.append(argv)
        if "--version" in argv:
            return ExecResult(returncode=0, stdout=self.version, stderr="", duration_s=0.01, command=" ".join(argv))
        return ExecResult(returncode=self.rc, stdout=self.stdout, stderr=self.stderr, duration_s=0.05, command=" ".join(argv))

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


def test_resolve_dram_metrics_and_ncu_2026_flags() -> None:
    assert resolve_dram_metrics("12.0") == ("dram__bytes_op_read.sum", "dram__bytes_op_write.sum")
    assert resolve_dram_metrics("sm_120a") == ("dram__bytes_op_read.sum", "dram__bytes_op_write.sum")
    assert resolve_dram_metrics("10.0") == ("dram__bytes_read.sum", "dram__bytes_write.sum")
    assert resolve_dram_metrics("9.0") == ("dram__bytes_read.sum", "dram__bytes_write.sum")

    assert build_ncu_clock_args("Version 2026.3.1", host_clocks_locked=True) == ["--clock-control", "none"]
    assert build_ncu_clock_args("Version 2026.3.1", host_clocks_locked=False) == ["--clock-control", "base"]

    sanitized = sanitize_ncu_sections(["SpeedOfLight", "PmSampling_WarpStates"], "Version 2026.3.1")
    assert "PmSampling_WarpStates" not in sanitized
    assert "PmSampling" in sanitized


def test_parse_gb202_csv_converts_units() -> None:
    records = parse_ncu_csv(_GB202_CSV, compute_cap="12.0")
    assert len(records) == 1
    rec = records[0]
    assert rec.kernel_name == "kernel_decode_attn"
    assert rec.duration_us == pytest.approx(42.5)
    assert rec.sm_clock_mhz == pytest.approx(2700.0)
    assert rec.dram_bytes_read == pytest.approx(512_000.0)
    assert rec.dram_bytes_write == pytest.approx(64_000.0)
    assert rec.warp_stall_ratios["long_scoreboard"] == pytest.approx(4.2)


def test_profiler_bridge_auto_fallback_to_windows_on_counter_error() -> None:
    wsl_exec = ScriptedProfilerExecutor(
        "wsl",
        "linux",
        rc=1,
        stderr="==ERROR== ERR_NVGPUCTRPERM - Permission denied on /dev/dxg",
    )
    win_exec = ScriptedProfilerExecutor("win_host", "windows", rc=0, stdout=_GB202_CSV)
    spec = ProfilerSpec(ncu_path="ncu", fallback_windows_executor="win_host", auto_fallback_on_counter_error=True)
    bridge = ProfilerBridge(
        spec=spec,
        primary_executor=wsl_exec,
        fallback_windows_executor=win_exec,
        host_clocks_locked=True,
        compute_cap="12.0",
    )
    out = bridge.profile_ncu(["./bench_op"], fallback_cmd=["bench_op.exe"])
    assert out.used_fallback is True
    assert out.fallback_reason is not None
    assert "ERR_NVGPUCTRPERM" in out.fallback_reason
    assert out.executor_name == "win_host"
    assert len(out.records) == 1
    win_profile_call = [c for c in win_exec.calls if "--version" not in c][0]
    assert win_profile_call[0] == "ncu.exe"
    assert "--clock-control" in win_profile_call and "none" in win_profile_call


def test_profiler_bridge_raises_without_fallback() -> None:
    wsl_exec = ScriptedProfilerExecutor("wsl", "linux", rc=1, stderr="ERR_NVGPUCTRPERM")
    spec = ProfilerSpec(ncu_path="ncu", auto_fallback_on_counter_error=False)
    bridge = ProfilerBridge(spec=spec, primary_executor=wsl_exec, compute_cap="12.0")
    with pytest.raises(ProfilerError, match="ERR_NVGPUCTRPERM"):
        bridge.profile_ncu(["./bench_op"])


def test_rank_hotspots_and_markdown_rendering() -> None:
    recs = [
        KernelProfileRecord(
            kernel_name="saturated_copy",
            duration_us=100.0,
            dram_throughput_pct=98.0,
            sm_throughput_pct=20.0,
            warp_stall_ratios={"long_scoreboard": 1.0},
        ),
        KernelProfileRecord(
            kernel_name="slow_moe_route",
            duration_us=80.0,
            dram_throughput_pct=25.0,
            sm_throughput_pct=30.0,
            local_mem_insts=12.0,
            registers_per_thread=140,
            occupancy_pct=18.0,
            warp_stall_ratios={"short_scoreboard": 3.5},
        ),
    ]
    spots = rank_hotspots(recs, top_n=5, min_headroom_pct=5.0)
    assert len(spots) == 1
    assert spots[0].kernel_name == "slow_moe_route"
    assert spots[0].dominant_stall == "short_scoreboard"
    md = render_scan_markdown(spots, {"adapter": "demo"})
    assert "slow_moe_route" in md
    assert "local-memory" in md


def test_resolve_windows_ncu_candidates_checks_bat_and_target_subdir() -> None:
    cands = resolve_windows_ncu_candidates(
        r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.1\ncu.exe"
    )
    assert cands[0].endswith(r"\ncu.exe")
    assert any(c.endswith(r"\ncu.bat") for c in cands)
    assert any(c.endswith(r"\target\windows-desktop-win7-x64\ncu.exe") for c in cands)


def test_optimize_round_prompt_includes_precheck_cmd() -> None:
    from kernelforge.judge.contract import TaskContract
    from kernelforge.workflows.optimize import _build_round_prompt

    contract = TaskContract(
        name="demo_op",
        operator="attn",
        runner="cpp_cupti",
        timing_mode="cuda_graph",
        allowed_source_paths=["src/k.cuh"],
    )
    prompt = _build_round_prompt(
        contract=contract,
        round_index=0,
        role_name="architect",
        mode="flame_chase",
        best_sha="abc123",
        best_speedup=1.0,
        measured_md="",
        profiling_skill_md="",
        ncu_stall_report="",
        recent_ledger="",
        memory_text="",
        last_feedback="",
        precheck_cmd="python3 kf_precheck.py",
    )
    assert "Fast Compile-Only Precheck" in prompt
    assert "python3 kf_precheck.py" in prompt
    assert "never runs holdouts or judge timings" in prompt
