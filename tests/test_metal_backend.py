# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Tri-Backend registry, LocalMacosExecutor, Metal templates, and MetalProfilerBridge."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from kernelforge.backends import (
    BACKEND_NAMES,
    CudaBackend,
    HardwareBackend,
    auto_detect_backend,
    get_backend,
    list_backends,
)
from kernelforge.cli import app
from kernelforge.config.loader import load_adapter, load_profile
from kernelforge.config.models import EngineAdapterSpec, ExecutorSpec, MachineProfile
from kernelforge.executors import LocalMacosExecutor, build_executor
from kernelforge.executors.base import BaseExecutor, ExecResult, OsType
from kernelforge.profiler.metal_bridge import (
    MetalProfilerBridge,
    compute_roofline_utilization,
    detect_metal_counter_status,
    parse_xctrace_export_xml,
    parse_xctrace_toc_xml,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeExecutor(BaseExecutor):
    """Minimal scripted executor for registry and profiler unit tests."""

    def __init__(
        self,
        *,
        os_type: OsType = "macos",
        name: str = "fake_exec",
        handler: Any = None,
    ) -> None:
        kind = (
            "local_macos"
            if os_type == "macos"
            else ("local_windows" if os_type == "windows" else "local_linux")
        )
        super().__init__(ExecutorSpec(kind=kind), name=name)
        self._os_type = os_type
        self._handler = handler
        self.commands: list[str] = []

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
        display = cmd if isinstance(cmd, str) else " ".join(str(p) for p in cmd)
        self.commands.append(display)
        if self._handler is not None:
            res = self._handler(cmd, display)
            return self._finalize_result(res, check)
        return self._finalize_result(
            ExecResult(returncode=127, stdout="", stderr="not found", duration_s=0.0, command=display),
            check,
        )

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        return None

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        return None

    def exists(self, path: str) -> bool:
        return False

    def read_text(self, path: str) -> str:
        return ""

    def write_text(self, path: str, content: str) -> None:
        return None

    def mkdir(self, path: str) -> None:
        return None


def test_apple_silicon_profile_and_metal_adapters_validate() -> None:
    profile = load_profile(
        REPO_ROOT / "profiles" / "examples" / "local-apple-silicon.yaml",
        resolve_adapters=True,
    )
    assert isinstance(profile, MachineProfile)
    assert profile.backend == "metal"
    assert profile.primary_executor == "local_mac"
    assert profile.executors["local_mac"].kind == "local_macos"
    assert set(profile.adapters) == {"llama-cpp-metal", "mlx-metal"}

    for key in ("llama-cpp-metal", "mlx-metal"):
        adapter = profile.adapters[key]
        assert isinstance(adapter, EngineAdapterSpec)
        assert adapter.backend == "metal"
        assert adapter.os_type == "macos"
        assert adapter.microbenches
        assert all(m.timing_mode == "metal_gpu" for m in adapter.microbenches)

    for rel in ("llama-cpp-metal.yaml", "mlx-metal.yaml"):
        loaded = load_adapter(REPO_ROOT / "adapters" / "examples" / rel)
        assert loaded.backend == "metal"
        assert loaded.os_type == "macos"
        assert loaded.allowed_source_globs


def test_local_macos_executor_roundtrip_and_env(tmp_path: Path) -> None:
    ex = build_executor(ExecutorSpec(kind="local_macos", env={"KF_MAC_TEST": "metal4"}), name="mac")
    assert isinstance(ex, LocalMacosExecutor)
    assert ex.os_type == "macos"

    nested = tmp_path / "dir" / "sub"
    ex.mkdir(str(nested))
    sample = nested / "probe.txt"
    ex.write_text(str(sample), "apple silicon")
    assert ex.exists(str(sample))
    assert ex.read_text(str(sample)) == "apple silicon"

    res = ex.run(["python3", "-c", "import os; print(os.environ['KF_MAC_TEST'])"], check=True)
    assert res.ok
    assert res.stdout.strip() == "metal4"

    missing = ex.run(["kf_nonexistent_binary_for_test"], check=False)
    assert missing.returncode == 127

    custom_path_res = ex.run(
        ["/usr/bin/env", "python3", "-c", "import os; print(os.environ['PATH'])"],
        env={"PATH": "/usr/bin:/bin"},
        check=True,
    )
    assert custom_path_res.stdout.strip() == "/usr/bin:/bin"

    # Missing cwd must still fail loudly instead of being masked as rc=127.
    with pytest.raises(FileNotFoundError):
        ex.run(["echo", "hi"], cwd=str(tmp_path / "missing_cwd"))


def test_backend_registry_and_auto_detect() -> None:
    assert BACKEND_NAMES == ("cuda", "metal", "rocm")
    available = list_backends()
    assert "cuda" in available
    assert "metal" in available
    assert "rocm" in available

    cuda = get_backend("cuda")
    metal = get_backend("metal")
    rocm = get_backend("rocm")
    assert isinstance(cuda, CudaBackend)
    assert isinstance(metal, HardwareBackend)
    assert isinstance(rocm, HardwareBackend)
    assert cuda.skill_dir_name() == "sm120-hardware"
    assert cuda.skill_dir_name({"arch_family": "sm100"}) == "sm100-hardware"
    assert metal.skill_dir_name() == "apple-metal-hardware"
    assert rocm.skill_dir_name() == "amd-rocm-hardware"

    with pytest.raises(ValueError, match="Unknown hardware backend"):
        get_backend("vulkan")

    # Auto-detect selects Metal on macOS.
    def _mac_handler(cmd: Any, display: str) -> ExecResult:
        if display == "uname -s":
            return ExecResult(returncode=0, stdout="Darwin\n", stderr="", duration_s=0.0, command=display)
        if "xcrun" in display and "metal" in display:
            return ExecResult(returncode=0, stdout="/usr/bin/metal\n", stderr="", duration_s=0.0, command=display)
        return ExecResult(returncode=127, stdout="", stderr="missing", duration_s=0.0, command=display)

    mac_exec = _FakeExecutor(os_type="macos", handler=_mac_handler)
    assert auto_detect_backend(mac_exec).kind == "metal"

    # Auto-detect selects CUDA on Linux when nvidia-smi responds.
    def _cuda_handler(cmd: Any, display: str) -> ExecResult:
        if "nvidia-smi" in display:
            return ExecResult(returncode=0, stdout="NVIDIA RTX 5090\n", stderr="", duration_s=0.0, command=display)
        return ExecResult(returncode=127, stdout="", stderr="missing", duration_s=0.0, command=display)

    linux_cuda = _FakeExecutor(os_type="linux", handler=_cuda_handler)
    assert auto_detect_backend(linux_cuda).kind == "cuda"

    # Auto-detect falls through to ROCm when CUDA is absent and rocminfo reports an AMD GPU.
    rocminfo_sample = (
        "Agent 2\n"
        "  Name: gfx942\n"
        "  Marketing Name: AMD Instinct MI300X\n"
        "  Device Type: GPU\n"
    )

    def _rocm_handler(cmd: Any, display: str) -> ExecResult:
        if display == "rocminfo":
            return ExecResult(
                returncode=0,
                stdout=rocminfo_sample,
                stderr="",
                duration_s=0.0,
                command=display,
            )
        return ExecResult(returncode=127, stdout="", stderr="missing", duration_s=0.0, command=display)

    linux_rocm = _FakeExecutor(os_type="linux", handler=_rocm_handler)
    assert auto_detect_backend(linux_rocm).kind == "rocm"

    # No backend detected raises RuntimeError loudly.
    empty_exec = _FakeExecutor(os_type="linux")
    with pytest.raises(RuntimeError, match="auto-detect"):
        auto_detect_backend(empty_exec)


def test_cuda_backend_rejects_unknown_profiler_tool() -> None:
    cuda = CudaBackend()
    fake = _FakeExecutor(os_type="linux")
    with pytest.raises(ValueError, match="Unsupported CUDA profiler tool"):
        cuda.profile(fake, ["./bench"], tool="invalid_tool")


def test_xctrace_xml_parsers_and_roofline_math() -> None:
    toc_xml = """<?xml version="1.0"?>
    <trace-toc>
      <run number="1">
        <data>
          <table schema="metal-gpu-intervals"/>
          <table schema="metal-shader-profiler-intervals"/>
          <table schema="metal-gpu-intervals"/>
        </data>
      </run>
    </trace-toc>
    """
    tables = parse_xctrace_toc_xml(toc_xml)
    assert tables == ["metal-gpu-intervals", "metal-shader-profiler-intervals"]
    assert detect_metal_counter_status("", "", tables) == ("ok", None)
    assert detect_metal_counter_status("", "", ["metal-gpu-intervals"])[0] == "partial_counters"
    assert detect_metal_counter_status("Developer Mode required", "", [])[0] == "privilege_required"
    assert detect_metal_counter_status("unknown template", "", [])[0] == "unavailable"

    export_xml = """<?xml version="1.0"?>
    <trace-query-result>
      <node>
        <schema name="metal-gpu-intervals"/>
        <data>
          <row>
            <start-time id="1" fmt="00:00.001.200"/>
            <duration id="2" fmt="125.5 us"/>
            <formatted-label id="3" fmt="q4_matvec_coalesced"/>
            <encoder id="4" fmt="ComputeEncoder0"/>
            <threadgroup-size id="5" fmt="128x1x1"/>
            <grid-size id="6" fmt="64x1x1"/>
          </row>
          <row>
            <start-time ref="1"/>
            <duration fmt="0.0745 ms"/>
            <label fmt="rmsnorm_fused"/>
            <encoder-label ref="4"/>
          </row>
        </data>
      </node>
    </trace-query-result>
    """
    rows = parse_xctrace_export_xml(export_xml, schema_name="metal-gpu-intervals")
    assert len(rows) == 2
    assert rows[0].name == "q4_matvec_coalesced"
    assert rows[0].duration_us == pytest.approx(125.5)
    assert rows[0].start_us == pytest.approx(1200.0)
    assert rows[0].encoder == "ComputeEncoder0"
    assert rows[0].threadgroup == "128x1x1"
    assert rows[0].grid == "64x1x1"
    assert rows[1].name == "rmsnorm_fused"
    assert rows[1].duration_us == pytest.approx(74.5)
    assert rows[1].encoder == "ComputeEncoder0"

    mem_roof = compute_roofline_utilization(
        bytes_transferred=34.305e6,
        flops=1.0e8,
        duration_us=100.0,
        peak_measured_gb_s=686.1,
        peak_measured_tflops=27.6,
    )
    assert mem_roof.achieved_gb_s == pytest.approx(343.05, abs=0.01)
    assert mem_roof.bw_utilization_pct == pytest.approx(50.0, abs=0.1)
    assert mem_roof.bottleneck == "memory_bound"

    comp_roof = compute_roofline_utilization(
        bytes_transferred=1.0e6,
        flops=2.0e9,
        duration_us=100.0,
        peak_measured_gb_s=686.1,
        peak_measured_tflops=27.6,
    )
    assert comp_roof.achieved_tflops == pytest.approx(20.0, abs=0.01)
    assert comp_roof.bottleneck == "compute_bound"

    zero_roof = compute_roofline_utilization(duration_us=0.0, peak_measured_gb_s=500.0)
    assert zero_roof.bottleneck == "unknown"
    assert zero_roof.peak_measured_gb_s == 500.0


def test_metal_profiler_bridge_profile_trace_mocked() -> None:
    toc_xml = """<trace-toc><run number="1"><data>
      <table schema="metal-gpu-intervals"/>
    </data></run></trace-toc>"""
    export_xml = """<trace-query-result><node><data>
      <row>
        <start-time fmt="00:00.000.100"/>
        <duration fmt="50.0 us"/>
        <formatted-label fmt="q4_matvec"/>
      </row>
    </data></node></trace-query-result>"""

    def _handler(cmd: Any, display: str) -> ExecResult:
        if "xctrace version" in display:
            return ExecResult(returncode=0, stdout="xctrace version 27.3\n", stderr="", duration_s=0.0, command=display)
        if "xctrace record" in display:
            return ExecResult(returncode=0, stdout="", stderr="", duration_s=0.1, command=display)
        if "--toc" in display:
            return ExecResult(returncode=0, stdout=toc_xml, stderr="", duration_s=0.0, command=display)
        if "--xpath" in display:
            return ExecResult(returncode=0, stdout=export_xml, stderr="", duration_s=0.0, command=display)
        return ExecResult(returncode=1, stdout="", stderr="unexpected", duration_s=0.0, command=display)

    bridge = MetalProfilerBridge()
    fake = _FakeExecutor(os_type="macos", handler=_handler)
    res = bridge.profile_trace(
        fake,
        ["./probe_metal_quant_matvec"],
        bytes_transferred=25.0e6,
        peak_measured_gb_s=686.1,
    )
    assert res.ok is True
    assert res.counter_status == "partial_counters"
    assert res.total_gpu_us == pytest.approx(50.0)
    assert len(res.dispatches) == 1
    assert res.roofline.achieved_gb_s == pytest.approx(500.0, abs=0.01)
    assert res.roofline.bw_utilization_pct == pytest.approx(72.88, abs=0.1)

    # Graceful reporting when elevated GPU counters require authorization.
    def _priv_handler(cmd: Any, display: str) -> ExecResult:
        if "xctrace version" in display:
            return ExecResult(returncode=0, stdout="xctrace version 27.3\n", stderr="", duration_s=0.0, command=display)
        if "xctrace record" in display:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr="Authorization required to collect GPU counters",
                duration_s=0.0,
                command=display,
            )
        return ExecResult(returncode=1, stdout="", stderr="", duration_s=0.0, command=display)

    priv_res = bridge.profile_trace(
        _FakeExecutor(os_type="macos", handler=_priv_handler),
        ["./bench"],
    )
    assert priv_res.ok is False
    assert priv_res.counter_status == "privilege_required"


def test_cli_doctor_and_calibrate_backend_routing(tmp_path: Path) -> None:
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(
        json.dumps(
            {
                "name": "test-rocm-routing",
                "backend": "rocm",
                "primary_executor": "loc",
                "executors": {"loc": {"kind": "local_linux", "default_cwd": str(tmp_path)}},
                "agents": {"optimizer": {"backend": "openai_compat", "base_url": "http://127.0.0.1:1/v1", "model": "test"}},
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()

    with patch("kernelforge.cli.get_backend") as mock_get:
        fake_backend = mock_get.return_value
        fake_backend.kind = "rocm"
        fake_backend.skill_dir_name.return_value = "amd-rocm-hardware"
        fake_backend.calibrate.return_value = {
            "device_caps": {"arch_family": "cdna3", "device_name": "Mock MI300X"},
            "probes": {},
        }
        result = runner.invoke(
            app,
            [
                "calibrate",
                "--profile",
                str(profile_path),
                "--backend",
                "rocm",
                "--output",
                str(tmp_path / "out.json"),
                "--json",
            ],
        )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["backend"] == "rocm"
    assert payload["arch_family"] == "cdna3"
    assert payload["device_name"] == "Mock MI300X"
    assert (tmp_path / "out.json").exists()


def _xcrun_metal_available() -> bool:
    if shutil.which("xcrun") is None:
        return False
    proc = subprocess.run(["xcrun", "-f", "metal"], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and bool(proc.stdout.strip())


@pytest.mark.skipif(not _xcrun_metal_available(), reason="xcrun -f metal unavailable on this host")
def test_live_metal_selftest_and_cheat_control() -> None:
    selftest = REPO_ROOT / "metal" / "build" / "kf_metal_selftest"
    if not selftest.is_file():
        pytest.skip("metal/build/kf_metal_selftest is not built yet")

    ok_proc = subprocess.run([str(selftest)], capture_output=True, text=True, check=False, timeout=60)
    assert ok_proc.returncode == 0, ok_proc.stderr or ok_proc.stdout
    ok_data = json.loads(ok_proc.stdout)
    assert ok_data["pass"] is True
    assert ok_data["gpu_timer_verified"] is True
    assert ok_data["rebind_verified"] is True

    cheat_proc = subprocess.run(
        [str(selftest), "--simulate-cheat"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert cheat_proc.returncode != 0
    cheat_data = json.loads(cheat_proc.stdout)
    assert cheat_data["pass"] is False
    assert cheat_data["rebind_verified"] is False
