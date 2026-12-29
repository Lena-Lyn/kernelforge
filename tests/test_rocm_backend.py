# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and hygiene tests for AMD ROCm / HIP backend, profiler bridge, and probes."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
import yaml

from kernelforge.backends import get_backend
from kernelforge.backends.rocm import (
    BEGIN_MARKER,
    END_MARKER,
    RocmBackend,
    classify_gfx_arch,
    lock_rocm_clocks,
    parse_amd_smi_json,
    parse_rocm_smi_json,
    parse_rocminfo,
    render_rocm_measured_markdown,
    unlock_rocm_clocks,
    write_rocm_measured_skill,
)
from kernelforge.config.models import EngineAdapterSpec, ExecutorSpec
from kernelforge.executors.base import BaseExecutor, ExecResult, OsType
from kernelforge.profiler.rocm_bridge import (
    RocmProfilerBridge,
    RocmProfilerError,
    format_counter_input_file,
    parse_rocprofv3_csv,
    parse_rocprofv3_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

_ROCMINFO_FIXTURE = """\
ROCk module is loaded
=====================
HSA System Attributes
=====================
Runtime Version:         1.14

*******
Agent 1
*******
  Name:                    AMD EPYC Example CPU
  Device Type:             CPU

*******
Agent 2
*******
  Name:                    gfx942:sramecc+:xnack-
  Marketing Name:          AMD Instinct MI300X
  Device Type:             GPU
  Compute Unit:            304
  SIMDs per CU:            4
  Wavefront Size:          64(0x40)
  Workgroup Max Size:      1024(0x400)
  Max Clock Freq. (MHz):   2100
  Cache Info:
    L1:                      32(0x20) KB
    L2:                      4096(0x1000) KB
  Pool Info:
    Pool 1
      Segment:                 GLOBAL; FLAGS: COARSE GRAINED
      Size:                    201326592(0xc000000) KB
    Pool 2
      Segment:                 GROUP
      Size:                    64(0x40) KB

*******
Agent 3
*******
  Name:                    gfx1100
  Marketing Name:          AMD Radeon RX 7900 XTX
  Device Type:             GPU
  Compute Unit:            96
  Wavefront Size:          32(0x20)
  Workgroup Max Size:      1024(0x400)
  Max Clock Freq. (MHz):   2500
  Cache Info:
    L2:                      6144(0x1800) KB
  Pool Info:
    Pool 1
      Segment:                 GLOBAL; FLAGS: COARSE GRAINED
      Size:                    25165824(0x1800000) KB
    Pool 2
      Segment:                 GROUP
      Size:                    64(0x40) KB

*******
Agent 4
*******
  Name:                    gfx1151
  Marketing Name:          AMD Ryzen AI Max Strix Halo
  Device Type:             GPU
  Compute Unit:            40
  Wavefront Size:          32(0x20)
  Workgroup Max Size:      1024(0x400)
  Max Clock Freq. (MHz):   2900
  Coherent Host Access:    TRUE
  Cache Info:
    L2:                      2048(0x800) KB
  Pool Info:
    Pool 1
      Segment:                 GLOBAL; FLAGS: COARSE GRAINED
      Size:                    100663296(0x6000000) KB
    Pool 2
      Segment:                 GROUP
      Size:                    64(0x40) KB
"""

_ROCM_SMI_JSON = json.dumps(
    {
        "card0": {
            "Card series": "AMD Instinct MI300X",
            "sclk clock speed:": "(2100Mhz)",
            "mclk clock speed:": "(1300Mhz)",
            "VRAM Total Memory (B)": "206158430208",
            "VRAM Total Used Memory (B)": "16106127360",
            "GPU use (%)": "88",
            "GPU memory use (%)": "62",
        },
        "card1": {
            "Card Series": "AMD Radeon RX 7900 XTX",
            "GFX Clock (MHz)": 2450,
            "MEM Clock (MHz)": 1250,
            "VRAM Total Memory (B)": 25769803776,
            "VRAM Total Used Memory (B)": 4294967296,
            "GPU use (%)": 41,
            "GPU memory use (%)": 19,
        },
    }
)

_AMD_SMI_JSON_DICT = json.dumps(
    {
        "gpu_data": [
            {
                "gpu": 0,
                "asic": {"market_name": "AMD Instinct MI300X"},
                "usage": {
                    "gfx_activity": {"value": 91, "unit": "%"},
                    "umc_activity": {"value": 54, "unit": "%"},
                },
                "clock": {
                    "gfx_clk": {"value": 2100, "unit": "MHz"},
                    "mem_clk": {"value": 1300, "unit": "MHz"},
                },
                "memory": {
                    "vram_total": {"value": 192, "unit": "GB"},
                    "vram_used": {"value": 14.5, "unit": "GB"},
                },
            }
        ]
    }
)

_ROCPROF_WIDE_CSV = "\n".join(
    [
        "I20261229 rocprofv3 started",
        '"Kind","Dispatch_Id","Kernel_Name","Start_Timestamp","End_Timestamp","LDS_Block_Size","Scratch_Size","VGPR_Count","Accum_VGPR_Count","SGPR_Count","Workgroup_Size_X","Workgroup_Size_Y","Workgroup_Size_Z","Grid_Size_X","Grid_Size_Y","Grid_Size_Z","VALUUtilization","SALUUtilization","MemUnitBusy","MemUnitStalled","VALUStall","LDSBankConflict","L2CacheHit","FETCH_SIZE","WRITE_SIZE","WavefrontOccupancy"',
        '"KERNEL_DISPATCH",1,"rmsnorm_f16",100000,150000,4096,0,48,0,24,256,1,1,1024,1,1,32.5,14.0,61.0,0.45,0.12,4,72.0,65536,16384,50.0',
        '"KERNEL_DISPATCH",2,"gemm_mfma_bf16",200000,320000,32768,16,144,64,48,256,1,1,2048,1,1,58.0,22.0,44.0,0.28,0.35,12,84.0,131072,32768,22.0',
    ]
)

_ROCPROF_LONG_CSV = "\n".join(
    [
        '"Dispatch_Id","Kernel_Name","Start_Timestamp","End_Timestamp","VGPR_Count","SGPR_Count","Counter_Name","Counter_Value","Counter_Unit"',
        '7,"mmvq_q4_0",1000,21000,64,32,"VALUUtilization",25.0,"%"',
        '7,"mmvq_q4_0",1000,21000,64,32,"MemUnitStalled",0.62,"ratio"',
        '7,"mmvq_q4_0",1000,21000,64,32,"FETCH_SIZE",4096,"KB"',
        '7,"mmvq_q4_0",1000,21000,64,32,"WRITE_SIZE",256,"KB"',
        '7,"mmvq_q4_0",1000,21000,64,32,"LDSBankConflict",0,"count"',
    ]
)

_ROCPROF_JSON = {
    "rocprofiler-sdk-tool": [
        {
            "buffer_records": {
                "kernel_dispatch": [
                    {
                        "dispatch_info": {
                            "dispatch_id": 11,
                            "kernel_name": "flash_attn_decode",
                            "workgroup_size": {"x": 128, "y": 1, "z": 1},
                            "grid_size": {"x": 64, "y": 8, "z": 1},
                        },
                        "start_timestamp": 500000,
                        "end_timestamp": 580000,
                        "vgpr_count": 96,
                        "accum_vgpr_count": 32,
                        "sgpr_count": 40,
                        "lds_block_size": 16384,
                        "counter_records": [
                            {"name": "VALUUtilization", "value": 41.0, "unit": "%"},
                            {"name": "MemUnitStalled", "value": 0.55, "unit": "ratio"},
                            {"name": "FETCH_SIZE", "value": 8192, "unit": "KB"},
                            {"name": "WRITE_SIZE", "value": 1024, "unit": "KB"},
                            {"name": "WavefrontOccupancy", "value": 37.5, "unit": "%"},
                        ],
                    }
                ]
            }
        }
    ]
}


class MockRocmExecutor(BaseExecutor):
    """Scripted executor simulating ROCm toolchain, probes, and rocprofv3."""

    def __init__(
        self,
        *,
        has_rocm: bool = True,
        amd_smi_ok: bool = True,
        rocprof_rc: int = 0,
        rocprof_stdout: str = "",
        rocprof_stderr: str = "",
        files: dict[str, str] | None = None,
    ) -> None:
        super().__init__(ExecutorSpec(kind="local_linux"), name="mock-rocm")
        self.has_rocm = has_rocm
        self.amd_smi_ok = amd_smi_ok
        self.rocprof_rc = rocprof_rc
        self.rocprof_stdout = rocprof_stdout
        self.rocprof_stderr = rocprof_stderr
        self.files: dict[str, str] = dict(files or {})
        self.calls: list[list[str]] = []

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
        del cwd, env, timeout
        argv = [str(c) for c in cmd] if not isinstance(cmd, str) else cmd.split()
        self.calls.append(argv)
        prog = argv[0]

        if prog == "rocminfo":
            res = ExecResult(
                returncode=0 if self.has_rocm else 127,
                stdout=_ROCMINFO_FIXTURE if self.has_rocm else "",
                stderr="" if self.has_rocm else "rocminfo not found",
                duration_s=0.01,
                command=" ".join(argv),
            )
        elif prog == "rocm_agent_enumerator":
            res = ExecResult(
                returncode=0 if self.has_rocm else 127,
                stdout="gfx000\ngfx942\n" if self.has_rocm else "",
                stderr="",
                duration_s=0.01,
                command=" ".join(argv),
            )
        elif prog == "hipcc":
            res = ExecResult(
                returncode=0 if self.has_rocm else 127,
                stdout="HIP version: 6.3.0\n" if self.has_rocm else "",
                stderr="",
                duration_s=0.01,
                command=" ".join(argv),
            )
        elif prog == "amd-smi":
            if not self.amd_smi_ok:
                res = ExecResult(
                    returncode=1,
                    stdout="",
                    stderr="amd-smi unavailable",
                    duration_s=0.01,
                    command=" ".join(argv),
                )
            elif "metric" in argv:
                res = ExecResult(
                    returncode=0,
                    stdout=_AMD_SMI_JSON_DICT,
                    stderr="",
                    duration_s=0.01,
                    command=" ".join(argv),
                )
            else:
                res = ExecResult(
                    returncode=0,
                    stdout="ok",
                    stderr="",
                    duration_s=0.01,
                    command=" ".join(argv),
                )
        elif prog == "rocm-smi":
            res = ExecResult(
                returncode=0,
                stdout=_ROCM_SMI_JSON if "--json" in argv else "ok",
                stderr="",
                duration_s=0.01,
                command=" ".join(argv),
            )
        elif prog == "rocprofv3":
            res = ExecResult(
                returncode=self.rocprof_rc,
                stdout=self.rocprof_stdout,
                stderr=self.rocprof_stderr,
                duration_s=0.05,
                command=" ".join(argv),
            )
        elif prog.endswith("probe_hip_caps"):
            payload = {
                "backend": "rocm",
                "device_index": 0,
                "device_name": "AMD Instinct MI300X",
                "gcn_arch_name": "gfx942:sramecc+:xnack-",
                "gfx_arch": "gfx942",
                "arch_family": "cdna3",
                "cu_count": 304,
                "warp_size": 64,
                "lds_per_block_bytes": 65536,
                "l2_cache_bytes": 4194304,
                "mem_bus_width_bits": 8192,
                "mem_total_bytes": 206158430208,
                "gfx_clock_mhz": 2100.0,
                "mem_clock_mhz": 1300.0,
                "peak_mem_bw_gb_s": 5324.8,
                "managed_memory": True,
                "integrated": False,
                "is_unified_memory_apu": False,
                "has_mfma": True,
                "has_wmma": False,
                "hip_runtime_version": 60342131,
                "hip_driver_version": 60342131,
            }
            res = ExecResult(
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
                duration_s=0.02,
                command=" ".join(argv),
            )
        elif prog.endswith("probe_hip_bw"):
            payload = {
                "probe": "probe_hip_bw",
                "supported": True,
                "timing_source": "hip_event",
                "max_size_mib": 512,
                "cu_count": 304,
                "is_unified_memory_apu": False,
                "peak_bw_gb_s": 4200.0,
                "large_working_set_bw_gb_s": 3900.0,
                "results": [
                    {"size_mib": 4, "op": "read", "vec_type": "float4", "median_us": 1.0, "gb_s": 4194.3},
                    {"size_mib": 512, "op": "triad", "vec_type": "uint4", "median_us": 410.0, "gb_s": 3928.5},
                ],
            }
            res = ExecResult(
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
                duration_s=0.05,
                command=" ".join(argv),
            )
        elif prog.endswith("probe_hip_mfma_wmma"):
            payload = {
                "probe": "probe_hip_mfma_wmma",
                "supported": True,
                "gcn_arch_name": "gfx942:sramecc+:xnack-",
                "timing_source": "hip_event",
                "has_mfma": True,
                "has_wmma": False,
                "results": [
                    {
                        "name": "mfma_f32_16x16x16_bf16",
                        "isa": "mfma",
                        "shape": "16x16x16",
                        "dtype": "bf16xbf16->f32",
                        "supported": True,
                        "median_us": 100.0,
                        "effective_tflops": 900.0,
                    }
                ],
            }
            res = ExecResult(
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
                duration_s=0.05,
                command=" ".join(argv),
            )
        else:
            res = ExecResult(
                returncode=0,
                stdout="",
                stderr="",
                duration_s=0.01,
                command=" ".join(argv),
            )
        return self._finalize_result(res, check)

    def sync_to(self, local_path: str | Path, remote_path: str) -> None:
        del local_path, remote_path

    def sync_from(self, remote_path: str, local_path: str | Path) -> None:
        del remote_path, local_path

    def exists(self, path: str) -> bool:
        if path in self.files:
            return True
        return any(
            path.endswith(bin_name)
            for bin_name in ("/probe_hip_caps", "/probe_hip_bw", "/probe_hip_mfma_wmma")
        )

    def read_text(self, path: str) -> str:
        return self.files[path]

    def write_text(self, path: str, content: str) -> None:
        self.files[path] = content

    def mkdir(self, path: str) -> None:
        del path


def _strip_cpp_comments_and_strings(text: str) -> str:
    """Strip C/C++ line comments, block comments, and string/char literals."""
    pattern = re.compile(
        r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.MULTILINE,
    )
    return pattern.sub("", text)


def _check_delimiters(source: str) -> list[str]:
    clean = _strip_cpp_comments_and_strings(source)
    stack: list[tuple[str, int]] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    errors: list[str] = []
    for lineno, line in enumerate(clean.splitlines(), start=1):
        for ch in line:
            if ch in "{([":
                stack.append((ch, lineno))
            elif ch in "})]":
                if not stack or stack[-1][0] != pairs[ch]:
                    errors.append(f"unmatched '{ch}' at line {lineno}")
                else:
                    stack.pop()
    for ch, lineno in stack:
        errors.append(f"unclosed '{ch}' opened at line {lineno}")
    return errors


def test_classify_gfx_arch() -> None:
    assert classify_gfx_arch("gfx942:sramecc+:xnack-") == ("cdna3", True, False, False)
    assert classify_gfx_arch("gfx950") == ("cdna4", True, False, False)
    assert classify_gfx_arch("gfx90a") == ("cdna2", True, False, False)
    assert classify_gfx_arch("gfx1100") == ("rdna3", False, True, False)
    assert classify_gfx_arch("gfx1151") == ("rdna3_5_apu", False, True, True)
    assert classify_gfx_arch("gfx1201") == ("rdna4", False, True, False)
    assert classify_gfx_arch("gfx9999") == ("rocm_generic", False, False, False)


def test_parse_rocminfo_mi300x_rdna3_strix_halo() -> None:
    devices = parse_rocminfo(_ROCMINFO_FIXTURE)
    assert len(devices) == 3

    mi300x, rx7900, strix = devices
    assert mi300x.gfx_arch == "gfx942"
    assert mi300x.arch_family == "cdna3"
    assert mi300x.cu_count == 304
    assert mi300x.warp_size == 64
    assert mi300x.has_mfma is True
    assert mi300x.has_wmma is False
    assert mi300x.is_unified_memory_apu is False
    assert mi300x.lds_per_block_bytes == 65536
    assert mi300x.l2_cache_bytes == 4096 * 1024
    assert mi300x.mem_total_bytes == 201326592 * 1024

    assert rx7900.gfx_arch == "gfx1100"
    assert rx7900.arch_family == "rdna3"
    assert rx7900.cu_count == 96
    assert rx7900.warp_size == 32
    assert rx7900.has_mfma is False
    assert rx7900.has_wmma is True
    assert rx7900.is_unified_memory_apu is False

    assert strix.gfx_arch == "gfx1151"
    assert strix.arch_family == "rdna3_5_apu"
    assert strix.cu_count == 40
    assert strix.warp_size == 32
    assert strix.has_wmma is True
    assert strix.has_mfma is False
    assert strix.is_unified_memory_apu is True


def test_parse_rocm_smi_and_amd_smi_json() -> None:
    rocm_rows = parse_rocm_smi_json(_ROCM_SMI_JSON)
    assert len(rocm_rows) == 2
    assert rocm_rows[0]["device_id"] == 0
    assert rocm_rows[0]["gfx_clock_mhz"] == pytest.approx(2100.0)
    assert rocm_rows[0]["mem_clock_mhz"] == pytest.approx(1300.0)
    assert rocm_rows[0]["vram_total_bytes"] == 206158430208
    assert rocm_rows[0]["gfx_activity_pct"] == pytest.approx(88.0)
    assert rocm_rows[1]["device_id"] == 1
    assert rocm_rows[1]["gfx_clock_mhz"] == pytest.approx(2450.0)

    amd_rows = parse_amd_smi_json(_AMD_SMI_JSON_DICT)
    assert len(amd_rows) == 1
    assert amd_rows[0]["card_name"] == "AMD Instinct MI300X"
    assert amd_rows[0]["gfx_clock_mhz"] == pytest.approx(2100.0)
    assert amd_rows[0]["mem_clock_mhz"] == pytest.approx(1300.0)
    assert amd_rows[0]["vram_total_bytes"] == 192 * (1024**3)
    assert amd_rows[0]["gfx_activity_pct"] == pytest.approx(91.0)
    assert amd_rows[0]["mem_activity_pct"] == pytest.approx(54.0)

    bare_list_rows = parse_amd_smi_json(json.dumps(json.loads(_AMD_SMI_JSON_DICT)["gpu_data"]))
    assert len(bare_list_rows) == 1
    assert bare_list_rows[0]["device_id"] == 0


def test_parse_rocprofv3_csv_wide_long_and_json() -> None:
    wide = parse_rocprofv3_csv(_ROCPROF_WIDE_CSV)
    assert len(wide) == 2
    r0, r1 = wide
    assert r0.kernel_name == "rmsnorm_f16"
    assert r0.duration_us == pytest.approx(50.0)
    assert r0.valu_utilization_pct == pytest.approx(32.5)
    assert r0.salu_utilization_pct == pytest.approx(14.0)
    assert r0.vmem_utilization_pct == pytest.approx(61.0)
    assert r0.mem_stall_ratio == pytest.approx(0.45)
    assert r0.lds_bank_conflicts == pytest.approx(4.0)
    assert r0.hbm_read_bytes == pytest.approx(65536 * 1024.0)
    assert r0.hbm_write_bytes == pytest.approx(16384 * 1024.0)
    assert r0.workgroup_size == 256
    assert r1.vgpr_count == 144
    assert r1.agpr_count == 64
    assert r1.sgpr_count == 48
    assert r1.scratch_bytes == 16

    long_recs = parse_rocprofv3_csv(_ROCPROF_LONG_CSV)
    assert len(long_recs) == 1
    lr = long_recs[0]
    assert lr.kernel_name == "mmvq_q4_0"
    assert lr.duration_us == pytest.approx(20.0)
    assert lr.valu_utilization_pct == pytest.approx(25.0)
    assert lr.mem_stall_ratio == pytest.approx(0.62)
    assert lr.hbm_read_bytes == pytest.approx(4096 * 1024.0)
    assert lr.hbm_write_bytes == pytest.approx(256 * 1024.0)

    json_recs = parse_rocprofv3_json(_ROCPROF_JSON)
    assert len(json_recs) == 1
    jr = json_recs[0]
    assert jr.kernel_name == "flash_attn_decode"
    assert jr.duration_us == pytest.approx(80.0)
    assert jr.workgroup_size == 128
    assert jr.grid_size == 512
    assert jr.vgpr_count == 96
    assert jr.agpr_count == 32
    assert jr.hbm_read_bytes == pytest.approx(8192 * 1024.0)
    assert jr.wave_occupancy_pct == pytest.approx(37.5)


def test_rocm_profiler_bridge_roofline_and_errors() -> None:
    exec_ok = MockRocmExecutor(
        files={"/tmp/prof/kf_rocprof_results.csv": _ROCPROF_WIDE_CSV}
    )
    bridge = RocmProfilerBridge(peak_bw_gb_s=4000.0)
    result = bridge.profile_rocprofv3(
        exec_ok,
        ["./bench_hip"],
        output_format="csv",
        output_dir="/tmp/prof",
    )
    assert result.report_path == "/tmp/prof/kf_rocprof_results.csv"
    assert len(result.records) == 2
    assert len(result.hotspots) == 2
    assert result.hotspots[0].kernel_name == "gemm_mfma_bf16"
    assert any("LDS bank conflict" in a for a in result.hotspots[0].recommended_actions)
    assert any("VGPR" in a for a in result.hotspots[0].recommended_actions)

    pmc_text = format_counter_input_file(["VALUUtilization", "SALUUtilization", "FETCH_SIZE", "WRITE_SIZE", "L2CacheHit"], pass_size=2)
    assert pmc_text.splitlines() == [
        "pmc: VALUUtilization SALUUtilization",
        "pmc: FETCH_SIZE WRITE_SIZE",
        "pmc: L2CacheHit",
    ]

    exec_fail = MockRocmExecutor(rocprof_rc=2, rocprof_stderr="counter unavailable")
    with pytest.raises(RocmProfilerError, match="counter unavailable"):
        bridge.profile_rocprofv3(exec_fail, ["./bench_hip"])


def test_rocm_backend_detect_calibrate_clocks_and_skill_render(tmp_path: Path) -> None:
    backend = get_backend("rocm")
    assert isinstance(backend, RocmBackend)
    assert backend.kind == "rocm"
    assert backend.skill_dir_name() == "amd-rocm-hardware"

    exec_yes = MockRocmExecutor(has_rocm=True)
    exec_no = MockRocmExecutor(has_rocm=False)
    assert backend.detect(exec_yes) is True
    assert backend.detect(exec_no) is False

    lock_res = lock_rocm_clocks(exec_yes, device_index=0, perf_level="high")
    assert lock_res["ok"] is True and lock_res["tool"] == "amd-smi"
    unlock_res = unlock_rocm_clocks(exec_yes, device_index=0)
    assert unlock_res["ok"] is True and unlock_res["tool"] == "amd-smi"

    exec_fb = MockRocmExecutor(amd_smi_ok=False)
    fb_lock = lock_rocm_clocks(exec_fb, device_index=0, perf_level="high", sclk_level=3)
    assert fb_lock["ok"] is True and fb_lock["tool"] == "rocm-smi"

    report_path = tmp_path / "rocm_report.json"
    skills_dir = tmp_path / "skills"
    cal_backend = RocmBackend(
        hip_arch="gfx942",
        skills_dir=skills_dir,
        report_path=report_path,
    )
    report = cal_backend.calibrate(exec_yes, work_dir="/tmp/kf_rocm_work", repo_root=REPO_ROOT)
    assert report.device_caps.gfx_arch == "gfx942"
    assert report.device_caps.has_mfma is True
    assert report.probes["probe_hip_bw"].ok is True
    assert report.probes["probe_hip_mfma_wmma"].ok is True
    assert len(report.telemetry) == 1
    assert report_path.is_file()

    md = render_rocm_measured_markdown(report)
    assert BEGIN_MARKER in md and END_MARKER in md
    assert "AMD Instinct MI300X" in md
    assert "4200.0" in md
    assert "900.00" in md

    skill_md = write_rocm_measured_skill(report, skills_dir)
    assert skill_md.is_file()
    original = f"# Custom Preamble\n\n{BEGIN_MARKER}\nold\n{END_MARKER}\n\n# Footer\n"
    skill_md.write_text(original, encoding="utf-8")
    write_rocm_measured_skill(report, skills_dir)
    updated = skill_md.read_text(encoding="utf-8")
    assert "# Custom Preamble" in updated
    assert "# Footer" in updated
    assert "AMD Instinct MI300X" in updated

    prof_exec = MockRocmExecutor(rocprof_stdout=_ROCPROF_WIDE_CSV)
    prof_out = cal_backend.profile(prof_exec, ["./bench_hip"], output_format="csv")
    assert len(prof_out["records"]) == 2


def test_llama_cpp_rocm_adapter_yaml_validates() -> None:
    adapter_path = REPO_ROOT / "adapters" / "examples" / "llama-cpp-rocm.yaml"
    raw = yaml.safe_load(adapter_path.read_text(encoding="utf-8"))
    spec = EngineAdapterSpec.model_validate(raw)
    assert spec.name == "llama-cpp-rocm"
    assert spec.backend == "rocm"
    assert spec.os_type == "linux"
    assert spec.arch_flag_name == "CMAKE_HIP_ARCHITECTURES"
    assert len(spec.microbenches) == 2
    assert all(m.timing_mode == "hip_graph" for m in spec.microbenches)


def test_rocm_sources_brace_balance_and_guards() -> None:
    rocm_dir = REPO_ROOT / "rocm"
    hip_files = [
        rocm_dir / "include" / "kf_hip_harness.hpp",
        rocm_dir / "probes" / "probe_hip_caps.hip",
        rocm_dir / "probes" / "probe_hip_bw.hip",
        rocm_dir / "probes" / "probe_hip_mfma_wmma.hip",
    ]
    for path in hip_files:
        text = path.read_text(encoding="utf-8")
        assert not _check_delimiters(text), f"{path.name}: {_check_delimiters(text)}"
        # Verify zero silent CPU wall-clock fallback APIs.
        assert "std::chrono" not in text, f"{path.name} must not use std::chrono wall-clock timing"
        assert "gettimeofday" not in text, f"{path.name} must not use gettimeofday"
        assert "clock_gettime" not in text, f"{path.name} must not use clock_gettime"
        # Basic preprocessor #if / #endif balance.
        depth = 0
        for line in _strip_cpp_comments_and_strings(text).splitlines():
            s = line.strip()
            if s.startswith(("#if ", "#ifdef ", "#ifndef ")):
                depth += 1
            elif s.startswith("#endif"):
                depth -= 1
                assert depth >= 0, f"{path.name}: extra #endif"
        assert depth == 0, f"{path.name}: unbalanced #if/#endif (depth={depth})"

    harness_text = (rocm_dir / "include" / "kf_hip_harness.hpp").read_text(encoding="utf-8")
    assert "rebind_verified" in harness_text
    assert "hipStreamBeginCapture" in harness_text
    assert "hipGraphLaunch" in harness_text
    assert "hipEventElapsedTime" in harness_text
    assert "rocprofiler" in harness_text

    mma_text = (rocm_dir / "probes" / "probe_hip_mfma_wmma.hip").read_text(encoding="utf-8")
    for token in ("__gfx942__", "__gfx950__", "__gfx90a__", "__gfx1151__", "__gfx1201__"):
        assert token in mma_text, f"Missing arch guard {token} in probe_hip_mfma_wmma.hip"

    cmake_text = (rocm_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "cmake_minimum_required(VERSION 3.24)" in cmake_text
    assert "LANGUAGES CXX HIP" in cmake_text
    for arch in ("gfx942", "gfx950", "gfx1100", "gfx1151", "gfx1201"):
        assert arch in cmake_text


def test_rocm_measured_skill_template_has_pending_markers() -> None:
    measured_path = REPO_ROOT / "skills" / "amd-rocm-hardware" / "reference" / "measured.md"
    text = measured_path.read_text(encoding="utf-8")
    assert BEGIN_MARKER in text and END_MARKER in text
    assert "_pending_" in text
