# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Pydantic v2 configuration models for KernelForge."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OsType = Literal["linux", "windows", "macos"]
BackendKind = Literal["auto", "cuda", "metal", "rocm"]
ExecutorKind = Literal[
    "local_linux",
    "local_windows",
    "local_macos",
    "ssh_linux",
    "ssh_windows",
    "docker",
]
AgentBackendKind = Literal["agy", "codex", "claude", "openai_compat"]
NcuPreset = Literal["roofline_and_stalls", "full", "custom"]
TimingMode = Literal["cuda_graph", "eager", "metal_gpu", "hip_graph"]
CampaignMode = Literal["iterative", "alternating", "ralph_loop", "flame_chase"]
ClockTarget = int | Literal["auto_max_stable"] | None


class ExecutorSpec(BaseModel):
    """Execution backend specification (local, SSH, or Docker)."""

    model_config = ConfigDict(extra="forbid")

    kind: ExecutorKind
    host: str | None = None
    user: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)
    identity_file: str | None = None
    ssh_options: list[str] = Field(default_factory=list)
    shell_prefix: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    docker_image: str | None = None
    docker_runtime: str | None = None
    docker_gpus: str | None = None
    docker_mounts: list[str] = Field(default_factory=list)
    default_cwd: str | None = None
    vcvars_bat: str | None = None
    connect_timeout_s: float = Field(default=15.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_kind_requirements(self) -> ExecutorSpec:
        if self.kind in ("ssh_linux", "ssh_windows") and not self.host:
            raise ValueError(f"Executor kind '{self.kind}' requires 'host' to be set.")
        if self.kind == "docker" and not self.docker_image:
            raise ValueError("Executor kind 'docker' requires 'docker_image' to be set.")
        return self


class ServiceHookSpec(BaseModel):
    """Hooks to pause and resume a resident GPU service around broker leases."""

    model_config = ConfigDict(extra="forbid")

    pause_cmd: str | None = None
    pause_http_url: str | None = None
    pause_http_method: str = "POST"
    resume_cmd: str | None = None
    resume_http_url: str | None = None
    resume_http_method: str = "POST"
    health_url: str | None = None
    health_timeout_s: float = Field(default=120.0, gt=0.0)
    drain_wait_s: float = Field(default=5.0, ge=0.0)


class GpuBrokerSpec(BaseModel):
    """Single-GPU exclusive lease and clock-control configuration."""

    model_config = ConfigDict(extra="forbid")

    gpu_index: int = Field(default=0, ge=0)
    lock_file: str = ""
    min_free_vram_ratio: float = Field(default=0.85, gt=0.0, le=1.0)
    sm_clock_mhz: ClockTarget = "auto_max_stable"
    mem_clock_mhz: ClockTarget = None
    process_allowlist: list[str] = Field(default_factory=list)
    allow_wddm_desktop_holders: bool = True
    settle_timeout_s: float = Field(default=60.0, gt=0.0)
    pre_lease_hook: str | None = None
    post_lease_hook: str | None = None
    service_hook: ServiceHookSpec | None = None

    @field_validator("sm_clock_mhz", "mem_clock_mhz")
    @classmethod
    def _validate_clock(cls, value: ClockTarget) -> ClockTarget:
        if isinstance(value, int) and value <= 0:
            raise ValueError("Clock frequency in MHz must be a positive integer.")
        return value


class ProfilerSpec(BaseModel):
    """Nsight Compute / Nsight Systems profiling configuration."""

    model_config = ConfigDict(extra="forbid")

    ncu_path: str = "ncu"
    nsys_path: str = "nsys"
    ncu_metrics_preset: NcuPreset = "roofline_and_stalls"
    custom_metrics: list[str] = Field(default_factory=list)
    fallback_windows_executor: str | None = None
    auto_fallback_on_counter_error: bool = True
    max_kernel_launches: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_custom_metrics(self) -> ProfilerSpec:
        if self.ncu_metrics_preset == "custom" and not self.custom_metrics:
            raise ValueError("ProfilerSpec with preset 'custom' requires non-empty 'custom_metrics'.")
        return self


class MicrobenchEntry(BaseModel):
    """Standalone microbenchmark binary descriptor within an engine adapter."""

    model_config = ConfigDict(extra="forbid")

    name: str
    operator: str
    binary_rel: str
    args: list[str] = Field(default_factory=list)
    parity_binary_rel: str | None = None
    parity_args: list[str] = Field(default_factory=list)
    source_globs: list[str] = Field(default_factory=list)
    timing_mode: TimingMode = "cuda_graph"


class EngineAdapterSpec(BaseModel):
    """Engine-agnostic build, microbenchmark, parity, and serving adapter."""

    model_config = ConfigDict(extra="forbid")

    name: str
    executor: str
    os_type: OsType
    backend: BackendKind = "auto"
    repo_path: str
    build_cmd: str
    bench_configure_cmd: str | None = None
    bench_build_cmd: str | None = None
    bench_build_dir: str | None = None
    serve_cmd: str | None = None
    health_url: str | None = None
    env_defaults: dict[str, str] = Field(default_factory=dict)
    feature_flag_template: str = "KF_ENABLE_{TASK}"
    arch_flag_name: str = "CMAKE_CUDA_ARCHITECTURES"
    allowed_source_globs: list[str] = Field(default_factory=list)
    microbenches: list[MicrobenchEntry] = Field(default_factory=list)
    parity_cmd: str | None = None
    ab_bench_cmd: str | None = None
    git_branch_prefix: str = "kernelforge"


class AgentRoleSpec(BaseModel):
    """Configuration for a pluggable optimization/review agent role."""

    model_config = ConfigDict(extra="forbid")

    backend: AgentBackendKind
    model: str | None = None
    effort: str | None = None
    binary_path: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_s: float = Field(default=900.0, gt=0.0)
    extra_args: list[str] = Field(default_factory=list)

    @field_validator("effort")
    @classmethod
    def _reject_effort_downgrade(cls, value: str | None) -> str | None:
        if value is not None and value.strip().lower() in {"none", "minimal", "low"}:
            raise ValueError(
                f"AgentRoleSpec.effort={value!r} is disallowed; reasoning effort must not be downgraded."
            )
        return value


class CampaignSpec(BaseModel):
    """End-to-end automated kernel optimization campaign policy."""

    model_config = ConfigDict(extra="forbid")

    name: str
    max_rounds: int = Field(default=8, ge=1)
    stall_rounds: int = Field(default=3, ge=1)
    mode: CampaignMode = "iterative"
    top_n_hotspots: int = Field(default=8, ge=1)
    min_headroom_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    max_baseline_drift_pct: float = Field(default=3.0, gt=0.0)
    require_pdl_gate: bool = True
    require_kl_gate: bool = True
    require_vram_gate: bool = True


class MachineProfile(BaseModel):
    """Top-level profile describing executors, GPU broker, profiler, agents, and adapters."""

    model_config = ConfigDict(extra="forbid")

    name: str
    backend: BackendKind = "auto"
    executors: dict[str, ExecutorSpec]
    primary_executor: str
    control_executor: str | None = None
    broker: GpuBrokerSpec = Field(default_factory=GpuBrokerSpec)
    profiler: ProfilerSpec = Field(default_factory=ProfilerSpec)
    agents: dict[str, AgentRoleSpec] = Field(default_factory=dict)
    skills_dir: str = "skills"
    memory_dir: str = "memory"
    campaigns_dir: str = "campaigns"
    adapters: dict[str, str | EngineAdapterSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_references(self) -> MachineProfile:
        if not self.executors:
            raise ValueError("MachineProfile requires at least one executor entry.")
        if self.primary_executor not in self.executors:
            raise ValueError(
                f"primary_executor '{self.primary_executor}' not found in executors: "
                f"{sorted(self.executors)}"
            )
        if self.control_executor is not None and self.control_executor not in self.executors:
            raise ValueError(
                f"control_executor '{self.control_executor}' not found in executors: "
                f"{sorted(self.executors)}"
            )
        fb = self.profiler.fallback_windows_executor
        if fb is not None and fb not in self.executors:
            raise ValueError(
                f"profiler.fallback_windows_executor '{fb}' not found in executors: "
                f"{sorted(self.executors)}"
            )
        for adapter_key, adapter in self.adapters.items():
            if isinstance(adapter, EngineAdapterSpec) and adapter.executor not in self.executors:
                raise ValueError(
                    f"Adapter '{adapter_key}' references unknown executor "
                    f"'{adapter.executor}'. Available: {sorted(self.executors)}"
                )
        return self
