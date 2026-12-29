# SPDX-License-Identifier: Apache-2.0
"""Pluggable agent backends and factory for KernelForge workflows."""

from __future__ import annotations

from kernelforge.agents.agy import AgyBackend
from kernelforge.agents.base import (
    AgentBackend,
    AgentTurnResult,
    extract_json_object,
    normalize_json_schema,
    normalize_usage,
    validate_structured_output,
)
from kernelforge.agents.claude import ClaudeBackend
from kernelforge.agents.codex import CodexBackend
from kernelforge.agents.mock import MockBackend, MockCall
from kernelforge.agents.openai_compat import OpenAiCompatBackend
from kernelforge.config.models import AgentRoleSpec


def build_agent_backend(spec: AgentRoleSpec, name: str = "agent") -> AgentBackend:
    """Instantiate an agent backend strictly from explicit `AgentRoleSpec` config."""
    if spec.backend == "agy":
        return AgyBackend(spec=spec, name=name)
    if spec.backend == "codex":
        return CodexBackend(spec=spec, name=name)
    if spec.backend == "claude":
        return ClaudeBackend(spec=spec, name=name)
    if spec.backend == "openai_compat":
        return OpenAiCompatBackend(spec=spec, name=name)
    if spec.backend == "mock":
        return MockBackend.from_spec(spec=spec, name=name)
    raise ValueError(f"Unsupported agent backend {spec.backend!r} for role {name!r}")


__all__ = [
    "AgentBackend",
    "AgentTurnResult",
    "AgyBackend",
    "ClaudeBackend",
    "CodexBackend",
    "MockBackend",
    "MockCall",
    "OpenAiCompatBackend",
    "build_agent_backend",
    "extract_json_object",
    "normalize_json_schema",
    "normalize_usage",
    "validate_structured_output",
]
