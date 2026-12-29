# SPDX-License-Identifier: Apache-2.0
"""Deterministic scripted agent backend strictly for automated tests."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kernelforge.agents.base import (
    AgentBackend,
    AgentTurnResult,
    extract_json_object,
    normalize_json_schema,
    validate_structured_output,
)
from kernelforge.config.models import AgentRoleSpec


@dataclass(frozen=True)
class MockCall:
    """Recorded metadata for a single scripted test turn."""

    index: int
    prompt: str
    cwd: Path
    add_dirs: tuple[Path, ...]
    mode: str
    json_schema: dict[str, Any] | None
    timeout_s: float | None
    allow_writes: bool


MockReply = AgentTurnResult | dict[str, Any] | str
MockHandler = Callable[[MockCall], MockReply]


class MockBackend(AgentBackend):
    """Test-only backend returning scripted replies or invoking a handler."""

    def __init__(
        self,
        replies: Sequence[MockReply] | None = None,
        *,
        handler: MockHandler | None = None,
        default_reply: MockReply | None = None,
        name: str = "scripted",
    ) -> None:
        super().__init__(name=name)
        self._replies: list[MockReply] = list(replies or [])
        self._handler = handler
        self._default_reply = default_reply
        self.calls: list[MockCall] = []

    @classmethod
    def from_spec(cls, spec: AgentRoleSpec, name: str = "scripted") -> MockBackend:
        return cls(
            default_reply=AgentTurnResult(text="scripted test response", status="SUCCESS", exit_code=0),
            name=name or spec.model or "scripted",
        )

    def push(self, reply: MockReply) -> None:
        """Append a reply to the deterministic FIFO queue."""
        self._replies.append(reply)

    def run_turn(
        self,
        prompt: str,
        cwd: Path,
        add_dirs: Sequence[Path] | None = None,
        mode: str = "auto",
        json_schema: dict[str, Any] | type[BaseModel] | str | None = None,
        timeout_s: float | None = None,
        allow_writes: bool = True,
    ) -> AgentTurnResult:
        t0 = time.monotonic()
        schema_dict, _, model_cls = normalize_json_schema(json_schema)
        call = MockCall(
            index=len(self.calls),
            prompt=prompt,
            cwd=cwd,
            add_dirs=tuple(add_dirs or ()),
            mode=mode if allow_writes else "plan",
            json_schema=schema_dict,
            timeout_s=timeout_s,
            allow_writes=allow_writes,
        )
        self.calls.append(call)

        if self._handler is not None:
            raw_reply = self._handler(call)
        elif self._replies:
            raw_reply = self._replies.pop(0)
        elif self._default_reply is not None:
            raw_reply = self._default_reply
        else:
            raise RuntimeError(
                f"Scripted test backend {self.name!r} exhausted replies on call #{call.index}"
            )

        elapsed = time.monotonic() - t0
        if isinstance(raw_reply, AgentTurnResult):
            result = raw_reply.model_copy(deep=True)
            if result.duration_s == 0.0:
                result.duration_s = elapsed
            if result.conversation_id is None:
                result.conversation_id = f"test-{self.name}-{call.index}"
        elif isinstance(raw_reply, dict):
            result = AgentTurnResult(
                text=json.dumps(raw_reply),
                structured_output=raw_reply,
                conversation_id=f"test-{self.name}-{call.index}",
                status="SUCCESS",
                usage={"input_tokens": len(prompt.split()), "output_tokens": 16, "thinking_tokens": 8},
                duration_s=elapsed,
                exit_code=0,
            )
        else:
            text = str(raw_reply)
            parsed = extract_json_object(text) if schema_dict is not None else None
            result = AgentTurnResult(
                text=text,
                structured_output=parsed,
                conversation_id=f"test-{self.name}-{call.index}",
                status="SUCCESS",
                usage={"input_tokens": len(prompt.split()), "output_tokens": len(text.split()), "thinking_tokens": 8},
                duration_s=elapsed,
                exit_code=0,
            )

        if result.ok and (schema_dict is not None or model_cls is not None):
            candidate = result.structured_output
            if candidate is None:
                candidate = extract_json_object(result.text)
            validated, err = validate_structured_output(candidate, schema_dict, model_cls)
            if err is not None:
                result.status = "SCHEMA_ERROR"
                result.structured_output = None
                result.raw_stderr = (result.raw_stderr + "\n" if result.raw_stderr else "") + err
            else:
                result.structured_output = validated

        return result
