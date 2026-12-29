# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible HTTP chat completions backend via httpx."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from kernelforge.agents.base import (
    AgentBackend,
    AgentTurnResult,
    extract_json_object,
    normalize_json_schema,
    normalize_usage,
    validate_structured_output,
)
from kernelforge.config.models import AgentRoleSpec


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


class OpenAiCompatBackend(AgentBackend):
    """Calls any OpenAI-compatible `/chat/completions` endpoint without output truncation.

    Never sends length-cap or reasoning-disable parameters. Ideal for read-only
    cross-model reviews, schema-constrained verdicts, and single-turn synthesis.
    """

    def __init__(self, spec: AgentRoleSpec, name: str = "openai_compat") -> None:
        super().__init__(name=name)
        self.spec = spec

    def _endpoint_url(self) -> str:
        base = (self.spec.base_url or "").rstrip("/")
        if not base:
            raise ValueError(f"Agent role {self.name!r} requires base_url for openai_compat backend")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def build_payload(
        self,
        prompt: str,
        schema_dict: dict[str, Any] | None = None,
        allow_writes: bool = True,
    ) -> dict[str, Any]:
        """Construct the JSON request body with zero truncation parameters."""
        if not self.spec.model:
            raise ValueError(f"Agent role {self.name!r} requires a configured model ID")
        system_msg = (
            "You are a GPU kernel engineering assistant. Provide complete, verified reasoning."
            if allow_writes
            else "You are a strict read-only technical reviewer. Do not propose unverified claims."
        )
        payload: dict[str, Any] = {
            "model": self.spec.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
        }
        if self.spec.effort:
            payload["reasoning_effort"] = self.spec.effort
        if schema_dict is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "kernelforge_response",
                    "schema": schema_dict,
                },
            }
        return payload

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
        del cwd, add_dirs, mode
        schema_dict, _, model_cls = normalize_json_schema(json_schema)
        url = self._endpoint_url()
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.spec.api_key_env:
            token = os.environ.get(self.spec.api_key_env, "")
            if not token:
                return AgentTurnResult(
                    status="AUTH_ERROR",
                    exit_code=1,
                    raw_stderr=f"Environment variable {self.spec.api_key_env!r} is not set",
                )
            headers["Authorization"] = f"Bearer {token}"

        payload = self.build_payload(prompt=prompt, schema_dict=schema_dict, allow_writes=allow_writes)
        effective_timeout = timeout_s if timeout_s is not None else self.spec.timeout_s
        t0 = time.monotonic()
        try:
            with httpx.Client(timeout=effective_timeout) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            return AgentTurnResult(
                status="TIMEOUT",
                duration_s=time.monotonic() - t0,
                exit_code=124,
                raw_stderr=str(exc),
            )
        except httpx.HTTPError as exc:
            return AgentTurnResult(
                status="HTTP_ERROR",
                duration_s=time.monotonic() - t0,
                exit_code=1,
                raw_stderr=str(exc),
            )

        elapsed = time.monotonic() - t0
        if response.status_code >= 400:
            return AgentTurnResult(
                status=f"HTTP_{response.status_code}",
                duration_s=elapsed,
                exit_code=1,
                raw_stderr=response.text[:4000],
            )

        try:
            body = response.json()
        except ValueError as exc:
            return AgentTurnResult(
                text=response.text,
                status="MALFORMED_JSON",
                duration_s=elapsed,
                exit_code=1,
                raw_stderr=str(exc),
            )

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            return AgentTurnResult(
                status="MALFORMED_RESPONSE",
                duration_s=elapsed,
                exit_code=1,
                raw_stderr="Response payload missing non-empty 'choices' array",
            )

        first = choices[0]
        message = first.get("message") or {}
        finish_reason = str(first.get("finish_reason") or "")
        text = _extract_message_text(message.get("content"))
        usage = normalize_usage(body.get("usage"))
        conversation_id = str(body["id"]) if body.get("id") is not None else None

        if finish_reason == "length":
            return AgentTurnResult(
                text=text,
                conversation_id=conversation_id,
                status="TRUNCATED",
                usage=usage,
                duration_s=elapsed,
                exit_code=1,
                raw_stderr="Provider returned finish_reason='length' (output truncation detected)",
            )

        structured: dict[str, Any] | None = None
        status = "SUCCESS"
        raw_stderr = ""
        if schema_dict is not None or model_cls is not None:
            parsed = extract_json_object(text)
            validated, err = validate_structured_output(parsed, schema_dict, model_cls)
            if err is not None:
                status = "SCHEMA_ERROR"
                raw_stderr = err
            else:
                structured = validated

        return AgentTurnResult(
            text=text,
            structured_output=structured,
            conversation_id=conversation_id,
            status=status,
            usage=usage,
            duration_s=elapsed,
            exit_code=0 if status == "SUCCESS" else 1,
            raw_stderr=raw_stderr,
        )
