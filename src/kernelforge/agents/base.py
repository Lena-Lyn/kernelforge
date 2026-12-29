# SPDX-License-Identifier: Apache-2.0
"""Base types and helpers for pluggable KernelForge agent backends."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class AgentTurnResult(BaseModel):
    """Normalized outcome of a single agent turn across all backends."""

    text: str = ""
    structured_output: dict[str, Any] | None = None
    conversation_id: str | None = None
    status: str = "ERROR"
    usage: dict[str, int] = Field(default_factory=dict)
    duration_s: float = 0.0
    exit_code: int = 0
    raw_stderr: str = ""

    @property
    def ok(self) -> bool:
        """Return True when the backend reported SUCCESS with exit code 0."""
        return self.status.upper() == "SUCCESS" and self.exit_code == 0


def normalize_json_schema(
    json_schema: dict[str, Any] | type[BaseModel] | str | None,
) -> tuple[dict[str, Any] | None, str | None, type[BaseModel] | None]:
    """Normalize a schema argument into (schema_dict, compact_json, model_cls)."""
    if json_schema is None:
        return None, None, None
    if isinstance(json_schema, type) and issubclass(json_schema, BaseModel):
        schema_dict = json_schema.model_json_schema()
        return schema_dict, json.dumps(schema_dict, separators=(",", ":")), json_schema
    if isinstance(json_schema, dict):
        return json_schema, json.dumps(json_schema, separators=(",", ":")), None
    if isinstance(json_schema, str):
        parsed = json.loads(json_schema)
        if not isinstance(parsed, dict):
            raise ValueError("json_schema string must decode to a JSON object")
        return parsed, json.dumps(parsed, separators=(",", ":")), None
    raise TypeError(f"Unsupported json_schema type: {type(json_schema).__name__}")


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from raw text or a fenced block."""
    stripped = text.strip()
    if not stripped:
        return None
    try:
        loaded = json.loads(stripped)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    for match in _JSON_FENCE_RE.finditer(stripped):
        candidate = match.group(1).strip()
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            continue

    start = stripped.find("{")
    while start != -1:
        end = stripped.rfind("}")
        if end <= start:
            break
        try:
            loaded = json.loads(stripped[start : end + 1])
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
        start = stripped.find("{", start + 1)
    return None


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def _validate_against_schema(
    value: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    path: str = "$",
) -> list[str]:
    if "$ref" in schema:
        ref = str(schema["$ref"])
        if ref.startswith("#/$defs/"):
            target = root_schema.get("$defs", {}).get(ref[len("#/$defs/") :])
            if isinstance(target, dict):
                return _validate_against_schema(value, target, root_schema, path)

    errors: list[str] = []
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected constant {schema['const']!r}, got {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and any_of:
        if not any(
            not _validate_against_schema(value, branch, root_schema, path)
            for branch in any_of
            if isinstance(branch, dict)
        ):
            errors.append(f"{path}: value does not satisfy anyOf constraint")
        return errors

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_json_type(value, expected_type):
            errors.append(f"{path}: expected {expected_type}, got {type(value).__name__}")
            return errors
    elif isinstance(expected_type, list) and not any(
        _matches_json_type(value, t) for t in expected_type if isinstance(t, str)
    ):
        errors.append(f"{path}: expected one of {expected_type}, got {type(value).__name__}")
        return errors

    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        if isinstance(props, dict):
            for key, subschema in props.items():
                if key in value and isinstance(subschema, dict):
                    errors.extend(
                        _validate_against_schema(value[key], subschema, root_schema, f"{path}.{key}")
                    )
    elif isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(
                    _validate_against_schema(item, item_schema, root_schema, f"{path}[{idx}]")
                )
    return errors


def validate_structured_output(
    data: dict[str, Any] | None,
    schema_dict: dict[str, Any] | None,
    model_cls: type[BaseModel] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate structured output against a Pydantic model or JSON Schema dict."""
    if schema_dict is None and model_cls is None:
        return data, None
    if data is None:
        return None, "Expected structured JSON output matching schema, but none was returned"
    if model_cls is not None:
        try:
            validated = model_cls.model_validate(data)
            return validated.model_dump(mode="json"), None
        except ValidationError as exc:
            return None, f"Structured output failed {model_cls.__name__} validation: {exc}"
    if schema_dict is not None:
        errors = _validate_against_schema(data, schema_dict, schema_dict)
        if errors:
            return None, "Structured output failed JSON schema validation: " + "; ".join(errors)
    return data, None


def normalize_usage(raw_usage: Any) -> dict[str, int]:
    """Convert a backend usage payload into a flat integer dictionary."""
    if not isinstance(raw_usage, dict):
        return {}
    result: dict[str, int] = {}
    for key, val in raw_usage.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, int):
            result[str(key)] = val
        elif isinstance(val, float) and val.is_integer():
            result[str(key)] = int(val)
        elif isinstance(val, dict):
            for sub_key, sub_val in val.items():
                if isinstance(sub_val, int) and not isinstance(sub_val, bool):
                    result[f"{key}.{sub_key}"] = sub_val
    return result


class AgentBackend(ABC):
    """Abstract interface implemented by every KernelForge agent runner."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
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
        """Execute a single fresh agent turn and return a normalized result."""
