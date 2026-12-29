# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""YAML/TOML/JSON configuration loader with environment variable expansion."""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from .models import EngineAdapterSpec, MachineProfile

_ENV_PATTERN = re.compile(r"\$\$|\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Raised when configuration parsing, expansion, or validation fails."""


def expand_env_vars(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Recursively expand ``${VAR}`` and ``${VAR:-default}`` placeholders.

    Use ``$${VAR}`` to emit a literal ``${VAR}`` string without expansion.
    """
    source = os.environ if env is None else env
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            token = match.group(0)
            if token == "$$":
                return "$"
            var_name = match.group(1)
            default = match.group(2)
            if var_name in source:
                return source[var_name]
            if default is not None:
                return default
            raise ConfigError(
                f"Missing required environment variable '{var_name}' while expanding '{value}'."
            )

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [expand_env_vars(item, source) for item in value]
    if isinstance(value, tuple):
        return [expand_env_vars(item, source) for item in value]
    if isinstance(value, dict):
        return {k: expand_env_vars(v, source) for k, v in value.items()}
    return value


def _parse_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    try:
        if suffix in (".yaml", ".yml"):
            parsed = yaml.safe_load(raw_text)
        elif suffix == ".toml":
            parsed = tomllib.loads(raw_text)
        elif suffix == ".json":
            parsed = json.loads(raw_text)
        else:
            raise ConfigError(
                f"Unsupported configuration format '{suffix}' for {path}. "
                "Use .yaml, .yml, .toml, or .json."
            )
    except (yaml.YAMLError, tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Failed to parse configuration file {path}: {exc}") from exc

    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ConfigError(f"Configuration root in {path} must be a mapping/table.")
    return parsed


def _resolve_local_path(raw: str, base_dir: Path) -> str:
    expanded = os.path.expanduser(raw)
    candidate = Path(expanded)
    if candidate.is_absolute():
        return str(candidate)
    return str((base_dir / candidate).resolve())


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    lines = [f"Invalid configuration in {path}:"]
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        lines.append(f"  - {loc}: {err.get('msg', 'validation error')}")
    return "\n".join(lines)


def _resolve_profile_paths(data: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    updated = dict(data)
    for key in ("skills_dir", "memory_dir", "campaigns_dir"):
        val = updated.get(key)
        if isinstance(val, str) and val:
            updated[key] = _resolve_local_path(val, base_dir)

    broker = updated.get("broker")
    if isinstance(broker, dict):
        broker_copy = dict(broker)
        lock_file = broker_copy.get("lock_file")
        if isinstance(lock_file, str) and lock_file:
            broker_copy["lock_file"] = _resolve_local_path(lock_file, base_dir)
        updated["broker"] = broker_copy

    executors = updated.get("executors")
    if isinstance(executors, dict):
        exec_copy: dict[str, Any] = {}
        for name, spec in executors.items():
            if isinstance(spec, dict):
                spec_copy = dict(spec)
                ident = spec_copy.get("identity_file")
                if isinstance(ident, str) and ident:
                    spec_copy["identity_file"] = _resolve_local_path(ident, base_dir)
                exec_copy[name] = spec_copy
            else:
                exec_copy[name] = spec
        updated["executors"] = exec_copy

    return updated


def load_adapter(
    path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
) -> EngineAdapterSpec:
    """Load and validate an :class:`EngineAdapterSpec` from YAML, TOML, or JSON."""
    adapter_path = Path(path).expanduser().resolve()
    raw = _parse_mapping(adapter_path)
    expanded = expand_env_vars(raw, env=env)
    try:
        return EngineAdapterSpec.model_validate(expanded)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(adapter_path, exc)) from exc


def load_profile(
    path: str | Path,
    *,
    resolve_adapters: bool = True,
    env: Mapping[str, str] | None = None,
) -> MachineProfile:
    """Load and validate a :class:`MachineProfile` from YAML, TOML, or JSON.

    Relative host-side paths (``skills_dir``, ``memory_dir``, ``campaigns_dir``,
    ``broker.lock_file``, ``executors.*.identity_file``, and string entries in
    ``adapters``) are resolved relative to ``path.parent``.
    """
    profile_path = Path(path).expanduser().resolve()
    base_dir = profile_path.parent
    raw = _parse_mapping(profile_path)
    expanded = expand_env_vars(raw, env=env)
    resolved = _resolve_profile_paths(expanded, base_dir)

    adapters = resolved.get("adapters")
    if isinstance(adapters, dict):
        adapters_copy: dict[str, Any] = {}
        for key, value in adapters.items():
            if isinstance(value, str):
                adapter_file = _resolve_local_path(value, base_dir)
                if resolve_adapters:
                    adapters_copy[key] = load_adapter(adapter_file, env=env)
                else:
                    adapters_copy[key] = adapter_file
            else:
                adapters_copy[key] = value
        resolved["adapters"] = adapters_copy

    try:
        return MachineProfile.model_validate(resolved)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(profile_path, exc)) from exc
