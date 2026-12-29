# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Hardware backend registry unifying CUDA, Apple Metal, and AMD ROCm/HIP."""

from __future__ import annotations

import importlib
from typing import Any

from kernelforge.backends.base import HardwareBackend
from kernelforge.backends.cuda import CudaBackend
from kernelforge.executors.base import BaseExecutor

BACKEND_NAMES: tuple[str, ...] = ("cuda", "metal", "rocm")

_BACKEND_REGISTRY: dict[str, tuple[str, str]] = {
    "cuda": ("kernelforge.backends.cuda", "CudaBackend"),
    "metal": ("kernelforge.backends.metal", "MetalBackend"),
    "rocm": ("kernelforge.backends.rocm", "RocmBackend"),
}


def _load_backend_class(kind: str) -> type[HardwareBackend]:
    normalized = kind.strip().lower()
    if normalized not in _BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown hardware backend {kind!r}. Supported: {', '.join(BACKEND_NAMES)}."
        )
    module_path, class_name = _BACKEND_REGISTRY[normalized]
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name == module_path:
            raise ImportError(
                f"Optional backend {normalized!r} ({module_path}) is not installed."
            ) from exc
        raise
    cls = getattr(module, class_name, None)
    if cls is None or not issubclass(cls, HardwareBackend):
        raise ImportError(
            f"Backend module {module_path!r} does not export a valid HardwareBackend subclass {class_name!r}."
        )
    return cls


def list_backends() -> list[str]:
    """Return registered backend names whose implementation modules are currently importable."""
    available: list[str] = []
    for name in BACKEND_NAMES:
        try:
            _load_backend_class(name)
        except ImportError:
            continue
        available.append(name)
    return available


def get_backend(kind: str, **kwargs: Any) -> HardwareBackend:
    """Instantiate the registered :class:`HardwareBackend` matching ``kind``."""
    cls = _load_backend_class(kind)
    return cls(**kwargs) if kwargs else cls()


def auto_detect_backend(executor: BaseExecutor) -> HardwareBackend:
    """Probe available backends against ``executor`` and return the first matching backend."""
    order = ("metal", "cuda", "rocm") if executor.os_type == "macos" else ("cuda", "rocm", "metal")
    available = set(list_backends())
    probed: list[str] = []
    for name in order:
        if name not in available:
            continue
        probed.append(name)
        backend = get_backend(name)
        if backend.detect(executor):
            return backend
    raise RuntimeError(
        f"Could not auto-detect a supported hardware backend on executor '{executor.name}' "
        f"(os_type={executor.os_type}, probed={probed}). Specify --backend explicitly."
    )


__all__ = [
    "BACKEND_NAMES",
    "CudaBackend",
    "HardwareBackend",
    "auto_detect_backend",
    "get_backend",
    "list_backends",
]
