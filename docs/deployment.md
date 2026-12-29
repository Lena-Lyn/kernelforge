# Deployment Guide

KernelForge requires Python 3.12 or newer. The Python package installs identically on macOS, Linux, and Windows; GPU compilation and profiling depend on the backend you target.

## Option 1: One-Command Install

macOS / Linux:

```bash
git clone https://github.com/Lena-Lyn/kernelforge.git
cd kernelforge
bash scripts/bootstrap.sh
```

Windows (PowerShell):

```powershell
git clone https://github.com/Lena-Lyn/kernelforge.git
cd kernelforge
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

Pass `--check-only` to verify an existing environment without reinstalling packages, or `--extra nvml` for NVIDIA NVML Python bindings.

## Platform Prerequisites

- **NVIDIA CUDA backend**: CUDA Toolkit (`nvcc`), NVIDIA driver (`nvidia-smi`), CMake, and optional Nsight Compute (`ncu`) / Nsight Systems (`nsys`).
- **Apple Metal backend**: macOS with Xcode Command Line Tools (`xcode-select --install`) providing `xcrun metal`.
- **AMD ROCm backend**: ROCm toolchain (`hipcc`, `rocminfo`) and optional `rocprofv3`.
- **PDF report export (optional)**: Google Chrome or Chromium (`kf report`).

## Quick Sanity Check

```bash
uv run kf --help
uv run pytest -v
```

Copy a starter profile from `profiles/examples/` into `profiles/local/machine.yaml` (gitignored so credentials and local paths are never committed), then run:

```bash
uv run kf doctor --profile profiles/local/machine.yaml --backend auto
```
