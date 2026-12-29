#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-command environment setup and verification for KernelForge (macOS / Linux).
set -euo pipefail

CHECK_ONLY=0
EXTRAS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --extra)
      EXTRAS+=("--extra" "$2")
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash scripts/bootstrap.sh [--check-only] [--extra nvml]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v uv >/dev/null 2>&1; then
  if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "ERROR: uv is not installed. Run: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
  fi
  echo "[bootstrap] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ "$CHECK_ONLY" -eq 0 ]]; then
  if [[ -f ".gitmodules" ]] && command -v git >/dev/null 2>&1; then
    echo "[bootstrap] Initializing upstream git submodule(s)..."
    git submodule update --init --recursive || echo "[warn] Submodule init skipped (offline or unavailable)."
  fi
  echo "[bootstrap] Syncing locked Python dependencies..."
  if [[ -f "uv.lock" ]]; then
    uv sync --all-groups --frozen "${EXTRAS[@]}"
  else
    uv sync --all-groups "${EXTRAS[@]}"
  fi
fi

echo "[bootstrap] Checking system GPU toolchains..."
OS_NAME="$(uname -s)"
if [[ "$OS_NAME" == "Darwin" ]]; then
  if xcrun -f metal >/dev/null 2>&1; then
    echo "  [OK] Apple Metal compiler found."
  else
    echo "  [MISSING] Apple Metal compiler. Run: xcode-select --install"
  fi
else
  if command -v nvcc >/dev/null 2>&1; then
    echo "  [OK] CUDA compiler (nvcc) found: $(nvcc --version | tail -n 1)"
  else
    echo "  [INFO] nvcc not found (needed only for CUDA backends)."
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "  [OK] nvidia-smi found."
  fi
  if command -v ncu >/dev/null 2>&1; then
    echo "  [OK] Nsight Compute (ncu) found."
  fi
  if command -v hipcc >/dev/null 2>&1; then
    echo "  [OK] AMD ROCm compiler (hipcc) found."
  fi
fi

if command -v google-chrome >/dev/null 2>&1 || command -v chromium >/dev/null 2>&1 || [[ -x "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" ]]; then
  echo "  [OK] Chrome/Chromium found (for PDF report export)."
else
  echo "  [INFO] Chrome/Chromium not found (optional; needed only for kf report PDF export)."
fi

echo "[bootstrap] Running CLI smoke test and unit test suite..."
uv run kf --help >/dev/null
uv run pytest -q
echo "[bootstrap] Ready. Next: uv run kf doctor --profile <your-profile.yaml>"
