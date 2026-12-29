# SPDX-License-Identifier: Apache-2.0
# One-command environment setup and verification for KernelForge (Windows PowerShell).
param(
    [switch]$CheckOnly,
    [string[]]$Extras = @()
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if ($CheckOnly) {
        Write-Error "uv is not installed. Run: irm https://astral.sh/uv/install.ps1 | iex"
        exit 1
    }
    Write-Host "[bootstrap] Installing uv..."
    irm https://astral.sh/uv/install.ps1 | iex
    $env:PATH = "$env:USERPROFILE\.local\bin;$env:PATH"
}

if (-not $CheckOnly) {
    if ((Test-Path ".gitmodules") -and (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-Host "[bootstrap] Initializing upstream git submodule(s)..."
        git submodule update --init --recursive
    }
    $syncArgs = @("sync", "--all-groups")
    if (Test-Path "uv.lock") { $syncArgs += "--frozen" }
    foreach ($ex in $Extras) {
        $syncArgs += @("--extra", $ex)
    }
    & uv @syncArgs
}

Write-Host "[bootstrap] Checking system GPU toolchains..."
foreach ($tool in @("nvcc", "nvidia-smi", "ncu", "cmake", "cl")) {
    if (Get-Command $tool -ErrorAction SilentlyContinue) {
        Write-Host "  [OK] $tool found."
    } else {
        Write-Host "  [INFO] $tool not found in PATH."
    }
}

Write-Host "[bootstrap] Running CLI smoke test and unit test suite..."
uv run kf --help | Out-Null
uv run pytest -q
Write-Host "[bootstrap] Ready. Next: uv run kf doctor --profile <your-profile.yaml>"
