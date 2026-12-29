# Creating Engine Adapters

An **engine adapter** (`EngineAdapterSpec` in `src/kernelforge/config/models.py`) tells KernelForge how to build,
profile, isolate, verify, and feature-flag a specific inference engine repository without baking engine-specific
paths or assumptions into KernelForge core code.

Sanitized starter templates live in `adapters/examples/`:
- `generic-cpp-cuda.yaml` — minimal standalone C++/CUDA library or benchmark harness
- `lumenfold.yaml` — modular CUDA/C++ serving engine with standalone microbenches and PDL support
- `basalt.yaml` — Windows/MSVC + CUDA hybrid CPU/GPU MoE engine template
- `strata.yaml` — layered CUDA/C++ runtime template
- `llama-cpp.yaml` — `ggml` / `llama.cpp` CUDA backend template

Copy a template into `profiles/local/adapters/` (gitignored) and substitute your local paths and commands.

## Required & Key Fields

```yaml
name: my-engine
executor: primary            # Name from MachineProfile.executors
os_type: linux               # "linux" or "windows"
repo_path: /path/to/engine
build_cmd: cmake --build build -j
bench_configure_cmd: cmake -B build -DCMAKE_BUILD_TYPE=Release -DENGINE_BUILD_BENCH=ON
bench_build_cmd: cmake --build build --target bench_ops -j
bench_build_dir: build
serve_cmd: ./build/engine-server --port 8000
health_url: http://127.0.0.1:8000/health
env_defaults:
  CUDA_DEVICE_ORDER: PCI_BUS_ID
feature_flag_template: "MY_ENGINE_ENABLE_{TASK}={VALUE}"
arch_flag_name: ENGINE_CUDA_ARCHS
allowed_source_globs:
  - "src/cuda/**"
  - "include/cuda/**"
microbenches:
  - name: attn_decode
    operator: gqa_decode
    binary_rel: build/bench_attn_decode
    args: ["--batch", "1"]
    parity_binary_rel: build/test_attn_decode
    parity_args: ["--strict"]
    source_globs:
      - "src/cuda/attn/**"
    timing_mode: cuda_graph
parity_cmd: ctest --test-dir build --output-on-failure
ab_bench_cmd: python3 scripts/paired_ab.py --flag "{FLAG}" --out "{OUT_JSON}"
git_branch_prefix: kf/opt
```

## Design Rules for Reliable Adapters

1. **Reversible feature flag:** Every optimized kernel integrated by `kernel_to_engine` is gated behind
   `feature_flag_template` (`VALUE=0` runs stock baseline; `VALUE=1` runs candidate). That enables clean paired
   A/B testing and instant rollback without losing history.
2. **Tight `allowed_source_globs`:** Restrict Stage 0 editing strictly to kernel directories. Never grant the
   optimizer write access to evaluation harnesses, holdout manifests, or acceptance scripts.
3. **Standalone microbench binaries:** `ProfilerBridge` and `IsolatedJudge` work fastest and cleanest when each
   operator exposes a standalone C++/CUDA binary (`microbenches[]`) that launches the exact production kernel
   specialization with `-lineinfo` enabled.
4. **Windows adapters (`os_type: windows`):** Pair the adapter with an `ssh_windows` or `local_windows` executor
   defining `vcvars_bat` so MSVC + `nvcc.exe` builds inherit the proper compiler environment automatically.
5. **No truncation or thinking-disable defaults:** Never inject output-length caps or reasoning-effort downgrade
   environment variables in `env_defaults` or `ab_bench_cmd`.

## Environment Variable Expansion

`config/loader.py` expands `${ENV_VAR}` and `${ENV_VAR:-default}` throughout YAML/TOML adapter files and
resolves relative paths against the adapter file's parent directory. Keep secrets, tokens, and personal hostnames
in environment variables or `profiles/local/`.
