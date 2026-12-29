# KernelForge

[English](README.md) | **简体中文**

**三后端统一架构（`NVIDIA CUDA` + `Apple Metal 4` + `AMD ROCm/HIP`）、硬件自动标定、多操作系统、引擎与模型无关的自动化 GPU 算子优化工厂，基于 [`NVlabs/kda`](https://github.com/NVlabs/kda) 工程方法论扩展构建。**

KernelForge 将真实推理引擎的算子瓶颈转化为相互隔离、具备反作弊验证的算子优化，并在通过全套验收门禁后以可逆特性开关（feature flag）合入主分支——统一支持 **NVIDIA CUDA**（含消费级/工作站 Blackwell `SM120`）、**Apple Silicon Metal 4** 与 **AMD ROCm/HIP**（CDNA/RDNA/Strix Halo APU），原生运行于本地 Linux、macOS、原生 Windows、Docker 及双系统远程拓扑（例如通过 **40 Gbps** USB4/TB5 直连 Windows + WSL2 GPU 主机）。

## 与 `NVlabs/kda` 的核心差异

KernelForge 将 [`NVlabs/kda`](https://github.com/NVlabs/kda) 作为纯净未修改的 git 子模块保留于 `upstream/kda/`（Apache-2.0），确保上游更新可无冲突升级，同时补齐三后端抽象、跨操作系统执行、实机硬件标定与强反作弊闭环：

| 能力维度 | `NVlabs/kda` | **KernelForge** |
|---|---|---|
| GPU 生态支持 | 数据中心 NVIDIA（`SM100`/`SM103`/`SM90`） | **三后端统一**：**NVIDIA CUDA**（`SM120`/`SM100`/`SM90`/`SM89`）+ **Apple Metal 4**（Apple Silicon 统一内存）+ **AMD ROCm/HIP**（CDNA3/4、RDNA3/4、Strix Halo APU） |
| 硬件上限来源 | 面向数据中心 SKU 的静态参考表 | 实时运行 `kf calibrate --backend auto\|cuda\|metal\|rocm`（`cpp/`、`metal/`、`rocm/`），自动写入 `<!-- BEGIN:KF_MEASURED -->` 区块 |
| 宿主 OS 与执行器 | Linux / 容器中心化 | **多操作系统**：`local_linux`、`local_macos`、`local_windows`、`ssh_linux`、`ssh_windows`（stdin PowerShell 管道）、`docker` |
| 剖析器适配 | 默认 Linux `ncu` 可直接访问计数器；SM100 指标名 | 统一剖析桥：**`ProfilerBridge`**（GB202 `dram__bytes_op_{read,write}.sum`、`ncu 2026.3+` `--clock-control`、WSL2 → Windows `ncu.exe` 自动回退）、**`MetalProfilerBridge`**（`xctrace`）、**`RocmProfilerBridge`**（`rocprofv3`） |
| 单卡租约与锁频 | 多卡作业调度器 | 原子化 **`SingleGpuBroker`**：文件锁、推理服务暂停/排空、WDDM 桌面进程白名单、跨 OS 锁频，并在 `finally` 中保证解锁与恢复服务 |
| 引擎与任务运行时 | 偏重 Python / PyTorch / CuTe-DSL / SGLang | **引擎无关** YAML/TOML 适配器（`llama.cpp` CUDA/Metal/ROCm、`MLX` Metal、`lumenfold`、`basalt`、`strata`、通用 C++/CUDA） |
| 反作弊计时 | 隔离 harness 与评估器 | 原生硬件 GPU 计时器（**CUPTI Activity**、**Metal `GPUStartTime`/`MTLCounterSampleBuffer`**、**HIP 事件/硬件计时器**）+ 强制 **`rebind_verified`** / `graph_rebind` 扰动校验 + 基线复测漂移 <= 3% 门禁 |
| Agent 后端 | 主要绑定 Claude Code / 专属启动器 | 可插拔后端（`agy` headless JSON-schema、`codex`、`claude`、`openai_compat`、`mock`），全程强制**全思考、零截断** |
| 验收与持久记忆 | 工程清单与检查脚本 | 自动化 `pdl_race_control` 阳性对照、`tree_audit`、离线/在线 KL + 全思考零截断检验、`vram_gate`、去重 `ExperimentMemory` 与 SHA-256 哈希链 `AppendOnlyLedger` |

## 三后端系统架构

```mermaid
flowchart TD
    CFG["Profile 与 Adapter 配置 (YAML/TOML, BackendKind)"] --> CLI["kf CLI 与任务编排器"]
    CLI --> REG["HardwareBackend 注册表 (auto_detect_backend)"]
    REG --> CUDA["CudaBackend (cpp/ + ProfilerBridge)"]
    REG --> METAL["MetalBackend (metal/ + MetalProfilerBridge)"]
    REG --> ROCM["RocmBackend (rocm/ + RocmProfilerBridge)"]
    CUDA --> SK["skills/<arch>-hardware/reference/measured.md"]
    METAL --> SK
    ROCM --> SK
    CLI --> E2K["2. engine_to_kernel (剖析 + 契约 + 审查)"]
    E2K --> OPT["3. optimize (RalphLoop / FlameChase, 每轮全新会话)"]
    OPT --> JDG["五阶段 IsolatedJudge (静态 -> 冒烟 -> 公开 -> 盲测 -> GPU 计时)"]
    JDG --> LDG["AppendOnlyLedger (SHA-256 哈希链)"]
    OPT --> MEM["ExperimentMemory (JSONL 去重失败/成功记忆)"]
    JDG --> K2E["4. kernel_to_engine (Intake -> Pilot -> Compare -> Land)"]
    K2E --> ACC["验收门禁 (PDL, tree_audit, KL + 全思考, VRAM)"]
    K2E --> BRK["SingleGpuBroker (文件锁, 锁频, 服务启停)"]
    BRK --> EXEC["多 OS 执行器 (Linux / macOS / Windows SSH / Local / Docker)"]
    SK --> OPT
    MEM --> OPT
```

## 双系统协同设计（支持 40 Gbps USB4/TB5）

当 GPU 主机以 **Windows**（掌控 WDDM 驱动、频率锁定与开发者性能计数器权限）协同 **WSL2**（运行 Linux CUDA 编译与推理服务）工作时：

- `primary_executor`（`ssh_linux`）负责 WSL2 内的 CUDA 编译、微基准测试与服务进程。
- `control_executor`（`ssh_windows`）通过标准输入（stdin）管道发送 PowerShell 指令，在宿主 WDDM 驱动上执行 `nvidia-smi -lgc` / `-rgc` 锁频与还原，避免 Windows SSH 引号转义问题。
- `profiler.fallback_windows_executor` 在 WSL2 `/dev/dxg` 拒绝 PM 硬件计数器访问（`ERR_NVGPUCTRPERM` 或空指标）时，自动将独立基准二进制路由至原生 Windows `ncu.exe` 采集。
- 搭配 **40 Gbps** USB4/TB5 点对点链路，可实现高速产物同步与低延迟远程迭代。

参考模板：[`profiles/examples/remote-usb4-dual-os.yaml`](profiles/examples/remote-usb4-dual-os.yaml)、[`profiles/examples/local-apple-silicon.yaml`](profiles/examples/local-apple-silicon.yaml) 与 [`docs/architecture.md`](docs/architecture.md)。

## 快速开始

### 1. 安装依赖并运行自检

```bash
git clone https://github.com/your-org/kernelforge.git
cd kernelforge
uv sync --all-groups
uv run ruff check src tests
uv run pytest -v
```

### 2. 创建本地配置（已加入 `.gitignore`，不会误提交）

```bash
mkdir -p profiles/local/adapters
# 按目标硬件选择模板：
cp profiles/examples/local-linux-gpu.yaml profiles/local/machine.yaml         # NVIDIA CUDA (Linux)
# cp profiles/examples/local-apple-silicon.yaml profiles/local/machine.yaml   # Apple Metal 4 (macOS)
# cp profiles/examples/remote-usb4-dual-os.yaml profiles/local/machine.yaml   # Windows + WSL2 (40 Gbps USB4/TB5)

cp adapters/examples/generic-cpp-cuda.yaml profiles/local/adapters/my-engine.yaml
# 按需填入本地路径、环境变量引用（推荐 ${ENV_VAR}）与各角色模型配置
```

### 3. 诊断、标定与启动优化闭环

```bash
# 探测执行器、CUDA/Metal/ROCm 工具链、剖析器与 Agent CLI
uv run kf doctor --profile profiles/local/machine.yaml --backend auto

# 自动标定当前 GPU 硬件上限（写入 KF_MEASURED 区块）
uv run kf calibrate --profile profiles/local/machine.yaml --backend auto

# 剖析引擎并按优化空间排序热点算子
uv run kf scan --profile profiles/local/machine.yaml --adapter profiles/local/adapters/my-engine.yaml

# 运行完整闭环：calibrate -> engine_to_kernel -> optimize -> kernel_to_engine
uv run kf run --profile profiles/local/machine.yaml --adapter profiles/local/adapters/my-engine.yaml
```

## 实测标定与优化结果

KernelForge **绝不伪造任何基准数据**。以下区块仅由实机 `kf calibrate` 与经验证的优化任务写入：

<!-- BEGIN:KF_MEASURED -->
以下数据全部来自实机锁频 + 原生硬件 GPU 计时器（`CUPTI Activity` / Metal `GPUStartTime` + `MTLCounterSampleBuffer`）+ 强制 `rebind_verified` 反作弊扰动校验与隐蔽盲测的真实测量：

### NVIDIA CUDA（`SM120`，GeForce RTX 5090，CUDA `13.5`，驱动 `621.47`，锁频 `2910 / 14001 MHz`）
- **实机硬件标定**（[`skills/sm120-hardware/reference/measured.md`](skills/sm120-hardware/reference/measured.md)）：
  - `170` SMs，`101,376 B` opt-in SMEM/CTA，`96 MiB` L2，`has_tmem=false`，`has_tcgen05=false`，`has_wgmma=false`，`has_block_scaled_mma_sync=true`
  - DRAM 读：**`1,702.89 GB/s`**（`ldg_sweep`，达理论 `1,792.13 GB/s` 的 `95.0%`）｜TMA 1-D 块读：**`1,709 GB/s`（Win）/ `1,719 GB/s`（WSL2，`95.9%`）**｜TMA 2-D：**`1,686 GB/s`**
  - `mma.sync` MXF4NVF4 `m16n8k64`：**`1,557.26 TFLOPS`**（`ue8m0_2x`）/ **`1,553.87 TFLOPS`**（`ue4m3_4x`）｜MXF8F6F4 `m16n8k32`：**`783.77 TFLOPS`**｜BF16：**`234.82`（4w）/ `252.58`（16w）TFLOPS**｜FP32 FMA：**`99.781 TFLOPS`**
  - 启动开销：CUDA Graph **`0.688 µs`** vs Eager **`4.753 µs`**｜Cluster 栅栏（`c=16`）：`395 cyc` relaxed / `1,258 cyc` rel_acq
  - 验证门禁：`pdl_race_control` **PASS**（`good_errors=0`，`broken_errors=409,600`），WSL2 `ERR_NVGPUCTRPERM` → Windows `ncu.exe` 自动回退 **已实测通过**
- **实机 Flame Chase 战役（`SM120`）**：
  - **FP8 视觉注意力（`vision_attention_fp8.cuh`）**：3 轮交叉锁频 CUPTI A/B **`522.843 µs` → `416.897 µs`（`1.2541×`，延迟 `-20.3%`）**，`rebind_verified=true`，隐蔽盲测 **PASS**，上游 `14/14` 正确性测试 **PASS**（融合 RoPE+FP8 零差异；`D=72 H=16` 基准相对 BF16 达 `1.48×–1.85×`）。
  - **稀疏 Tensor Core 注意力（`sdsa_attend_tc.cuh`）**：原生 Windows 战役自动探索出 **DSMEM Cluster Split-K + 2× TC 打包**（零寄存器溢出），3 轮 A/B 达 **`2.8407×`（`94.414 µs` → `33.237 µs`**；`fp8_h8` `3.08×`、`fp8_h16` `2.56×`、`int8_h8` `2.90×`，盲测 PASS），随后被上游引擎一致性门禁**安全拦截未合入**（动态 Cluster 大小导致跨行数切分非逐位一致，以及 `fp8 H=8` 压力用例 `rel=3.07e-2`），完整验证了端到端验收防线。

### Apple Silicon Metal 4（`Apple M3 Ultra`，80 核 GPU，512 GiB 统一内存，macOS `27.3.1`）
- **实机硬件标定**（[`skills/apple-metal-hardware/reference/measured.md`](skills/apple-metal-hardware/reference/measured.md)）：
  - SLC 缓存内峰值：读 **`8,402.96 GB/s`**，拷贝 **`12,064.51 GB/s`**｜SLC 断崖：**32 → 64 MiB（`-59.94%`）**
  - 主内存 DRAM（`>=256 MiB`）：读 **`686.10 GB/s`**，拷贝 **`665.10 GB/s`**，Triad **`671.51 GB/s`**
  - `simdgroup_multiply_accumulate`：FP16 **`27.62 TFLOPS`**，BF16 **`27.54 TFLOPS`**，FP32 **`26.18 TFLOPS`**（标量 FP32 `12.34 TFLOPS` 的 `2.12×`）
  - 验证门禁：`kf_metal_selftest` **PASS**（`rebind_verified=true`，`--simulate-cheat` 捕获退出码 `1`）
- **实机 Flame Chase 战役（`Metal 4` Q4_0 Matvec）**：
  - 5 轮背靠背冷 DRAM A/B：几何均值 **`481.72 GB/s` → `603.47 GB/s`（`+25.3%`，区间零重叠）**，峰值 **`621.82 GB/s`（达实测 `686.10 GB/s` DRAM 读天花板的 `90.63%`）**，`max_abs_err=1.91e-6`，`rebind_verified=true`（热 SLC 峰值 **`1,194.91 GB/s`**）。

### AMD ROCm/HIP（`amd-rocm-hardware`）
- **状态**：**CI 与宿主测试已验证（待 AMD 实机硬件标定）** — [`skills/amd-rocm-hardware/reference/measured.md`](skills/amd-rocm-hardware/reference/measured.md)。后端插件、`RocmProfilerBridge`（`rocprofv3`）与 C++/HIP 探针套件均通过单测与宿主 `clang++ -std=c++20 -Wall -Wextra -Werror` mock 自检。
<!-- END:KF_MEASURED -->

## 文档与技能索引

- **技术文档：**
  - [`docs/architecture.md`](docs/architecture.md) — 三后端架构、双系统拓扑与四阶段闭环
  - [`docs/hardware-calibration.md`](docs/hardware-calibration.md) — CUDA / Metal / ROCm 探针与过期检测
  - [`docs/creating-adapters.md`](docs/creating-adapters.md) — 接入任意 C++/CUDA、Metal、ROCm 或 Python 推理引擎
  - [`docs/judge-security.md`](docs/judge-security.md) — 五阶段反作弊判定、`rebind_verified` / `graph_rebind` 与盲测隔离
  - [`docs/new-model-pipeline.md`](docs/new-model-pipeline.md) — 接入新模型架构与复用 `ExperimentMemory`
- **精选技能（Skills）：**
  - [`skills/sm120-hardware/SKILL.md`](skills/sm120-hardware/SKILL.md) 与 [`cases.md`](skills/sm120-hardware/cases.md)
  - [`skills/apple-metal-hardware/SKILL.md`](skills/apple-metal-hardware/SKILL.md) 与 [`cases.md`](skills/apple-metal-hardware/cases.md)
  - [`skills/amd-rocm-hardware/SKILL.md`](skills/amd-rocm-hardware/SKILL.md) 与 [`cases.md`](skills/amd-rocm-hardware/cases.md)
  - [`skills/kernel-profiling/SKILL.md`](skills/kernel-profiling/SKILL.md) 与 [`reference/ncu-gb202.md`](skills/kernel-profiling/reference/ncu-gb202.md)
  - [`skills/engine-acceptance/SKILL.md`](skills/engine-acceptance/SKILL.md)
- **脱敏模板：**
  - [`profiles/examples/`](profiles/examples/)（`local-linux-gpu.yaml`、`local-apple-silicon.yaml`、`remote-usb4-dual-os.yaml`）
  - [`adapters/examples/`](adapters/examples/)（`generic-cpp-cuda.yaml`、`lumenfold.yaml`、`basalt.yaml`、`strata.yaml`、`llama-cpp.yaml`、`llama-cpp-metal.yaml`、`mlx-metal.yaml`、`llama-cpp-rocm.yaml`）

## 许可与致谢

本项目基于 **Apache License 2.0** 许可开源（[`LICENSE`](LICENSE)），其中部分方法论与验证结构改编或跨架构泛化自 [`NVlabs/kda`](https://github.com/NVlabs/kda)（详见 [`NOTICE`](NOTICE)）。提交贡献前请阅读 [`CONTRIBUTING.md`](CONTRIBUTING.md)。
