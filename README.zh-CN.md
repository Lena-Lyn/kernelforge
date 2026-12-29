# KernelForge

[English](README.md) | **简体中文**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

KernelForge 是一个命令行工具，用于实测 GPU 硬件性能上限、在隔离目录中对 GPU 核函数（NVIDIA CUDA、Apple Metal 4、AMD ROCm/HIP）运行可回滚的自动修改与测试循环，并用独立的外部审计命令检查每次改动是否合规、是否违反物理带宽/算力上限。

本项目基于 [`NVlabs/kda`](https://github.com/NVlabs/kda)（原样保留于 `upstream/kda/` 子模块）扩展而来，增加了对消费级/工作站 NVIDIA GPU（如 RTX 5090 / SM120）、Apple Silicon 统一内存（Metal 4）和 AMD ROCm/HIP 的支持，并兼容 Linux、macOS、Windows 以及双系统远程 SSH 环境。

## 这个工具能做什么、不能做什么

**能做的事：**
- 调用原生硬件计时器（`CUPTI`、Metal `GPUStartTime`/`MTLCounterSampleBuffer`、HIP 事件）实测设备主存带宽、缓存悬崖、矩阵算力与空启动开销。
- 在每轮独立上下文、隔离构建目录中执行单代理迭代（`--mode iterative`）或双角色交替（`--mode alternating`）修改循环。
- 拦截常见评测漏洞：空 git diff、隐藏商业库回退（`cuBLAS`、`cuBLASLt`、`cuDNN`、`cutlass::gemm::device`、`MPSMatrixMultiplication`、`MPSGraph`、`rocBLAS`、`hipBLAS`）、未允许的 fast-math 编译参数、硬编码结果表、截断参数、以及超过实测硬件上限 `1.02x` 的异常吞吐。
- 在 JSONL 账本中如实保存通过、失败与持平的每一轮记录，并支持导出动态 HTML/PDF 报告（`kf report`）。

**不能做的事：**
- 微核函数变快不等于端到端推理服务变快。端到端吞吐与延迟必须单独运行 A/B 测试并将 JSON 传给 `kf verify`。
- 目前没有 AMD ROCm 实机标定数据。AMD 后端代码与宿主测试已通过 CI，但尚未在 AMD 显卡上运行实测。
- 不能替代人工对数值误差、模型质量与上游代码合并的最终审查。

## 系统结构

![KernelForge 系统结构图](docs/assets/architecture.png)

## 快速开始（一条命令）

环境要求：**Python 3.12+**、**git**，以及目标 GPU 对应的编译器（CUDA 需要 `nvcc`，Metal 需要 Xcode 命令行工具 `xcrun metal`，ROCm 需要 `hipcc`）。

### macOS / Linux

```bash
git clone https://github.com/Lena-Lyn/kernelforge.git
cd kernelforge
bash scripts/bootstrap.sh
```

### Windows（PowerShell）

```powershell
git clone https://github.com/Lena-Lyn/kernelforge.git
cd kernelforge
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

脚本会自动安装 `uv`（若未安装）、初始化 `upstream/kda` 子模块、按 `uv.lock` 安装锁定依赖、检查本地 GPU 编译器及 Chrome/Chromium（可选，用于导出 PDF），最后运行 `kf --help` 和全部单元测试。

### 可直接发给 AI 编程助手的部署指令

本仓库已内置 [`AGENTS.md`](AGENTS.md)、[`CLAUDE.md`](CLAUDE.md) 与 [`.agents/skills/kernelforge/SKILL.md`](.agents/skills/kernelforge/SKILL.md)，支持这些规范的 AI 编程助手克隆后会自动识别工具用法与防作弊规则。

```text
请克隆 https://github.com/Lena-Lyn/kernelforge.git，执行 `bash scripts/bootstrap.sh`（Windows 执行 `scripts/bootstrap.ps1`），从 `profiles/examples/` 复制最接近我机器的模板到 `profiles/local/machine.yaml`，通过环境变量配置密钥和路径，然后运行 `uv run kf doctor --profile profiles/local/machine.yaml --backend auto` 确认环境正常。
```

## 常用命令

```bash
# 1. 检查执行器、编译器、性能分析器与代理 CLI
uv run kf doctor --profile profiles/local/machine.yaml --backend auto

# 2. 实测硬件上限并更新 skills/<arch>/reference/measured.md
uv run kf calibrate --profile profiles/local/machine.yaml --backend auto

# 3. 分析推理引擎微基准并排序耗时热点
uv run kf scan --profile profiles/local/machine.yaml --adapter profiles/local/adapters/my-engine.yaml

# 4. 运行优化循环（--mode iterative 或 --mode alternating）
uv run kf run --profile profiles/local/machine.yaml --adapter profiles/local/adapters/my-engine.yaml --mode alternating

# 5. 对提交记录与账本执行独立机械审计（全部通过返回退出码 0）
uv run kf verify \
  --repo /path/to/engine \
  --base-sha <base_commit> \
  --cand-sha <candidate_commit> \
  --allowed-paths "ops/kernel/**" \
  --ledger campaigns/<name>/ledger.jsonl \
  --measured skills/sm120-hardware/reference/measured.md \
  --baseline-tier production_engine \
  --json

# 6. 导出动态 HTML5/PDF 报告（自动跳过无数据的空章节）
uv run kf report \
  --measured skills/sm120-hardware/reference/measured.md \
  --ledgers campaigns/<name>/ledger.jsonl \
  --sections auto \
  --lang zh \
  --out-pdf reports/local/report.pdf
```

## 实机硬件标定数据

下图与数据均由 `kf calibrate` 在实机上生成并写入仓库内 `measured.md`，不包含手填估算值。

![实机硬件标定上限](docs/assets/hardware_ceilings.png)

<!-- BEGIN:KF_MEASURED -->
- **NVIDIA GeForce RTX 5090（`SM120`，CUDA `13.5`，驱动 `621.47`，锁频 `2910 / 14001 MHz`）** — [`skills/sm120-hardware/reference/measured.md`](skills/sm120-hardware/reference/measured.md)：
  - `170` 个 SM，`101,376 B` opt-in 共享内存/CTA，`96 MiB` L2 缓存
  - DRAM 读带宽：`1,702.89 GB/s`（`ldg_sweep`，占理论 `1,792.13 GB/s` 的 `95.0%`）；TMA 1-D 读：`1,719 GB/s`（WSL2，`95.9%`）；TMA 2-D：`1,686 GB/s`
  - `mma.sync` 峰值算力：FP4（`MXF4NVF4`）`1,557.26 TFLOPS`，FP8（`MXF8F6F4`）`783.77 TFLOPS`，BF16 `252.58 TFLOPS`，FP32 FMA `99.78 TFLOPS`
  - 空核启动耗时：CUDA Graph `0.688 us`，Eager `4.753 us`
- **Apple M3 Ultra（`80` 核 GPU，`512 GiB` 统一内存，Metal 4，macOS `27.3.1`）** — [`skills/apple-metal-hardware/reference/measured.md`](skills/apple-metal-hardware/reference/measured.md)：
  - SLC 缓存内峰值：读 `8,402.96 GB/s`，拷贝 `12,064.51 GB/s`；在 `32 MiB` 到 `64 MiB` 出现 `-59.94%` 带宽下降
  - 主内存（`>= 256 MiB`）：读 `686.10 GB/s`，拷贝 `665.10 GB/s`，Triad `671.51 GB/s`
  - `simdgroup_multiply_accumulate`：FP16 `27.62 TFLOPS`，BF16 `27.54 TFLOPS`，FP32 `26.18 TFLOPS`（标量 FP32 FMA 为 `12.34 TFLOPS`）
- **AMD ROCm/HIP** — [`skills/amd-rocm-hardware/reference/measured.md`](skills/amd-rocm-hardware/reference/measured.md)：
  - **状态：** 代码与宿主单测通过；**尚待 AMD 实机标定**。
<!-- END:KF_MEASURED -->

## 微核函数实测结果（注明基线等级）

![微核函数实测对比](docs/assets/verified_benchmarks.png)

`kf verify` 与报告使用三种基线等级标签：
- `upstream_sota`：对比未经修改的最新上游库或主流推理引擎（如上游 MLX、vLLM、SGLang、FlashInfer）。
- `production_engine`：对比现有可运行推理引擎中的实际算子。
- `self_probe`：对比本仓库内自写的独立微探针基线。

本地账本记录的结果摘要：
- **CUDA FP8 ViT 注意力（`vision_attention_fp8.cuh`，`production_engine`）**：`522.16 -> 416.41 us`（3 轮交替 `1.254x`；上游 `14/14` 正确性测试通过）。已合并至 `Lena-Lyn/lumenfold`（`3ce8d58`）。
- **CUDA NVFP4 窗口 GEMM（`nvfp4_window_gemm.cuh`，`production_engine`）**：`80.70 -> 66.94 us`（3 轮交替 `1.206x`；账本 `81.03 -> 66.71 us`；`cupti_verified=true`、`rebind_verified=true`、`holdout=PASS`）。已合并至 `Lena-Lyn/lumenfold`（`3ce8d58`）。
- **CUDA GQA 解码 W24（`gqa_attention_decode_d128_g16_w24.cuh`，`production_engine`）**：`47.74 -> 31.32 us`（3 轮交替 `1.524x`；`cupti_verified=true`、`rebind_verified=true`、`holdout=PASS`）。已合并至 `Lena-Lyn/lumenfold`（`3ce8d58`）。
- **CUDA 稀疏 Tensor Core 注意力（`sdsa_attend_tc.cuh`，`production_engine`）**：`94.41 -> 35.13 us`（微核 `2.687x`；账本 `94.14 -> 35.13 us`；一致性测试 `0 FAILED`）。**全模型端到端已拒收**：2 轮 `basalt-bench.exe` 导致 `tg_conv` `367 -> 339 tok/s`（`-7.6%`）、`tg_prose` `347 -> 327 tok/s`（`-5.8%`）、`pp65536`（`-1.1%`）与 `pp131072`（`-1.4%`）倒退。已完整回退，未部署。
- **Metal 4 稀疏打包注意力（`oMLX` `0.8.10.dev1` DeepSeek-V4.1 `steel_packed_sparse_attention.h`，`upstream_sota`，仅单算子实调）**：直接对比 `/Applications/oMLX.app` 原厂公证版 `omlx_attention_kernels.metallib`（5 轮交替，`rel_l2=6.69e-5..9.47e-5`，`max_abs<=0.00391`，未改动的上游舍入验证 **`3/3 PASS`**，`ratio=0.0133..0.0278 < 0.2`）：**`qL=64` 打包 KV（`unpack_kv=False`）几何平均 `1.613x`**（`q64_w4k`：`1777.63 -> 1040.58 us`，`1.708x`；`q64_w16k`：`1641.38 -> 1078.46 us`，`1.522x`），**真实 `qL=512..2048` prefill（`unpack_kv=True`）在 `qL=2048` 仅 `1.041x`**（`q512_w4k`：`3727.90 -> 3574.90 us`，`1.043x`；`q2048_w2k`：`11826.62 -> 10899.75 us`，`1.085x`；`q2048_w8k`：`12188.75 -> 11981.17 us`，`1.017x`；`q2048_w32k`：`12955.04 -> 12663.87 us`，`1.023x`）。**口径更正：** 此前记录的 `1.810x` 仅在本地编译基线下测了 `qL=64..256` 打包 KV；真实单 token 解码（`length <= 8`）走的是 `fused_attention.py`/`decode_fused.py`，不经过此算子。**结论：真实 prefill 块基本持平（约 `1.04x`），尚未完成全模型端到端验证**（当时 Mac 在线 `oMLX` 占用 `359.5/512 GB` 内存；未改动 `/Applications/oMLX.app`）。另测试的 3 个单遍 `UnpackedKV=true` 方案（`16x520_h1`、`dc64_h1`、`dc128_h1`）因寄存器/栈溢出均倒退（`0.27–0.69x`）。
- **如实记录的 `no_gain` 与天花板结果（未部署）：**
  - **Metal 4 上游 MLX Q4/Q8 向量矩阵乘（`affine_qmv_fast`）**：空闲同窗 3 轮交替 A/B 实测 `61.09 -> 61.38 us`（`0.9953x`）；上游 MLX 已跑出 `655.34 GB/s`，达 M3 Ultra 实测 DRAM 读上限 `686.10 GB/s` 的 `95.5%`。
  - **Metal 4 `oMLX` `qmm` 与 `gdn`**：各轮均无净收益（已拒收并回退）。
  - **Splash 1.9.3**：已记录原生基线（`q4k 14336x4096 R1=52.6 us`；`MoE 2048x512 256E top8 decode=208 GB/s`）；在线 HTTP `mf verify` 返回 `401 authentication_error`（未探测凭据），单文件编译 `moe_gguf.metal` 超过 35s 检查上限。

## 端到端服务实测与微核裁决

![端到端服务验证与多引擎裁决](docs/assets/e2e_and_mac_results.png)

RTX 5090 受控 3 轮 `T=0.0` 端到端 A/B（`Lena-Lyn/lumenfold`，`55eaf18` vs 合并版 `3ce8d58`，全思考、零截断，`kv_capacity_tokens=2,064,384`，`prefill_graph_capture_failures=0`，6/6 捞针全中）：

| 指标 | 原版 `55eaf18` | 合并版 `3ce8d58` | 中位数变化 |
| --- | ---: | ---: | ---: |
| `conv_t0` 解码 (tok/s) | 320.3 | 349.0 | +9.0% |
| `struct_t0` 解码 (tok/s) | 420.0 | 455.4 | +8.4% |
| `agent_t1` 工具调用解码 (tok/s) | 837.6 | 896.4 | +7.0%（哈希完全一致 `0822e8a43dff6642`） |
| `32K`（~48K–51K tok）捞针解码 (tok/s) | 484.9 | 577.9 | +19.2%（`pp` +0.6%） |
| `64K`（~97K–106K tok，变长）捞针解码 | 452.2 | 392.7 | -13.2%（44 次 disk spill，样本 `[482.1, 392.7, 350.7]`） |
| `79.5K` 固定 prompt 复核（`cached=0`，单次 1 spill） | `pp` 11458.6 / `tg` 412.7 | `pp` 11494.0 / `tg` 419.7 | `pp` +0.3% / `tg` +1.7% / `TTFT` -0.3%（3/3 哈希完全一致） |
| 并发 `B=4` `sum_decode` / `TTFT p50` | 754.7 / 79.40 ms | 795.6 / 73.41 ms | +5.4% / -7.5% |
| 并发 `B=4` `agg_e2e` (tok/s) | 687.0 | 629.7 | -8.3%（长尾输出长度波动：13.3K–15.5K vs 12.9K–13.8K） |
| 视觉 1080p 新鲜 TTFT / 解码 | 461.27 ms / 335.9 | 449.36 ms / 352.7 | -2.6% / +5.0%（最大框选误差 2px vs 3px） |
| 视觉 720p 新鲜 TTFT / 解码 | 272.79 ms / 325.9 | 306.46 ms / 326.1 | +12.3%（样本区间重叠）/ +0.1%（误差 1px） |

此前受采样与冷启动噪声影响的单轮对比表已被上述 3 轮 `T=0.0` 受控数据取代，完整逐轮原始样本见 [`Lena-Lyn/lumenfold`](https://github.com/Lena-Lyn/lumenfold)。

## 双系统拓扑（可选，40 Gbps USB4/TB5）

当 Linux/WSL2 计算环境与 Windows 宿主共用一张显卡时：
- `primary_executor`（`ssh_linux`）负责 Linux/WSL2 编译与运行。
- `control_executor`（`ssh_windows`）负责在 Windows 驱动上锁频/解锁，并在 WSL2 `/dev/dxg` 屏蔽性能计数器时回退至 Windows `ncu.exe`。
- 通过 `40 Gbps` USB4/TB5 直连链路验证。模板见 [`profiles/examples/remote-usb4-dual-os.yaml`](profiles/examples/remote-usb4-dual-os.yaml)。

## 文档目录

- [`docs/deployment.md`](docs/deployment.md) — 安装步骤与系统依赖
- [`docs/architecture.md`](docs/architecture.md) — 后端抽象、验证阶段与模块说明
- [`docs/hardware-calibration.md`](docs/hardware-calibration.md) — CUDA、Metal、ROCm 标定探针
- [`docs/creating-adapters.md`](docs/creating-adapters.md) — 接入其他推理引擎
- [`docs/judge-security.md`](docs/judge-security.md) — 隔离执行、私有盲测集与防作弊检查
- [`docs/new-model-pipeline.md`](docs/new-model-pipeline.md) — 接入新模型算子

## 开发与验证

```bash
uv run ruff check src tests scripts
uv run pytest -v
bash scripts/bootstrap.sh --check-only
```

根据本地实测文件重新生成 README 图片：

```bash
uv run python scripts/generate_readme_assets.py
```

## 许可与致谢

本项目基于 [Apache License 2.0](LICENSE) 许可开源。引用自 [`NVlabs/kda`](https://github.com/NVlabs/kda) 的方法论说明见 [NOTICE](NOTICE)，仓库规范见 [CONTRIBUTING.md](CONTRIBUTING.md)。
