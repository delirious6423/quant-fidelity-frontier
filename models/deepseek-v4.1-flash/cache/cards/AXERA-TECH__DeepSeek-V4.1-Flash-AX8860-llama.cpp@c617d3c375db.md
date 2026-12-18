---
license: mit
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash
  - nvidia/DeepSeek-V4.1-Flash-NVFP4
library_name: llama.cpp
pipeline_tag: text-generation
language:
  - zh
  - en
tags:
  - axera
  - ax8860
  - llama.cpp
  - deepseek-v4.1-flash
  - moe
  - nvfp4
  - mxfp4
  - speculative-decoding
  - dspark
---

# DeepSeek-V4.1-Flash on 4×AX8860 (`llama.cpp` + `ggml-axera`)

在 **4×AX8860**（PCIe 多卡 NPU + AXCL 3.1.0 + 原生硬件 C2C AllReduce）上使用纯静态 C++ `llama.cpp`（`ggml-axera` 多芯后端）运行 **DeepSeek-V4.1-Flash**：40 层 MLA + SWA-128 + CSA2 稀疏注意力 + 384 专家 MoE（EP4 每芯 96 专家，`top_k=6`）+ 4-stream mHC，集成模型原生 **3 层 DSpark MTP + AVX2 低秩 Markov + CPU N-gram 无损投机解码**、**Wave-3 多并发（`-np 1..8`）** 与 **OpenAI 兼容服务**。

Run **DeepSeek-V4.1-Flash** (40-layer MLA + SWA-128 + CSA2 sparse attention + 384-expert MoE with EP4, 4-stream mHC) on **4×Axera AX8860** NPU cards via static C++ `llama.cpp` (`ggml-axera` multi-chip AXCL backend), featuring native **3-layer DSpark MTP + AVX2 low-rank Markov + CPU N-gram lossless speculative decoding**, **Wave-3 multi-concurrency (`-np 1..8`)**, and an **OpenAI-compatible HTTP server**.

## 上游模型权重链接 / Upstream Model Weights (Not Bundled)

本仓库仅托管轻量运行资产（静态二进制、5.1 MB 零张量 GGUF Tokenizer 外壳、Strict-AOT `.axmodel` 核与一键启动脚本），**不重复托管 476 GB 官方权重**。请直接从 Hugging Face 官方仓库下载未修改的原版权重：

This repository hosts only lightweight runtime artifacts (static binaries, 5.1 MB zero-tensor GGUF tokenizer shell, Strict-AOT `.axmodel` kernels, and launch scripts) and **does not redistribute the 476 GB upstream safetensors weights**. Download the unmodified official weights directly from Hugging Face:

- **官方 NVFP4 权重（本引擎直接加载 / Recommended, loaded directly by `ggml-axera`）**：
  - **[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)** (`MIT`)
- **官方基础模型卡片 / Upstream Base Model**：
  - **[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)** (`MIT`)

> 启动时，`ggml-axera` 通过零 `mmap` `pread` + 12 线程 AVX2 `PSHUFB` 将官方 NVFP4 safetensors 权重实时无损解包为 AX8860 原生 MXFP4 / MXFP8（Native 模式 100% 无损），4 卡 40 层冷启动加载约 **`152–167 s`**。

## 实测性能与 MBU 利用率 / Measured Performance & MBU

- **硬件与软件平台 / Hardware & Software**：
  - **宿主机 / Host**：x86-64 Linux（需 AVX2+FMA、`glibc >= 2.38`，如 Ubuntu 24.04；建议 Host RAM ≥ 64 GB）
  - **加速卡 / Accelerators**：**4×AX8860** PCIe 多卡（实测 LPDDR5X **`7496 Mbps`**，非满频 8533 Mbps；单芯理论带宽 `239.87 GB/s`，4 芯合计 `959.49 GB/s`；每卡 120 GiB CMM，Native 稳态占用 **`~75 GiB/卡`**）
  - **驱动与固件 / Driver & Firmware**：**AXCL `3.1.0` / 固件 `V0.13.0`**（含 `libaxcl_engine.so`、`libaxcl_sys.so`、`libaxccl.so`，默认位于 `/usr/local/axhelix/lib`，可通过 `AXCL_LIB_DIR` 覆盖），2-Hop 原生硬件 In-Place C2C AllReduce（40 层合计 **`7.75 ms`**）
- **投机解码方案 / Speculative Decoding**：
  - 模型原生 **3 层 DSpark MTP**（`mtp.0/1/2`）+ **AVX2 Top-K 低秩 Markov Bigram Head**（`rank=256`, `TopK=1024`, `0.44 ms`）+ **CPU N-gram** 混合无损投机解码（`--spec-type draft-dspark --spec-draft-n-max 5`），并发自适应草稿宽度 `K(C) = [5, 5, 3, 3]` + 硬件事务 `carry_pool` 零重放机制。
- **测试口径 / Measurement Setup**：
  - 真实 476 GB 权重 + 真实 3 层 DSpark，贪心解码（`temperature=0.0`），HTTP SSE 端到端实测，默认上线配置 `4K/slot × 8 slots = 32K` 上下文（`-np 8 --kv-unified`）。
  - MBU 按均匀路由期望激活专家数核算（`有效访存带宽 ÷ 959.49 GB/s`；真实文本存在路由热点偏斜时实际 MBU 约偏低 `5%–10%`）。

### 1. 主推版本：Native（100% 无损混合精度，Attention/Shared MXFP8 + mHC/Router BF16 + MoE MXFP4）

| 并发 / Concurrency | 投机档位 `K(C)` | 单路 Decode 速度 / Per-User | 合计吞吐 / Aggregate | 平均首字 TTFT | 40L 主干单步 | 主干前向 MBU（端到端 MBU） |
|---|:---:|---:|---:|---:|---:|---:|
| **`C = 1`**（4 领域 192 tok 均值） | `K = 5` (`T=8`) | **`27.26 tok/s`**（区间 `18.7–35.1`） | **`27.26 tok/s`** | `~0.31 s` | `78.2 ms` (`12.78 t/s` 非投机) | **`66.9%`** (`62.2%`) |
| **`C = 1`**（数学 / 高命中峰值） | `K = 5` (`T=8`) | **`42.63–43.88 tok/s`**（`τ ≈ 3.7–3.8`） | **`42.6–43.9 tok/s`** | **`0.308 s`** | `78.2 ms`（净加速 **`3.3×–3.4×`**） | **`66.9%`** (`62.2%`) |
| **`C = 2`** | `K = 5` (`T=16`) | **`25.02 tok/s`** | **`50.05 tok/s`** | **`0.523 s`** | `112.0 ms` | **`68.8%`** (`63.9%`) |
| **`C = 4`** | `K = 3` (`T=16`) | **`15.25 tok/s`**（单路峰 `16.40`） | **`60.98 tok/s`** | **`0.988 s`** | `131.4 ms` | **`70.2%`** (`65.6%`) |
| **`C = 8`** | `K = 3` (`T=32`) | **`9.88 tok/s`**（单路峰 `11.06`） | **`79.05 tok/s`** | **`1.447 s`** | `195.0 ms` | **`74.0%`** (`68.8%`) |

- **Prefill（`4K` 以内冷启动与多轮 Prefix 复用）**：2K–2.7K 冷启动 Prefill（`T=32` 档）实测 **`189–191 tok/s`**；1.2K–1.6K 多轮 Prefix KV 命中 TTFT **`0.15–0.35 s`**。
- **长上下文算子级真机验证（两阶段 `C2F` 稀疏索引）**：在同机 4×AX8860（7496M）真权重实测中，两阶段 `C2F` 稀疏索引使 **`32K / 64K / 128K / 256K`** 下 40 层 Attention 耗时恒定在 **`41.51–41.64 ms`**（零衰减，单路 256K KV+Index 显存仅 **`0.98 GiB/卡`**）；当前 `llama-server` 发行二进制默认配置 `4K/slot × 8 = 32K`，`C2F` 长上下文调度将在后续版本合入 C++ 服务端。

### 2. 实验选项：4-bit MXFP4（`PRECISION=mxfp4`，`kernels_mxfp4/`）

| 并发 / Concurrency | 单路 Decode / Per-User | 合计吞吐 / Aggregate | 平均首字 TTFT | 40L 主干单步 | 主干前向 MBU |
|---|---:|---:|---:|---:|---:|
| **`C = 1`**（4 领域均值 / 数学峰值） | **`33.30`** / 峰 **`50.50 tok/s`** | **`33.3–50.5 tok/s`** | `0.285 s` | `62.9 ms` (`15.90 t/s` 非投机) | `64.0%` |
| **`C = 2`** | **`31.20 tok/s`** | **`62.39 tok/s`** | `0.447 s` | `95.0 ms` | `68.4%` |
| **`C = 4`** | **`15.55 tok/s`**（单路峰 `17.10`） | **`62.19 tok/s`** | `0.780 s` | `118.0 ms` | `67.9%` |
| **`C = 8`** | **`10.49 tok/s`**（单路峰 `11.80`） | **`83.93 tok/s`** | `1.365 s` | `183.0 ms` | `72.3%` |

> **质量边界说明 / Precision Note**：`PRECISION=mxfp4` 直接以无校准 RTN 方式将 Attention Dense 与 mHC 压缩至 4-bit，在常见问答、数学及 `C=1..8` 并发上吞吐更高，但在复杂长代码重构（`CODE_EDIT`）场景存在 PTQ 重复退化风险。**生产无损上线强烈推荐使用默认 `PRECISION=native`**。

## 目录结构 / Repository Structure

```text
DeepSeek-V4.1-Flash-AX8860-llama.cpp/
├── dsv41_shell_4k.gguf         # 零张量 GGUF Tokenizer 与元数据外壳 (5.1 MB)
├── WEIGHTS.md5                 # dsv41_shell_4k.gguf MD5 校验值
├── SHA256SUMS                  # 脚本、清单与静态二进制 SHA-256 校验清单
├── BIN_COMMIT                  # 静态二进制对应的 llama.cpp commit (d269b7dc0)
├── KERNELS_COMMIT              # NPU 算子对应的 ax-dsl-kernels commit (c9c5890)
├── LICENSE                     # MIT License
├── NOTICE                      # 第三方组件与上游权重声明
├── README.md
├── run.sh                      # POSIX (/bin/sh) 一键启动脚本 (Server / CLI / WebUI)
├── bench.sh                    # C=1/2/4/8 并发性能复现脚本
├── webui_proxy.py              # 轻量零依赖流式 Web Chat UI 代理
├── bin/
│   ├── llama-server            # 静态编译 x86-64 OpenAI 兼容服务端 (0 自定义 .so)
│   └── llama-cli               # 静态编译 x86-64 命令行工具 (0 自定义 .so)
├── kernels/                    # Native 100% 无损 Strict-AOT NPU 核 (默认)
│   ├── *.compiled.axmodel      # 136 个预编译 4 核 AX8860 .axmodel (约 161 MB)
│   ├── manifest.json           # 136 条目 SHA-256 强校验清单
│   └── kernels.md5             # 136 个 .axmodel MD5 校验清单
└── kernels_mxfp4/              # 可选实验态 4-bit MXFP4 NPU 核 (PRECISION=mxfp4)
    ├── *.compiled.axmodel      # 124 个预编译 4 核 AX8860 .axmodel (约 70 MB)
    ├── manifest.json           # 124 条目 SHA-256 强校验清单
    └── kernels.md5             # 124 个 .axmodel MD5 校验清单
```

> `bin/` 下可执行文件均以 `-DBUILD_SHARED_LIBS=OFF` 静态链接并 `strip`，仅依赖宿主机系统库与 AXCL 运行库（`libaxcl_engine.so`、`libaxcl_sys.so`），不含任何自定义 `.so` 与软链接。

## 下载与快速开始 / Download & Quick Start

### 1. 下载本发布仓库 / Download this repository

```sh
hf download UOPiceman/Deepseek-V4.1-flash-AX8860-llama.cpp --local-dir DeepSeek-V4.1-Flash-AX8860-llama.cpp
cd DeepSeek-V4.1-Flash-AX8860-llama.cpp
```

### 2. 下载官方 NVFP4 模型权重 / Download official NVFP4 weights

```sh
hf download nvidia/DeepSeek-V4.1-Flash-NVFP4 --local-dir ./DeepSeek-V4.1-Flash-NVFP4
```

### 3. 启动 OpenAI 兼容服务与 Web UI / Launch Server & Web UI

> HF 下载的文件默认不含执行权限，直接用 `sh run.sh` 调用即可（脚本会自动为 `bin/*` 补齐 `+x`）。

```sh
# 1) 启动 4 卡 Native 无损服务端（默认 8 并发、3L DSpark 投机解码、端口 8000）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -s 8000

# 2) 可选：在另一终端启动轻量 Web Chat UI（浏览器访问 http://<host>:8080/）
sh run.sh -w 8080 8000

# 3) 可选：复现 C=1/2/4/8 多并发性能基准
sh bench.sh http://127.0.0.1:8000 128

# 4) 可选：关闭投机解码对照（plain 模式）或体验 4-bit MXFP4 模式
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 DSPARK=0 sh run.sh -s 8000
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 PRECISION=mxfp4 sh run.sh -s 8000

# 5) 可选：单次命令行推理 / 交互对话
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh "17*23+45=?" 128
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -c
```

## 校验与稳定性 / Verification & Stability

- **零在线编译**：全部 `.axmodel` 均经 `manifest.json`（SHA-256）严格校验，运行期 100% Strict-AOT 命中。
- **0 B 显存泄漏**：4 卡优雅退出后 `axcl-smi` 实测 CMM 恒归基线 `[38, 38, 38, 38] MiB`。
- **多并发零串扰**：`C=1/2/4/8` 连续 8 路混合中/英/数学/代码并发压测全部语义完整、角色不串台、`bad_utf8 = 0`。
- **校验命令**：
  ```sh
  sha256sum -c SHA256SUMS
  md5sum -c WEIGHTS.md5
  (cd kernels && md5sum -c kernels.md5)
  ```

## 源码 / Sources

- `llama.cpp`: [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `axera-dev` (PR branch `UOPiceman:feat/deepseek-v4.1-flash` @ `59d99780b`)
- `ax-dsl-kernels`: [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels) `main` (PR branch `UOPiceman:feat/deepseek-v4.1-flash` @ `1b06cd1`)

## 许可协议 / License

本项目发布包、上游模型权重（[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)、[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)）及 `llama.cpp` 均遵循 **MIT License**，详见 `LICENSE` 与 `NOTICE`。

## 更新 / Changelog

- **2026-12-18**：首次发布 DeepSeek-V4.1-Flash 4×AX8860 `llama.cpp` Wave-3 发行包（`llama.cpp` `59d99780b` + `ax-dsl-kernels` `1b06cd1`），内置 Native 136 核与实验态 4-bit MXFP4 124 核 Strict-AOT 清单、原生 3 层 DSpark MTP + AVX2 Markov 投机解码、硬件 `carry_pool` 零重放、`--kv-unified` 反碎裂 8 路多并发及流式 Web Chat UI。
