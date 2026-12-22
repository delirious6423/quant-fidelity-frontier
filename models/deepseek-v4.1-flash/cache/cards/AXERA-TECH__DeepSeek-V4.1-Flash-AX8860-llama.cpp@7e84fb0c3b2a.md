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
  - speculative-decoding
  - dspark
  - axshmem
  - neulink
  - ced
---

# DeepSeek-V4.1-Flash on 4×AX8860 (`llama.cpp` + `ggml-axera` · Wave-8 Round 1)

在 **4×AX8860**（PCIe 多卡 NPU + AXCL 3.1.0 + 4 进程 AXSHMEM 图内 NeuLink AllReduce）上使用纯静态 C++ `llama.cpp`（`ggml-axera` 多芯后端）运行 **DeepSeek-V4.1-Flash（官方 ModelOpt NVFP4）**：全链路采用 **Pure TP4 Attention + `TP4-MoE-v2`（40L 融合为 12 Super-Blocks，零 `libaxccl`）**、**MXFP8-G32 LM-Head**、**On-Chip RoPE + `T=5` 片上 Top-256 3 层 DSpark MTP + N-gram（`K≤7`）无损投机解码**，以及面向 64K 长上下文的 **官方 CED 20L + P0 SP4（`2×256` Replicated 64-Head）+ P1 100% 片上 OCM 驻留跨专家 `T=2048` MoE**。开箱即带 **OpenAI 兼容服务** 与 **LaTeX 公式 + 代码高亮内置 Web 体验台**。

Run **DeepSeek-V4.1-Flash (Official ModelOpt NVFP4)** on **4×Axera AX8860** NPU cards via static C++ `llama.cpp` (`ggml-axera`), featuring **Pure TP4 Attention + `TP4-MoE-v2` 12 Super-Blocks** (in-graph AXSHMEM NeuLink AllReduce, zero `libaxccl`), **MXFP8-G32 LM-Head**, **On-Chip RoPE + `T=5` On-Chip Top-256 3-layer DSpark MTP + N-gram (`K≤7`) lossless speculative decoding**, and **64K Official CED 20L + SP4 (`2×256` Replicated 64-Head) + 100% OCM-Resident Cross-Expert `T=2048` MoE**, complete with an **OpenAI-compatible server** and a **built-in LaTeX + syntax-highlighted Web Chat UI**.

## 上游模型权重链接 / Upstream Model Weights (Not Bundled)

本仓库仅托管轻量运行资产（静态二进制、零张量 GGUF Tokenizer 外壳、Strict-AOT 4K/64K `.axmodel` 核、Web UI 与一键启动脚本），**不重复托管 476 GB 官方权重**。请直接从 Hugging Face 官方仓库下载未修改的原版权重：

This repository hosts only lightweight runtime artifacts (static binaries, zero-tensor GGUF tokenizer shells, Strict-AOT 4K/64K `.axmodel` kernels, Web UI, and launch scripts) and **does not redistribute the 476 GB upstream safetensors weights**:

- **官方 ModelOpt NVFP4 权重（本引擎直接加载 / Recommended）**：
  - **[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)** (`MIT`)
- **官方基础模型卡片 / Upstream Base Model**：
  - **[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)** (`MIT`)

> 启动时，`ggml-axera` 通过零 `mmap` `pread` + 多线程 AVX2 在 4 个独立进程中并行直接加载官方 NVFP4 safetensors 权重，4 卡 40 层冷启动装载约 **`~135 s`**。

## 硬件频点与实测性能（Wave-8 Round 1）/ Hardware Clocks & Measured Performance

- **硬件与频点标定（`axcl-smi 3.1.0 info` 实测）**：
  - **宿主机 / Host**：x86-64 Linux（AVX2+FMA、`glibc >= 2.34`，Ubuntu 22.04+；建议 Host RAM ≥ 64 GB）
  - **加速卡 / Accelerators**：**4×AX8860** PCIe `Gen4×4` · **NPU 计算主频 `1000 MHz (1.0 GHz)`** · **`NPU_C2C / SHARE_OCM 1000 MHz`** · **`FDTHR_DDR 1200 MHz`** · **LPDDR5X `7496 Mbps`**（单芯峰值 **`239.9 GB/s`**，4 芯聚合峰值 **`959.5 GB/s`** ≈ `960.0 GB/s`）
  - **驱动与固件 / Driver & Firmware**：**AXCL `3.1.0` / 固件 `V0.13.1`**（仅依赖系统库 `libaxcl_engine.so`、`libaxcl_sys.so`，默认 `/usr/local/axhelix/lib`，**0 自定义 `.so`、0 `libaxccl`**）
- **核心架构亮点 / Wave-8 Architecture Highlights**：
  - **12 Super-Blocks + `TP4-MoE-v2`**：40 层主干合并为 12 个超级图（图内双缓冲 `SET_IMM` NeuLink AllReduce），消除 `EP4` 路由偏斜，4K 单路 Decode 相对 `EP4` 提升 `+15% ~ +26%`。
  - **P2 片上 RoPE + `T=5` MXFP8 片上 Top-256**：消除 Host CPU RoPE，MTP 头 D2H 流量削减 **`42×`**（`323 KB → 7.7 KB`），Host Markov 扫描削减 `126×`，并实现 `*_ar` 共享内存即时回收（**`SHM = 0`**）。
  - **64K 官方 CED 20L + P0 SP4 (`2×256`) + P1 片上 OCM 跨专家 `T=2048` MoE**：64K 长文本 Prefill 突破 **`1,452.09 t/s`**（首 32K **`1,542.24 t/s`**），**`100%` 大海捞针精确召回**。

### 1. Wave-8 Round 1 核心实测汇总（4×AX8860 · `1.0 GHz` NPU · `7496 Mbps` DDR）

| 核心场景 | 实测吞吐指标 | 实际带宽（4 芯 / 单芯） | **实测 DDR MBU** | Active CMM (单芯) | 精度与退出卫生 |
|---|---|---:|---:|---:|---|
| **4K `C=1` `SPEC=OFF`** (`T=1`) | **`39.52 – 40.73 t/s`**（`CODE_EDIT 40.73`） | `458.4 – 472.5` / `114.6 – 118.1 GB/s` | **`47.8% – 49.2%`** | `75,052 MiB` | `bad_utf8=0`, `[38×4] MiB`, `SHM=0` |
| **4K `C=1` `SPEC=ON k=5`**（默认） | **`53.20 – 57.41 t/s`**；`VERBATIM`（N-gram `K=7→T=8`）**`85.07 t/s`** | `515.1 – 593.6` / `128.8 – 148.4 GB/s` | **`53.7% – 61.8%`** | `76,969 MiB` | 接受率 `41.9% – 76.9%`, `ΔCMM=0 B` |
| **4K `C=1` `SPEC=ON k=3`** (`T=4`) | **`50.08 – 62.32 t/s`**（`CODE_EDIT 62.32`） | `515.3 – 535.0` / `128.8 – 133.7 GB/s` | **`53.7% – 55.7%`** | `76,972 MiB` | 接受率 `54.2% – 74.4%`, `ΔCMM=0 B` |
| **4K `C=1` `SPEC=ON k=7`** (`T=8`) | **`48.06 – 60.17 t/s`**（`MATH 60.17`）· `VERBATIM` **`85.07 t/s`** | `546.7 – 617.2` / `136.7 – 154.3 GB/s` | **`56.9% – 64.3%`** | `76,874 MiB` | 接受率 `42.9% – 76.9%`, `ΔCMM=0 B` |
| **4K `C=4` `SPEC=OFF`** (`T=4/8`) | 聚合 **`81.76 t/s`** · 单路 **`20.44 t/s`** · Wall `68.96 t/s` | `547.8` / `136.9 GB/s` | **`57.1%`** | `75,052 MiB` | `bad_utf8=0`, `ΔCMM=0 B`, `SHM=0` |
| **4K `C=4` `SPEC=ON k=5`** | 聚合 **`66.73 t/s`** · 单路 **`16.68 t/s`** · Wall `55.36 t/s` | `453.3` / `113.3 GB/s` | **`47.2%`** | `76,969 MiB` | `57.9%` 接受率, `bad_utf8=0`, `SHM=0` |
| **4K `C=8` `SPEC=OFF`** (`T=8`) | 聚合 **`118.73 t/s`** · 单路 **`14.84 t/s`** · Wall `99.46 t/s` | **`605.5` / `151.4 GB/s`** | **`63.1%`** *(MBU 峰值)* | `75,052 MiB` | `bad_utf8=0`, `ΔCMM=0 B`, `SHM=0` |
| **4K `C=8` `SPEC=ON`**（`k=0→T=8`） | 聚合 **`100.40 t/s`** · 单路 **`12.55 t/s`** · Wall `86.78 t/s` | `512.0` / `128.0 GB/s` | **`53.3%`** | `76,969 MiB` | 自适应退回, `bad_utf8=0`, `SHM=0` |
| **64K `CED=1 SP4`** (`64,850 tok`) | Prefill **`1,452.09 t/s`**（首 32K **`1,542.24 t/s`**）· Decode **`27.75 t/s`** | `127.6` / `31.9 GB/s` | **`13.3%`** *(MFU-bound)* | `78,266 MiB` | **`100%` Needle Recall**, `SHM=0` |

> **实际 MBU 口径**：$\text{MBU} = \frac{\text{4 芯实测有效带宽 (GB/s)}}{960.0\ \text{GB/s}} \times 100\%$，按官方 ModelOpt NVFP4-G16 单步精确访存量核算（`T=1: 11.6 GB`、`k=3: 26.8 GB`、`k=5: 31.9 GB`、`k=7: 35.8 GB`、`C=8: 40.8 GB`）。

## 目录结构 / Repository Structure

```text
DeepSeek-V4.1-Flash-AX8860-llama.cpp/
├── dsv41_shell_4k.gguf                       # 4K 零张量 GGUF Tokenizer 外壳 (5.1 MB)
├── dsv41_shell_256k_v41.gguf                 # 64K/256K 零张量 GGUF Tokenizer 外壳 (5.1 MB)
├── deepseek-ai-DeepSeek-V4.1-Flash.jinja     # 官方 DeepSeek-V4.1-Flash Chat 模板
├── WEIGHTS.md5                               # GGUF 外壳与模板 MD5 校验清单
├── SHA256SUMS                                # 二进制、脚本与清单 SHA-256 校验清单
├── BIN_COMMIT                                # 静态二进制对应 llama.cpp commit (4bdd17ab1)
├── KERNELS_COMMIT                            # NPU 算子对应 ax-dsl-kernels commit (213fbc2)
├── LICENSE                                   # MIT License
├── NOTICE                                    # 第三方组件与上游权重声明
├── README.md
├── run.sh                                    # POSIX (/bin/sh) 一键启动脚本 (4K / 64K / CLI)
├── bench.sh                                  # C=1/2/4/8 并发性能复现脚本
├── web_ui/
│   └── index.html                            # 内置现代 Web 体验台（LaTeX 公式 + 代码高亮 + 实时打点）
├── bin/
│   ├── llama-server                          # 静态裁剪 x86-64 服务端 (20 MB, 0 自定义 .so)
│   └── llama-cli                             # 静态裁剪 x86-64 命令行工具 (20 MB, 0 自定义 .so)
├── kernels/                                  # Wave-8 4K 官方 NVFP4 TP4-MoE-v2 12 Super-Block Strict-AOT 核
│   ├── *.axmodel / *.patch_table.txt         # 精简仅保留 Wave-8 4K 实际加载的核与修补表（已剔除 169 个旧核）
│   ├── manifest.json                         # 287 条目 SHA-256 强校验清单
│   └── kernels.md5                           # 完整核与修补表 MD5 校验清单
└── kernels_64k/                              # Wave-8 64K CED=1 SP4 + P1 OCM Cross-Expert MoE Strict-AOT 核
    ├── *.axmodel / *.patch_table.txt         # 精简仅保留 Wave-8 64K 实际加载的核与修补表（已剔除 155 个旧核）
    ├── manifest.json                         # 191 条目 SHA-256 强校验清单
    └── kernels.md5                           # 完整核与修补表 MD5 校验清单
```

> `bin/` 下可执行文件均以 `-DBUILD_SHARED_LIBS=OFF` 静态链接并 `strip`（20 MB），`readelf -d` 仅依赖宿主机标准库（`GLIBC <= 2.34`）与 AXCL 系统库（`libaxcl_engine.so`、`libaxcl_sys.so`），不含任何自定义 `.so` 与软链接。

## 下载与快速开始 / Download & Quick Start

### 1. 下载本发布仓库与官方权重 / Download Release & Official Weights

```sh
hf download UOPiceman/Deepseek-V4.1-flash-AX8860-llama.cpp --local-dir DeepSeek-V4.1-Flash-AX8860-llama.cpp
cd DeepSeek-V4.1-Flash-AX8860-llama.cpp
hf download nvidia/DeepSeek-V4.1-Flash-NVFP4 --local-dir ./DeepSeek-V4.1-Flash-NVFP4
```

### 2. 一键启动 OpenAI 服务与内置 Web 体验台 / Launch Server & Built-in Web UI

```sh
# 1) 启动 4K 极速交互服务 + 内置公式/代码高亮 Web UI（浏览器直访 http://<host>:8000/）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -s 8000

# 2) 启动 64K 长上下文 CED=1 SP4 服务（1,452 t/s Prefill, 100% Needle Recall）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 CONTEXT=64k sh run.sh -s 8000

# 3) 可选：关闭投机解码跑 4K C=8 极限聚合吞吐（118.73 t/s, 63.1% MBU）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 NP=8 DSPARK=0 NGRAM=0 sh run.sh -s 8000

# 4) 可选：复现 C=1/2/4/8 并发基准或单次命令行推理
sh bench.sh http://127.0.0.1:8000 128
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh "Solve x^3 - 6x^2 + 11x - 6 = 0" 128
```

## 校验与卫生 / Verification & Hygiene

- **Strict-AOT 零在线编译**：4K（287 条目）与 64K（191 条目）均经 `manifest.json`（SHA-256）严格校验，零历史冗余核。
- **零显存与共享内存泄漏**：优雅退出后 4 卡 `CMM = [38, 38, 38, 38] MiB`（`ΔCMM = 0 B`），`/dev/shm` 残留 `0`，`bad_utf8 = 0`。
- **完整校验命令**：
  ```sh
  sha256sum -c SHA256SUMS
  md5sum -c WEIGHTS.md5
  (cd kernels && md5sum -c kernels.md5)
  (cd kernels_64k && md5sum -c kernels.md5)
  ```

## 源码 / Sources

- `llama.cpp`: [UOPiceman/llama.cpp](https://github.com/UOPiceman/llama.cpp/tree/opt/dsv41-p4-supergraph) (`opt/dsv41-p4-supergraph` @ `4bdd17ab1`, tag `wave8-r1`; upstream [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp))
- `ax-dsl-kernels`: [UOPiceman/ax-dsl-kernels-fork](https://github.com/UOPiceman/ax-dsl-kernels-fork/tree/opt/dsv41-p4-supergraph) (`opt/dsv41-p4-supergraph` @ `213fbc2`, tag `wave8-r1`; upstream [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels))

## 许可协议 / License

本项目发布包、上游模型权重（[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)、[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)）及 `llama.cpp` 均遵循 **MIT License**，详见 `LICENSE` 与 `NOTICE`。

## 更新 / Changelog

- **2026-12-22（Wave-8 Round 1）**：全面升级官方 ModelOpt NVFP4 `TP4-MoE-v2` 12 Super-Block + P0 SP4 (`2×256` Replicated 64-Head) + P1 100% OCM 驻留跨专家 `T=2048` MoE + P2 片上 RoPE & `T=5` MXFP8 Top-256（`llama.cpp` `4bdd17ab1` + `ax-dsl-kernels` `213fbc2`，标签 `wave8-r1`）；新增精简 `kernels_64k/` 长文本包与内置 LaTeX/代码高亮 `web_ui/index.html`；4×AX8860 (`1.0 GHz` NPU · `7496 Mbps` DDR) 实测 `4K C=1 SPEC=OFF 40.73 t/s`、`SPEC=ON VERBATIM 85.07 t/s (53.32 ms)`、`C=8 OFF 118.73 t/s (63.1% MBU)`、`64K CED=1 SP4 1,452.09 t/s (首 32K 1,542.24 t/s, 100% Recall)`，全量退场 `ΔCMM=0 B / SHM=0`。
- **2026-12-20**：单层全融合（`Attn + NL_even + MoE + NL_odd`）+ 精确维度与打包 DMA 发行包（`llama.cpp` `424cb3f63` + `ax-dsl-kernels` `26ac07f`）。
