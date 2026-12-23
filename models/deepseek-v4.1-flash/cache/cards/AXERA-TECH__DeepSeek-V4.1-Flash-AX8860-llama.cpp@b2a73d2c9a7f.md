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

# DeepSeek-V4.1-Flash on 4×AX8860 (`llama.cpp` + `ggml-axera` · Wave-9)

在 **4×AX8860**（PCIe 多卡 NPU + AXCL 3.1/3.2 + 4 进程 AXSHMEM 图内 NeuLink C2C 环网，**0 `libaxccl`**）上使用纯静态 C++ `llama.cpp`（`ggml-axera`）运行 **DeepSeek-V4.1-Flash（官方 ModelOpt NVFP4）**：
- **64K 单机 Hybrid-CED（Wave-9 旗舰）**：前 20L 挂载 EP4 影子权重跑 `SP4 (2×256) + Partial SP4 + P4c/P6 2-Stream C2C`，40L 主干保持 `TP4-MoE-v2` 12 Super-Block + `B1/B4/B8` MXFP8 片上 Top-256 3L DSpark MTP + N-gram（`K≤7`），**同进程兼得 `3,246 t/s` Prefill（64K E2E `3,028 t/s`）与 `85.13 t/s` K=7 Decode**。
- **4K 极速与高并发档位**：`TP4-MoE-v2` 12 Super-Block + `B1/B4/B8` MXFP8 Top-256 MTP，实测 `C=1 OFF 40.73 t/s`、`VERBATIM 85.07 t/s`、`C=8 OFF 118.73 t/s`。

Run **DeepSeek-V4.1-Flash (Official ModelOpt NVFP4)** on **4×Axera AX8860** NPU cards via static C++ `llama.cpp` (`ggml-axera`), featuring **Wave-9 64K Hybrid-CED (`3,246 t/s` Prefill + `85.13 t/s` K=7 Decode)**, **Partial SP4 + P4c/P6 2-Stream C2C**, **B1/B4/B8 MXFP8 On-Chip Top-256 3L DSpark MTP**, and a **built-in LaTeX + syntax-highlighted Web Chat UI**.

## 上游模型权重链接 / Upstream Model Weights (Not Bundled)

本仓库仅托管轻量运行资产（静态二进制、零张量 GGUF Tokenizer 外壳、精确裁剪 Strict-AOT 4K/64K `.axmodel` 核、Web UI 与一键启动脚本），**不重复托管 476 GB 官方权重**：

- **官方 ModelOpt NVFP4 权重（直接加载 / Recommended）**：[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4) (`MIT`)
- **官方基础模型 / Upstream Base Model**：[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`MIT`)

## 硬件频点与实测性能（Wave-9）/ Hardware Clocks & Measured Performance

- **实测平台**：4×AX8860 PCIe Gen4×4 · **NPU `1000 MHz (1.0 GHz)`** · **`C2C / SHARE_OCM 1000 MHz`** · **LPDDR5X `7496 Mbps`**（单芯 `239.9 GB/s`，4 芯聚合 `959.5 GB/s` ≈ 7500 Mbps 标尺）· AXCL `3.1.0 / 3.2.0`（0 自定义 `.so`、0 `libaxccl`）

| 档位 / 场景 | Prefill (tok/s) | TTFT | Decode (tok/s) | TPOT (ms/tok) | 退出与精度卫生 |
|---|---:|---:|---:|---:|---|
| **64K Hybrid-CED · 首 32K / 64K E2E** | **3,246.45 / 3,028.44** | **10.09 / 21.40 s** | `C=1 K=7` **85.13** (`CODE 68.10`) | **11.75 ms** | `bad_utf8=0`, `ΔCMM=0 B` |
| **64K Hybrid-CED · 4K / 8K / 32K E2E** | **1,522 / 1,928 / 2,899** | **2.74 / 4.35 / 11.05 s** | `C=1 OFF` **34.92 – 37.95** | **26.35 ms** | `100%` Needle Recall |
| **64K Partial SP4 (纯 EP4) · 首 32K / 64K E2E** | **3,279.12 / 3,040.05** | **9.99 / 21.32 s** | `C=1 K=7` **65.00** · `3×8` **80.20** | **15.38 ms** | `24/24 OK`, `ΔCMM=0 B` |
| **4K TP4 · `C=1` OFF / K=7 VERBATIM** | — | ~230 ms | **40.73 / 85.07** | **24.55 / 11.75 ms** | `bad_utf8=0`, `SHM=0` |
| **4K TP4 · `C=4` / `C=8` OFF** | — | — | 聚合 **81.76 / 118.73** | 单路 **48.9 / 67.4 ms** | `63.1% MBU`, `ΔCMM=0 B` |

## 目录结构 / Repository Structure

```text
DeepSeek-V4.1-Flash-AX8860-llama.cpp/
├── dsv41_shell_4k.gguf / dsv41_shell_256k_v41.gguf   # 零张量 GGUF Tokenizer 外壳
├── deepseek-ai-DeepSeek-V4.1-Flash.jinja             # 官方 Chat 模板
├── WEIGHTS.md5 / SHA256SUMS                          # 完整校验清单
├── BIN_COMMIT / KERNELS_COMMIT                       # 精确冻结版本 (840c31ab0 / 2111eb0)
├── LICENSE / NOTICE / README.md / README_EN.md
├── run.sh / bench.sh / web_ui/index.html
├── bin/ (llama-server, llama-cli)                    # 静态裁剪 x86-64 二进制 (20 MB)
├── kernels/                                          # 精简 4K TP4 + B1/B4/B8 MXFP8 Top-256 MTP (275 条目, 251 axmodel)
└── kernels_64k/                                      # 精简 Wave-9 64K Hybrid-CED (183 条目, 183 axmodel, 260 MB)
```

## 快速开始 / Quick Start

```sh
hf download UOPiceman/Deepseek-V4.1-flash-AX8860-llama.cpp --local-dir DeepSeek-V4.1-Flash-AX8860-llama.cpp
cd DeepSeek-V4.1-Flash-AX8860-llama.cpp
hf download nvidia/DeepSeek-V4.1-Flash-NVFP4 --local-dir ./DeepSeek-V4.1-Flash-NVFP4

# 1) 启动 64K Wave-9 Hybrid-CED 服务 + Web UI（3,246 Prefill + 85.13 Decode）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 CONTEXT=64k sh run.sh -s 8000

# 2) 启动 4K 低延迟 / 高并发服务（C=1..8 TP4）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -s 8000

# 3) 低显存 64K 纯 TP4 模式（省 ~22 GiB CMM）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 CONTEXT=64k HYBRID_EP4_LAYERS=0 sh run.sh -s 8000
```

## 校验与源码 / Verification & Sources

```sh
sha256sum -c SHA256SUMS && md5sum -c WEIGHTS.md5
(cd kernels && md5sum -c kernels.md5) && (cd kernels_64k && md5sum -c kernels.md5)
```

- `llama.cpp`: [UOPiceman/llama.cpp](https://github.com/UOPiceman/llama.cpp/tree/opt/dsv41-wave9-ep4-prefill) (`840c31ab0`, tags `wave9-final` / `freeze/dsv41-wave9-20261223`; upstream [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp))
- `ax-dsl-kernels`: [UOPiceman/ax-dsl-kernels-fork](https://github.com/UOPiceman/ax-dsl-kernels-fork/tree/opt/dsv41-wave9-ep4-prefill) (`2111eb0`, tags `wave9-final` / `freeze/dsv41-wave9-20261223`; upstream [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels))
- License: **MIT License** (`LICENSE`, `NOTICE`)

## 更新历史 / Changelog

- **2026-12-23 (`wave9-final`)**：升级 64K Wave-9 Hybrid-CED（`3,246 t/s` Prefill + `85.13 t/s` Decode）、Partial SP4、B1/B4/B8 MXFP8 Top-256 MTP，并精确裁剪移除全部老旧 `axmodel`。
- **2026-12-22 (`wave8-r1`)**：上线官方 NVFP4 `TP4-MoE-v2` 12 Super-Block、64K CED SP4 与内置 Web UI。
