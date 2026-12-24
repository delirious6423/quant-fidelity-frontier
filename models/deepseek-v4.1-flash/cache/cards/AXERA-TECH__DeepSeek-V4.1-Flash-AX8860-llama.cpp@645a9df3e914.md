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

# DeepSeek-V4.1-Flash on 4×AX8860 (`llama.cpp` + `ggml-axera`)

在 **4×AX8860**（PCIe 多卡 NPU + AXCL 3.1/3.2 + 4 进程 AXSHMEM 图内 NeuLink C2C 环网，**0 `libaxccl`**）上使用纯静态 C++ `llama.cpp`（`ggml-axera`）运行 **DeepSeek-V4.1-Flash（官方 ModelOpt NVFP4）**：
- **4K ~ 256K 统一 Pure-EP4 SP4 Prefill**：单份去重 `kernels/` 包支持 **64K / 128K / 256K** 三档上下文，实测 E2E Prefill 达 **4K `4,621 t/s`**（稳态纯 20L `5,251 t/s`）、**32K `5,111 t/s`**、**64K `4,963 t/s`**、**128K `4,811 t/s`**、**256K `4,515 t/s`**（100% 召回）。
- **低延迟 Decode & 3L DSpark MTP + N-gram 投机解码**：支持 4 核 BF16 协作 Verify Indexer、Shared-Expert 预取、MXFP8 片上 Top-1 + Top-256 LM-Head 与 `5+2` 2-Pass 验证（`K≤7`），实测 **`OFF 34.8 t/s`**、**`V4 (K=3) 58.3 t/s`**、**`V6 (K=5) 56.5–62.5 t/s`**、**`V8 (K=7) 50.8 t/s`**（`ΔCMM = 0 B`）。
- **内置 Web Chat UI**：支持 LaTeX 数学公式渲染、多语言代码高亮、多格式文本/文档上传解析与 **4K ~ 256K Prefill 上下文档位切换**。

Run **DeepSeek-V4.1-Flash (Official ModelOpt NVFP4)** on **4×Axera AX8860** NPU cards via static C++ `llama.cpp` (`ggml-axera`), supporting **64K / 128K / 256K** Pure-EP4 SP4 Prefill (**up to 5,111 tok/s @ 32K, 4,963 tok/s @ 64K, 4,515 tok/s @ 256K**), **3L DSpark MTP + N-gram Speculative Decoding (up to 58.3–62.5 tok/s)**, and a **built-in Web Chat UI**.

## 上游模型权重 / Upstream Model Weights (Not Bundled)

本仓库仅托管轻量运行资产（静态二进制、零张量 GGUF Tokenizer 外壳、Strict-AOT `.axmodel` 核、Web UI 与启动脚本），不重复托管 476 GB 官方权重：

- **官方 ModelOpt NVFP4 权重（直接加载 / Recommended）**：[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4) (`MIT`)
- **官方基础模型 / Base Model**：[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`MIT`)

## 实测性能 / Measured Performance

- **测试平台**：4×AX8860 PCIe Gen4×4 · **NPU `1000 MHz`** · **`C2C / SHARE_OCM 1000 MHz`** · **LPDDR5X `7496 Mbps`**（单芯 `239.9 GB/s`，4 芯聚合 `959.5 GB/s`）· AXCL `3.1.0 / 3.2.0`（0 自定义 `.so`、0 `libaxccl`）

| 档位 / 场景 | Prefill (tok/s) | TTFT | Decode (tok/s) | TPOT (ms/tok) | 稳定性与精度 |
|---|---:|---:|---:|---:|---|
| **64K 档位 · 4K E2E / 稳态纯 20L** | **4,621 / 5,251** | **0.88 s** | `OFF` **34.83** · `V4` **58.28** · `V8` **50.82** | **17.16 ms** (`V4`) | `bad_utf8=0`, `5/5` 确定性 |
| **64K 档位 · 32K / 64K E2E** | **5,111 / 4,963** | **6.40 / 12.90 s** | `OFF` **34.48** · `V4` **57.07** · `V6` **56.50** | **17.52 ms** (`V4`) | `100%` Recall, `ΔCMM=0 B` |
| **128K 档位 · 128K E2E (`CONTEXT=128k`)** | **4,811** | **26.11 s** | `OFF` **28.2 – 30.1** | **33.3 ms** | `100%` Recall |
| **256K 档位 · 256K E2E (`CONTEXT=256k`)** | **4,515** | **55.53 s** | `OFF` **25.8 – 26.1** | **38.3 ms** | `100%` Recall, `Peak CMM 79.4 GiB`, `ΔCMM=0 B` |

## 目录结构 / Repository Structure

```text
DeepSeek-V4.1-Flash-AX8860-llama.cpp/
├── dsv41_shell_256k_v41.gguf                         # 零张量 GGUF Tokenizer 外壳（4K~256K 通用）
├── deepseek-ai-DeepSeek-V4.1-Flash.jinja             # 官方 Chat 模板
├── WEIGHTS.md5 / SHA256SUMS                          # 完整校验清单
├── BIN_COMMIT / KERNELS_COMMIT                       # 对应源码提交 (c0ed2d614 / 0e5eeb3)
├── LICENSE / NOTICE / README.md / README_EN.md
├── run.sh / bench.sh / web_ui/index.html
├── bin/ (llama-server, llama-cli)                    # 静态裁剪 x86-64 二进制 (23 MB)
└── kernels/                                          # 统一 Strict-AOT 核包 (675.3 MiB, 388 axmodel)
    ├── manifest.json / manifest_64k.json             # 64K 档位（298 条目）
    ├── manifest_128k.json / manifest_256k.json       # 128K / 256K 档位（218 条目）
    ├── kernels.md5                                   # 全量 680 个文件 MD5 校验清单
    └── ctx_256k/                                     # 128K + 256K 共享 KV 核增量（170 文件，180.5 MiB）
```

## 快速开始 / Quick Start

```sh
hf download UOPiceman/Deepseek-V4.1-flash-AX8860-llama.cpp --local-dir DeepSeek-V4.1-Flash-AX8860-llama.cpp
cd DeepSeek-V4.1-Flash-AX8860-llama.cpp
hf download nvidia/DeepSeek-V4.1-Flash-NVFP4 --local-dir ./DeepSeek-V4.1-Flash-NVFP4

# 1) 启动 64K 默认服务 + Web UI（4,963 t/s Prefill + 56.5~62.5 t/s V6 Decode）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -s 8000

# 2) 启动 128K 长上下文服务 + Web UI（4,811 t/s Prefill）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 CONTEXT=128k sh run.sh -s 8000

# 3) 启动 256K 全档位服务 + Web UI（4,515 t/s Prefill，UI 内解锁 4K/32K/64K/128K/256K 全档位）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 CONTEXT=256k sh run.sh -s 8000
```

## 校验与源码 / Verification & Sources

```sh
sha256sum -c SHA256SUMS && md5sum -c WEIGHTS.md5 && (cd kernels && md5sum -c kernels.md5)
```

- `llama.cpp`: [UOPiceman/llama.cpp](https://github.com/UOPiceman/llama.cpp/tree/feat/dsv41-ep4-sp4-256k) (`c0ed2d614`; upstream [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp))
- `ax-dsl-kernels`: [UOPiceman/ax-dsl-kernels-fork](https://github.com/UOPiceman/ax-dsl-kernels-fork/tree/feat/dsv41-ep4-sp4-256k) (`0e5eeb3`; upstream [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels))
- License: **MIT License** (`LICENSE`, `NOTICE`)
