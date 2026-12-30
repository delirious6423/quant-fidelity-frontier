---
library_name: llama.cpp
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
pipeline_tag: image-text-to-text
base_model:
  - google/gemma-4-26B-A4B-it
language:
  - en
  - zh
  - multilingual
tags:
  - axera
  - ax8860
  - ax8860p
  - gguf
  - llama.cpp
  - gemma4
  - multimodal
  - moe
---

# Google Gemma-4-26B-A4B-it on AX8860 / AX8860P (llama.cpp + ggml-axera)

在爱芯 **AX8860 / AX8860P** 单板上使用 `llama.cpp`（`ggml-axera` 通用 NPU 后端）直接运行 **Google Gemma-4-26B-A4B-it**（`gemma4` 混合 MoE + 视觉多模态架构：30 层 = 25 层滑动窗口注意力 `SWA-1024` + 5 层全局全注意力，128 专家 top-8 + 并行共享稠密 FFN，25.23B 总参数 / ~4B 激活参数，262K 词表，配套 27 层 `gemma4v` 视觉编码器）。原生支持社区标准 GGUF 开箱即跑（通用后端 Day-0 适配），纯文本、**8 路并发服务**与**高分辨率图文多模态**全链路流畅运行。

> **开箱即用套件**：
> - **`gemma-4-26B-A4B-it-Q4_K_M.gguf`（`15.64 GiB`）**：标准 `Q4_K_M` 量化权重，板端自动映射至 4-bit 硬件 NVFP4 执行；
> - **`mmproj-gemma-4-26B-A4B-it-bf16.gguf`（`1.11 GiB`）**：27 层 `gemma4v` 视觉编码投影器（BF16），支持可变长宽比与高达 `1120` 图像 token 的精细图文 OCR 与视觉理解；
> - 仓库同步提供 AX8860 / AX8860P ARM64 通用可执行程序（`bin/`，构建版本 `2c833225c`）、一键启动与测速脚本（`run.sh` / `bench.sh`）以及 Apache 2.0 许可文件（`LICENSE`）。

---

## 1. 核心性能与多模态实测一览

> **实测平台与条件**：AX8860P 开发板（48 GiB CMM，4 核 NPU），构建版本 `2c833225c`，以下均为板端温态实测数据，纯文本与并发全程 100% NPU 执行、无 CPU 回退、稳定零报错。

### 1.1 纯文本单路基准（`llama-bench -ngl 99 -fa 1 -b 2048 -ub 2048 -r 3`）

| 指标 | 实测速率 (`tok/s`) | CMM 内存峰值 | 说明 |
| :--- | ---: | ---: | :--- |
| **`pp512`** | **1,902.63 ± 115.53** | `20.75 GiB` | 4-bit 硬件 NVFP4 执行 |
| **`pp2048`** | **3,184.78 ± 152.97** | `20.75 GiB` | 全程 100% NPU 执行，无 CPU 回退 |
| **`tg128`** | **64.02 ± 0.05** | `20.75 GiB` | 单步生成延迟约 `15.25 ms/tok` |

### 1.2 多并发服务吞吐（`llama-server -np 8 -c 32768 -b 2048 -ub 2048 --jinja`）

> 8 路并发服务运行期间 CMM 内存峰值为 **`28.28 GiB`**（48 GiB CMM 板卡仍余约 `20 GiB`），`B=8` 同提示词贪心输出与单路 `B=1` 达到 **`8/8` 逐字节完全一致**。

| 并发 Decode 路数 | 总吞吐 (`agg_timing`) | Wall Decode 总吞吐 | 单路平均速率 | 状态 |
| :---: | ---: | ---: | ---: | :---: |
| **`B = 1`** | **51.8 tok/s** | **52.6 tok/s** | `51.8 tok/s` | PASS |
| **`B = 2`** | **70.6 tok/s** | **71.7 tok/s** | `35.3 tok/s` | PASS |
| **`B = 4`** | **101.2 tok/s** | **102.8 tok/s** | `25.3 tok/s` | PASS |
| **`B = 8`** | **132.2 tok/s** | **134.3 tok/s** | `16.5 tok/s` | PASS (`8/8` 一致) |

| 并发 Prefill 场景 | Wall 总吞吐 | Timings 吞吐 | 单次总耗时 |
| :---: | ---: | ---: | ---: |
| **`1 × 512` (512 tok)** | **1,256.7 tok/s** | `1,312.8 tok/s` | `407 ms` |
| **`4 × 512` (2,048 tok)** | **2,689.4 tok/s** | `2,771.9 tok/s` | `761 ms` |
| **`8 × 512` (4,096 tok)** | **2,770.2 tok/s** | — | `1,479 ms` |
| **`4 × 732` (2,928 tok)** | **1,864.4 tok/s** | `1,895.5 tok/s` | `1,570 ms` |

### 1.3 27 层视觉多模态实测（`mmproj-gemma-4-26B-A4B-it-bf16.gguf`，`bus.jpg`）

> 27 层 ViT Transformer 主干全程 100% NPU 执行，支持 `--image-max-tokens 280`（标准快速档）与 `--image-max-tokens 1120`（高清精细 OCR 档），可准确识别街景公交车体多处细小西语/数字文字（`M151 SEVILLA`、`EMT MADRID`、`Un minibús 100% eléctrico sí es plan`、`cero emisiones`、`10`）。

| 分辨率档位 (`--image-max-tokens`) | 图像 Token / 总 Prompt | ViT 编码耗时 | 温态 TTFT | 图文后 Decode | CMM 内存峰值 |
| :---: | ---: | ---: | ---: | ---: | ---: |
| **`280`（标准档）** | `266 / 296` tok | **1.13 s** | **8.24 s** | **51.4–51.9 tok/s** | **21.75 GiB** |
| **`1120`（高清 OCR 档）** | `391 / 421` tok | **2.68 s** | **13.38 s** | **51.1–51.2 tok/s** | **22.36 GiB** |

---

## 2. 硬件与环境要求

- **开发板**：爱芯 **AX8860 / AX8860P**（推荐 **32 GiB / 48 GiB CMM 及以上** 内存配置）
- **存储空间**：主模型 + 视觉投影器 + 可执行程序合计约 `16.9 GiB`
- **系统依赖**：仅需板端标准系统库（`/soc/lib`），脚本已自动设置 `LD_LIBRARY_PATH`；HF 下载的脚本默认不含执行权限，统一通过 `sh` 运行

---

## 3. 板端快速开始

### 3.1 下载模型

```sh
hf download AXERA-TECH/Gemma-4-26B-A4B-it-AX8860-llama.cpp --local-dir ./Gemma-4-26B-A4B-it
cd ./Gemma-4-26B-A4B-it
```

### 3.2 启动服务 / 并发 / 图文推理 / 测速

```sh
# ① 启动纯文本 OpenAI 兼容服务与 WebUI（端口 8080，支持 --jinja 对话模板）
sh run.sh -s 8080

# ② 启动 8 路并发服务（32K 上下文，B=8 总吞吐 132.2 tok/s）
NP=8 CTX=32768 sh run.sh -s 8080

# ③ 启动图文多模态 OpenAI 服务与 WebUI（支持标准 280 档或高清 1120 档）
IMG_MAX_TOK=280 sh run.sh -v 8080
# 高清 OCR 档：IMG_MAX_TOK=1120 sh run.sh -v 8080

# ④ 命令行直接看图推理（通过 llama-mtmd-cli）
IMG_MAX_TOK=1120 sh run.sh -i ./demo.jpg "Read all visible text in this image."

# ⑤ 终端多轮交互对话 / 一键复现性能基准
sh run.sh -c
sh bench.sh
```

> 停止服务时请使用 `Ctrl+C`（发送 `SIGINT`）优雅退出，确保 NPU 资源与 CMM 内存完整释放。

### 3.3 OpenAI 兼容 API 调用示例

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 128,
    "temperature": 0
  }'
```

---

## 4. 仓库文件一览

| 文件 / 目录 | 大小 | 说明 |
| :--- | ---: | :--- |
| `gemma-4-26B-A4B-it-Q4_K_M.gguf` | `15.64 GiB` | 标准 `Q4_K_M` 文本主模型 GGUF（25.23B MoE，板端自动 4-bit 硬件 NVFP4） |
| `mmproj-gemma-4-26B-A4B-it-bf16.gguf` | `1.11 GiB` | 27 层 `gemma4v` 视觉编码投影器 GGUF（BF16） |
| `bin/` | — | AX8860 / AX8860P ARM64 通用可执行程序（`llama-server`、`llama-cli`、`llama-completion`、`llama-mtmd-cli`、`llama-bench`、`llama-perplexity`，构建版本 `2c833225c`） |
| `BIN_COMMIT` | — | 板端二进制构建版本号（`2c833225c`） |
| `run.sh` / `bench.sh` | — | 一键启动（纯文本/多并发/图文服务/命令行看图/多轮对话）与基准复现脚本 |
| `LICENSE` | — | 上游 Apache 2.0 许可文件 |
| `README.md` | — | 本文档 |

---

## 5. 许可与参考链接

- **上游模型**：[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- **模型许可**：遵循上游 **Apache 2.0** 许可协议（详见仓库内 [LICENSE](LICENSE) 及 [Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license)）
