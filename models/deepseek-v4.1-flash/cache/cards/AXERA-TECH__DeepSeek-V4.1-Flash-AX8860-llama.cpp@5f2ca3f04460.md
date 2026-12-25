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
---

# DeepSeek-V4.1-Flash on 4×AX8860 (`llama.cpp` + `ggml-axera`)

[English README](./README_EN.md)

在 **4×AX8860**（PCIe 多卡 NPU + AXCL 3.1/3.2 + 4 进程 AXSHMEM 图内 NeuLink C2C 环网，**0 `libaxccl`**）上使用纯静态 C++ `llama.cpp`（`ggml-axera`）运行 **DeepSeek-V4.1-Flash（官方 ModelOpt NVFP4）**：

- **统一 Pure-EP4 SP4 + 官方 20L CED-L20 Prefill（4K ~ 256K 单包全覆盖）**：单份精简去重 `kernels/` 包（**327.6 MiB**，251 个 `.axmodel`）支持 **64K / 128K / 256K** 上下文与 `-np 1..8` 多并发；基于 DeepSeek-V4.1-Flash 原生 L20 跨层 KV 共享架构（**20L CED**：前 20 层全量编码写 L20 共享 KV + 仅尾段运行 L20..L39 出首 token Logits，非 Full-40L 全层 Prefill），纯冷 E2E Prefill 最高达 **5,230.0 tok/s**（32K），**4K `4,624.3 tok/s`**、**16K `5,177.4 tok/s`**、**64K `5,157.8 tok/s`**、**128K `4,781.2 tok/s`**、**256K `4,515.0 tok/s`**；内置中段 SWA 前缀缓存，161K 上下文热请求 TTFT 仅 **599.1 ms**。
- **低延迟 Decode & 3L DSpark MTP + O(1) N-gram 投机解码（默认开箱即用，零调优开关）**：1-Pass `T=7` 流水线 MTP + 置信早退 + 自适应 `K` + MXFP8/BF16 片上 Top-256 LM-Head；8 大内容场景 6 类贪心均值 **53.35 tok/s**（单轮峰值 **78.43 tok/s**，1s 滑动峰值 **104.91 tok/s**），推荐采样代码场景均值 **66.37 tok/s**（1s 峰值 **87.13 tok/s**）；多轮热对话均值 **72.03 tok/s**（单轮峰值 **94.70 tok/s**，**1s 滑动峰值 133.66 tok/s**）；`-np 8` 多并发聚合峰值 **98.31 tok/s**（`ΔCMM = 0 B`）。
- **内置 Web Chat UI**：支持 LaTeX 数学公式渲染、多语言代码高亮、多格式文档解析与 **4K ~ 256K** 上下文档位切换。

## 上游模型权重 / Upstream Model Weights (Not Bundled)

本仓库仅托管轻量运行资产（静态二进制、零张量 GGUF Tokenizer 外壳、Strict-AOT `.axmodel` 核、Web UI 与启动脚本），不重复托管 476 GB 官方权重：

- **官方 ModelOpt NVFP4 权重（直接加载 / Recommended）**：[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4) (`MIT`)
- **官方基础模型 / Base Model**：[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`MIT`)

## 实测性能 / Measured Performance

- **测试平台**：4×AX8860 PCIe Gen4×4 · **NPU `1000 MHz`** · **`C2C / SHARE_OCM 1000 MHz`** · **LPDDR5X `7496 Mbps`**（单芯 `239.9 GB/s`，4 芯聚合 `959.5 GB/s`）· AXCL `3.1.0 / 3.2.0`（0 自定义 `.so`、0 `libaxccl`、零额外调优环境变量，全默认最优路径）

### 性能总览 / Headline Summary

| 指标 | 实测结果（均值 / **峰值**） |
|---|---|
| Decode（Plain 关闭投机，`-np 1 -c 262144`） | 6 类贪心均值 **31.60 tok/s**（单轮峰值 **34.48 tok/s**，1s 峰值 **34.88 tok/s**） |
| Decode（默认 3L DSpark MTP + N-gram，8 大场景热请求） | 6 类贪心均值 **53.35 tok/s**（**1.69×**），单轮峰值 **78.43 tok/s**（**2.50×**），**1s 峰值 104.91 tok/s**；推荐采样均值 **53.07 tok/s**（峰值 **87.13 tok/s**） |
| Decode（4 轮连续多轮对话热请求，前缀缓存命中） | 4 轮均值 **72.03 tok/s**，单轮峰值 **94.70 tok/s**，**1s 滑动峰值 133.66 tok/s**，热 TTFT **290.8 ms** |
| Decode（多并发 `-np 8 -c 262144`，热请求） | `N = 4` 聚合均值 **84.95 tok/s**（**峰值 98.31 tok/s**，E2E 峰值 **69.58 tok/s**）；`N = 8` 聚合均值 **88.00 tok/s**（**峰值 91.80 tok/s**，E2E 峰值 **58.44 tok/s**） |
| Prefill（4K ~ 256K 纯冷 E2E · **20L CED-L20**） | **4K `4,624.3`** · **16K `5,177.4`** · **32K 峰值 `5,230.0`** · **64K `5,157.8`** · **128K `4,781.2`** · **256K `4,515.0` tok/s** |
| 上下文与显存卫生 | 最长 **262,144** token，256K Peak CMM `79.4 GiB`，退出 **`ΔCMM = 0 B`、`SHM = 0`** |

### 1. 按内容场景对比（热请求，每项 3 轮，`-np 1 -c 262144`，`max_tokens=256`）

| 内容 / Content | Plain 均值 (tok/s) | 默认投机均值 (tok/s) | 单轮峰值 (tok/s) | **1s 滑动峰值 (tok/s)** | 均值加速 / 峰值加速 | 热 TTFT | 接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 代码 / code（贪心） | 32.62 | **62.85** | 65.74 | **86.82** | **1.93×** / 2.66× | 280 ms | 52.1% |
| 中译英 / translation（贪心） | 31.92 | **55.92** | 56.08 | **69.59** | **1.75×** / 2.18× | **38 ms** | 48.0% |
| Markdown 表格 / table（贪心） | 31.32 | **72.92** | **78.43** | **104.91** | **2.33×** / **3.35×** | 245 ms | 61.0% |
| 数学解题 / maths（贪心） | 32.52 | **53.33** | 55.19 | **74.08** | **1.64×** / 2.28× | 453 ms | 40.8% |
| 中文短文 / Chinese essay（贪心） | 30.17 | **39.63** | 40.91 | **52.31** | **1.31×** / 1.73× | 233 ms | 26.6% |
| 英文故事 / English story（贪心） | 31.04 | **35.48** | 36.37 | **44.02** | **1.14×** / 1.42× | 202 ms | 24.3% |
| 代码，推荐采样（`temp=0.7, top_p=0.8`） | 33.77 | **66.37** | **71.89** | **87.13** | **1.97×** / 2.58× | 278 ms | 55.2% |
| 中文短文，推荐采样（`temp=0.7, top_p=0.8`） | 30.83 | **39.77** | 40.25 | **54.92** | **1.29×** / 1.78× | 232 ms | 26.3% |

*(全部 24 轮投机 + 16 轮 Plain 请求均满足 `bad_utf8 = 0`。)*

### 2. 多轮对话热请求（4 轮连续上下文 + 前缀缓存命中，`max_tokens=384`）

| 轮次 / Turn | 缓存命中 (`cache_n`) | 新增 Prompt | 热 TTFT | 整轮均值 Decode (tok/s) | **1s 滑动峰值 (tok/s)** |
|---|---:|---:|---:|---:|---:|
| Turn 1（线程安全 LRU+TTL 缓存实现） | 0 | 41 | 411.6 ms | 54.06 | 76.51 |
| Turn 2（增量扩展统计指标 `stats()`） | 424 | 38 | 311.7 ms | **93.11** | **132.10** |
| Turn 3（补充完整并发单元测试） | 845 | 35 | **290.8 ms** | **94.70** | **133.66** |
| Turn 4（Markdown 复杂度总结与优化建议） | 1,263 | 36 | 304.8 ms | 46.26 | 76.00 |

### 3. 多并发实测（`-np 8 -c 262144`，热请求，每档 2 轮均值 / 峰值）

| 并发 / Concurrency | 平均 TTFT | 单用户均值 (tok/s) | 聚合均值 / **聚合峰值 (tok/s)** | E2E 均值 / **E2E 峰值 (tok/s)** |
|---|---:|---:|---:|---:|
| `N = 1` | 300.3 ms | **60.89**（峰值 **68.39**） | **60.89 / 68.39** | **56.45 / 63.82** |
| `N = 2` | 1,008.8 ms | **33.34** | **66.69 / 67.90** | **47.69 / 49.41** |
| `N = 4` | 2,102.1 ms | **21.24** | **84.95 / 98.31** | **60.80 / 69.58** |
| `N = 8` | 2,441.5 ms | **11.00** | **88.00 / 91.80** | **55.02 / 58.44** |

### 4. Prompt & 长上下文阶梯（冷启动 **20L CED-L20** Prefill vs 热请求复用，`-c 262144`）

| 档位 / Context | 纯冷 20L CED Prefill (tok/s) | 冷启动 TTFT | 热请求复用 (`cache_n` → TTFT) | Decode 均值 / **峰值 (tok/s)** |
|---|---:|---:|---|---:|
| 短 Prompt（9 / 50 tok） | — | 187.6 / 391.0 ms | 命中 → **119.1 / 121.3 ms** | 45.28 / **49.82** |
| **4K**（`3,910` / `4,073` tok） | **4,535.3 – 4,624.3** | **0.88 – 0.89 s** | 命中 `3,908` tok → **133.4 ms** | 39.71 – 72.5 / **72.5** |
| **16K**（`16,353` tok） | **5,177.4** | **3.16 s** | — | 55.9 – 69.7 / **92.9** |
| **32K**（`32,733` / `40,359` tok） | **5,230.0** *(峰值)* / **4,922.3** | **6.26 s** | 命中 `40,356` tok → **199.0 ms** | 42.8 – 50.6 / **74.2** |
| **64K**（`65,513` tok） | **5,157.8** | **12.70 s** | 命中 `65,536` tok（中段缓存） | 57.6 – 71.2 / **84.6** |
| **128K**（`161,349` tok） | **4,781.2** | **34.28 s** | 命中 `161,346` tok → **599.1 ms** | 38.3 – 54.8 / **73.1** |
| **256K**（`262,144` tok） | **4,515.0** | **55.53 s** | `100%` Recall, `Peak CMM 79.4 GiB` | 26.1 (`OFF`) |

> **口径说明（20L CED-L20 vs Full-40L）**：DeepSeek-V4.1-Flash 后 20 层（L20..L39）架构上共享 L20 KV Cache。上表 Prefill 吞吐与冷启动 TTFT 均来自生产默认开启的 **官方 20L CED-L20 路径**（全量 Prompt 跑 L0..L19 + L20 共享 KV 写入，仅末尾 `dec_tail` 尾段跑 L20..L39 出首 token Logits），**并非**全量 token 跑满 40 层的 Full-40L Prefill 数据。

## 目录结构 / Repository Structure

```text
DeepSeek-V4.1-Flash-AX8860-llama.cpp/
├── dsv41_shell_256k_v41.gguf                         # 零张量 GGUF Tokenizer 外壳（4K~256K 通用）
├── deepseek-ai-DeepSeek-V4.1-Flash.jinja             # 官方 Chat 模板
├── WEIGHTS.md5 / SHA256SUMS                          # 完整校验清单
├── BIN_COMMIT / KERNELS_COMMIT                       # 对应源码提交 (5b8728fe7 / e971e93)
├── LICENSE / NOTICE / README.md / README_EN.md
├── run.sh / bench.sh / web_ui/index.html
├── bin/ (llama-server, llama-cli)                    # 静态裁剪 x86-64 二进制 (23 MB)
└── kernels/                                          # 统一精简 Strict-AOT 核包 (327.6 MiB, 251 axmodel)
    ├── manifest.json                                 # 统一 4K~256K / -np 1..8 清单（254 条目）
    └── kernels.md5                                   # 全量 439 个核与补丁表 MD5 校验清单
```

## 快速开始 / Quick Start

```sh
hf download UOPiceman/Deepseek-V4.1-flash-AX8860-llama.cpp --local-dir DeepSeek-V4.1-Flash-AX8860-llama.cpp
cd DeepSeek-V4.1-Flash-AX8860-llama.cpp
hf download nvidia/DeepSeek-V4.1-Flash-NVFP4 --local-dir ./DeepSeek-V4.1-Flash-NVFP4

# 1) 启动 256K 全档位默认服务 + Web UI（零调优开关，自动开启 SP4 T=1024/2048 + 3L DSpark MTP）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -s 8000

# 2) 按需指定 64K / 128K 上下文档位
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 CONTEXT=64k sh run.sh -s 8000
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 CONTEXT=128k sh run.sh -s 8000

# 3) 启动 8 路多并发服务（单槽 32K × 8 = 256K 总上下文）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 NP=8 sh run.sh -s 8000

# 4) 运行多并发基准测试
sh bench.sh http://127.0.0.1:8000 128
```

## 校验与源码 / Verification & Sources

```sh
sha256sum -c SHA256SUMS && md5sum -c WEIGHTS.md5 && (cd kernels && md5sum -c kernels.md5)
```

- `llama.cpp`: [UOPiceman/llama.cpp](https://github.com/UOPiceman/llama.cpp) (`5b8728fe7`; upstream [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp))
- `ax-dsl-kernels`: [UOPiceman/ax-dsl-kernels-fork](https://github.com/UOPiceman/ax-dsl-kernels-fork) (`e971e93`; upstream [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels))
- License: **MIT License** (`LICENSE`, `NOTICE`)
