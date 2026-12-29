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

- **统一 Pure-EP4 SP4 + 官方 20L CED-L20 Prefill + 容量无关 `U32[2]` KV 描述符（4K ~ 256K 单包全覆盖）**：单份精简去重 `kernels/` 包（**332.9 MiB**，251 个 `.axmodel`，全部 108 个 `T=1/4/6/8` Super-Block 均已升级为容量无关 `U32[2]` 物理地址 KV 描述符）支持 **16K ~ 256K** 零重编译动态 KV 池缩容（`GGML_AXERA_DSV41_KV_CTX` / `GGML_AXERA_DSV41_KV_SLOTS`，`16K/1s` 4 卡直省 **7.00 GiB** 显存）与 `-np 1..8` 多并发；基于 DeepSeek-V4.1-Flash 原生 L20 跨层 KV 共享架构（**20L CED**：前 20 层全量编码写 L20 共享 KV + 仅尾段运行 L20..L39 出首 token Logits，非 Full-40L 全层 Prefill），纯冷 E2E Prefill 最高达 **5,230.0 tok/s**（32K），**4K `4,499.6–4,624.3 tok/s`**、**16K `5,177.4 tok/s`**、**64K `5,053.5–5,157.8 tok/s`**、**128K `4,781.2 tok/s`**、**256K `4,515.0 tok/s`**；内置中段 SWA 前缀缓存，161K 上下文热请求 TTFT 仅 **599.1 ms**。
- **低延迟 Decode & 纯 3L DSpark MTP 投机解码（Markov Beam-4 + 累计生存率动态选桶，默认开箱即用，零调优开关）**：双缓冲单同步点 Markov Beam-4 期望前缀长度搜索 + 累计生存率最优验证桶门控（`K∈{3,5,7}`）+ MXFP8/BF16 片上 Top-256 LM-Head；最新 5 大典型场景贪心均值 **67.04 tok/s**（`max_tokens=192`，`VERBATIM` **85.31**、`MATH` **77.57**、`CODE_EDIT` **69.04 tok/s**，平均 `E[τ] = 4.13`），同条件较旧版 3-gram+EMA 提升 **+10.2%**（`64.12 → 70.69 tok/s`，接受率 `+9.9 pp`）；20 轮连续压测 `2,560 tokens` **20/20 OK**（均值 **62.86 tok/s**，峰值 **87.86 tok/s**，无衰减）；多轮热对话峰值 **94.70 tok/s**（1s 滑动峰值 **133.66 tok/s**）；`-np 8` 多并发聚合峰值 **98.31 tok/s**（`ΔCMM = 0 B`）。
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
| Decode（**最新 `396a04b86` 纯 3L DSpark MTP Beam-4**，5 场景贪心 `max_tokens=192`） | 均值 **67.04 tok/s**（HTTP 流式 **67.25**，TPOT **15.58 ms/tok**，`E[τ] = 4.13`），单场景峰值 **85.31 tok/s**（`max_tokens=128` 消融均值 **70.69 tok/s**，较旧版 3-gram+EMA **+10.2%**，峰值 **90.91 tok/s**） |
| Decode（20 轮连续稳定性压测，5 场景 × 4 轮，共 `2,560 tokens`） | **20/20 OK**，均值 **62.86 tok/s**（峰值 **87.86 tok/s**，前 5 轮 `62.02` → 后 5 轮 `61.25` 无衰减，`E[τ] = 3.77`，`bad_utf8 = 0`） |
| Decode（4 轮连续多轮对话热请求，前缀缓存命中） | 4 轮均值 **72.03 tok/s**，单轮峰值 **94.70 tok/s**，**1s 滑动峰值 133.66 tok/s**，热 TTFT **290.8 ms** |
| Decode（多并发 `-np 8 -c 262144`，热请求） | `N = 4` 聚合均值 **84.95 tok/s**（**峰值 98.31 tok/s**，E2E 峰值 **69.58 tok/s**）；`N = 8` 聚合均值 **88.00 tok/s**（**峰值 91.80 tok/s**，E2E 峰值 **58.44 tok/s**） |
| Prefill（4K ~ 256K 纯冷 E2E · **20L CED-L20**） | **4K `4,499.6–4,624.3`** · **16K `5,177.4`** · **32K `5,124.0–5,230.0`** · **64K `5,053.5–5,157.8`** · **128K `4,781.2`** · **256K `4,515.0` tok/s** |
| 上下文与显存卫生 | 最长 **262,144** token，256K Peak CMM `79.4 GiB`，退出 **`ΔCMM = [0, 0, 0, 0] MiB`、`SHM = 0`** |

### 1. 最新版纯 3L DSpark MTP Beam-4 Decode 明细（`396a04b86`，`-np 1 -c 262144`，`temperature=0.0`）

#### 1.1 五大典型场景明细（`max_tokens=192`，`bad_utf8 = 0`）

| 场景 / Scenario | Prompt / 生成 Tokens | 总 Eval 耗时 | 单 Token 延迟 (TPOT) | Decode 吞吐 | Draft 接受率 (`accepted / drafted`) | 平均单轮产出 `E[τ]` |
|---|---:|---:|---:|---:|---:|---:|
| **`VERBATIM`**（代码改名重放） | 199 / 155 | 1,805.2 ms | **11.72 ms/tok** | **85.31 tok/s** | **75.15%** (`127 / 169`) | **5.70** |
| **`MATH`**（数学推导） | 64 / 192 | 2,462.4 ms | **12.89 ms/tok** | **77.57 tok/s** | **61.07%** (`149 / 244`) | **4.55** |
| **`CODE_EDIT`**（代码重构） | 152 / 192 | 2,766.5 ms | **14.48 ms/tok** | **69.04 tok/s** | **57.20%** (`147 / 257`) | **4.34** |
| **`PYTHON`**（从零写代码） | 48 / 192 | 3,534.2 ms | **18.50 ms/tok** | **54.04 tok/s** | **48.72%** (`133 / 273`) | **3.33** |
| **`CN_QA`**（中文开放问答） | 62 / 192 | 3,877.4 ms | **20.30 ms/tok** | **49.26 tok/s** | **38.91%** (`121 / 311`) | **2.75** |
| **5 场景均值 / 汇总** | 525 / 923 | 14,445.6 ms | **15.58 ms/tok** | **67.04 tok/s** *(HTTP 流式 67.25)* | **53.99%** (`677 / 1,254`，场景均值 `56.21%`) | **4.13** |

#### 1.2 长上下文纯冷 Prefill 后 Decode 明细（4K / 32K / 64K，0 LCP 命中，`max_tokens=128`）

| 上下文档位 | 实际 Prompt Tokens | Cold Prefill (**20L CED-L20**) | 生成 Tokens | 单 Token 延迟 (TPOT) | Decode 吞吐 | Draft 接受率 (`accepted / drafted`) | 平均单轮产出 `E[τ]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **4K** | 4,008 | 4,499.6 tok/s (`890.7 ms`) | 127 | **19.55 ms/tok** | **51.14 tok/s** | **42.86%** (`87 / 203`) | **3.17** |
| **32K** | 32,190 | 5,124.0 tok/s (`6,282.3 ms`) | 117 | **19.48 ms/tok** | **51.32 tok/s** | **44.63%** (`79 / 177`) | **3.14** |
| **64K** | 64,459 | 5,053.5 tok/s (`12,755.4 ms`) | 120 | **23.03 ms/tok** | **43.43 tok/s** | **32.60%** (`74 / 227`) | **2.64** |

#### 1.3 20 轮连续稳定性压测明细（5 场景 × 4 轮，`max_tokens=128`，共 `2,560 tokens`）

| 场景（各 4 轮） | 生成 Tokens | 4 轮平均 TPOT | 4 轮均值 / **峰值** | 累计 Draft 接受率 | 平均单轮产出 `E[τ]` | 稳定性 |
|---|---:|---:|---:|---:|---:|---|
| **`VERBATIM`** | 128 × 4 | 11.78 ms/tok | **84.97** / **87.86 tok/s** | **75.45%** (`415 / 550`) | **5.62** | 4/4 OK |
| **`MATH`** | 128 × 4 | 13.78 ms/tok | **72.84** / **77.84 tok/s** | **57.14%** (`388 / 679`) | **4.34** | 4/4 OK |
| **`PYTHON`** | 128 × 4 | 17.34 ms/tok | **57.83** / **63.23 tok/s** | **51.87%** (`361 / 696`) | **3.47** | 4/4 OK |
| **`CODE_EDIT`** | 128 × 4 | 17.66 ms/tok | **57.19** / **64.01 tok/s** | **48.68%** (`350 / 719`) | **3.26** | 4/4 OK |
| **`CN_QA`** | 128 × 4 | 24.13 ms/tok | **41.49** / **43.32 tok/s** | **29.57%** (`275 / 930`) | **2.19** | 4/4 OK |
| **20 轮总计** | **2,560 tok** | **16.94 ms/tok** | **62.86 tok/s** *(前5轮 `62.02` → 后5轮 `61.25`)* | **50.06%** (`1,789 / 3,574`) | **3.77** | **20/20 OK · `bad_utf8=0` · `ΔCMM=[0×4]`** |

#### 1.4 投机策略版本演进对比（同组 5 场景 `max_tokens=128` 消融实测）

| 版本 / 投机策略 | 5 场景均值 Decode | 相对旧版增益 | 综合接受率 | 平均 `E[τ]` | `CODE_EDIT` / `VERBATIM` |
|---|---:|---:|---:|---:|---:|
| 旧版基线（3-gram + 滞后 EMA） | 64.12 tok/s | baseline | 49.6% | 3.393 | — |
| 中间版（4-gram + Beam-4 + 生存率门控） | 69.96 tok/s | +9.1% | 56.7% | 3.635 | — |
| **当前最新版（纯 3L DSpark + Beam-4 + 生存率选桶）** | **70.69 tok/s** | **+10.2%** | **59.5%** (`+9.9 pp`) | **3.704** | **79.73** / **90.91 tok/s** |

### 2. 扩展 8 场景内容基准（前序同硬件同核包基线实测，热请求，`-np 1 -c 262144`，`max_tokens=256`）

> **版本口径说明**：第 1 节（1.1–1.4）为当前最新二进制 `396a04b86`（纯 3L DSpark MTP Beam-4 + 生存率选桶）实测数据；第 2–5 节为前序同硬件同核包发布基线（旧版 3-gram + 3L MTP 策略）的扩展覆盖实测（含采样、多轮对话、`-np 8` 多并发与 16K/128K/256K 完整阶梯），最新版在同条件 A/B（表 1.4）中 Decode 吞吐较该基线进一步提升 **+10.2%**，SP4 Prefill 与 KV 路径保持一致。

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

### 3. 多轮对话热请求（4 轮连续上下文 + 前缀缓存命中，`max_tokens=384`）

| 轮次 / Turn | 缓存命中 (`cache_n`) | 新增 Prompt | 热 TTFT | 整轮均值 Decode (tok/s) | **1s 滑动峰值 (tok/s)** |
|---|---:|---:|---:|---:|---:|
| Turn 1（线程安全 LRU+TTL 缓存实现） | 0 | 41 | 411.6 ms | 54.06 | 76.51 |
| Turn 2（增量扩展统计指标 `stats()`） | 424 | 38 | 311.7 ms | **93.11** | **132.10** |
| Turn 3（补充完整并发单元测试） | 845 | 35 | **290.8 ms** | **94.70** | **133.66** |
| Turn 4（Markdown 复杂度总结与优化建议） | 1,263 | 36 | 304.8 ms | 46.26 | 76.00 |

### 4. 多并发实测（`-np 8 -c 262144`，热请求，每档 2 轮均值 / 峰值）

| 并发 / Concurrency | 平均 TTFT | 单用户均值 (tok/s) | 聚合均值 / **聚合峰值 (tok/s)** | E2E 均值 / **E2E 峰值 (tok/s)** |
|---|---:|---:|---:|---:|
| `N = 1` | 300.3 ms | **60.89**（峰值 **68.39**） | **60.89 / 68.39** | **56.45 / 63.82** |
| `N = 2` | 1,008.8 ms | **33.34** | **66.69 / 67.90** | **47.69 / 49.41** |
| `N = 4` | 2,102.1 ms | **21.24** | **84.95 / 98.31** | **60.80 / 69.58** |
| `N = 8` | 2,441.5 ms | **11.00** | **88.00 / 91.80** | **55.02 / 58.44** |

### 5. Prompt & 长上下文阶梯（冷启动 **20L CED-L20** Prefill vs 热请求复用，`-c 262144`）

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
├── BIN_COMMIT / KERNELS_COMMIT                       # 对应源码提交 (396a04b86 / 64f97f7)
├── LICENSE / NOTICE / README.md / README_EN.md
├── run.sh / bench.sh / web_ui/index.html
├── bin/ (llama-server, llama-cli)                    # 静态裁剪 x86-64 二进制 (20 MB)
└── kernels/                                          # 统一精简 Strict-AOT 核包 (332.9 MiB, 251 axmodel, 108 KV-Desc SB)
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

- `llama.cpp`: [UOPiceman/llama.cpp (`opt/dsv41-align-opt`)](https://github.com/UOPiceman/llama.cpp/tree/opt/dsv41-align-opt) (`396a04b86`; upstream [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp))
- `ax-dsl-kernels`: [UOPiceman/ax-dsl-kernels-fork (`opt/dsv41-align-opt`)](https://github.com/UOPiceman/ax-dsl-kernels-fork/tree/opt/dsv41-align-opt) (`64f97f7`; upstream [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels))
- License: **MIT License** (`LICENSE`, `NOTICE`)
