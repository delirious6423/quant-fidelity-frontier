---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: image-text-to-text
language:
  - zh
  - en
tags:
  - axera
  - ax8860
  - gguf
  - mxfp4
  - speculative-decoding
  - dflash
---

# Qwen3.8-27B on AX8860 (llama.cpp + ggml-axera)

中文 | [English](README_EN.md)

在爱芯 **AX8860 / AX8860P** 上使用 `llama.cpp` 运行 **Qwen3.8-27B**（Dense 27B，MXFP4 GGUF，支持文本 + 图像输入，最长 **256K** 上下文，FP8 KV Cache），默认开启无损 NPU **DFlash2 投机解码**、**1–16 路多用户并发**与**统一分页 KV / 多轮 LCP 前缀缓存**，提供 OpenAI 兼容服务。

---

## 1. 核心性能一览

> 以下为 **AX8860 / AX8860P** 平台实测数据（默认关闭思考 `--reasoning off`，全程无损精度验证）：

| 维度 | 实测性能 | 核心亮点 |
|---|---|---|
| **单用户极速（DFlash2 默认开启）** | 数学推导 **92.2 t/s** · 代码 **58.8–75.3 t/s** · SVG 动画 **68.7 t/s** · 中译英 **61.5 t/s** · 中文短文 **20.5 t/s** | 较不开投机最高 **6.53×** 提速，图文与纯文本全链路支持 |
| **单用户基线（不开投机）** | Prefill **1,327 t/s**（4K）/ **1,263 t/s**（16K）；Decode **14.0–14.1 t/s** | Prompt Cache 保存 186 MiB 仅 **16–18 ms**，长文精确召回 |
| **4 路多用户并发（`-np 4`）** | 数学 **267.9 t/s**（单人 **69.5 t/s**）· 综合峰值 **224.9 t/s** · 混合负载 **107.0 t/s** · 无投机 **50.3 t/s** | 支持 4 路图文并发（`2IMG+2TXT` **57.6 t/s**，`4IMG` **48.7 t/s**） |
| **8 路多用户并发（`-np 8`）** | 数学 **393.5 t/s**（单人 **51.6 t/s**）· 综合峰值 **330.8 t/s** · 混合负载 **172.4 t/s** · 无投机 **85.8 t/s** | 默认 8 路大块投机路径，兼顾高聚合吞吐与低单用户延迟 |
| **16 路多用户并发（`-np 16`）** | 数学 **575.0 t/s**（单人 **36.6 t/s**）· 综合峰值 **468.3 t/s** · 混合负载 **243.1 t/s** · 无投机 **132.3 t/s** | 满配 256K + 图文混跑（`1×VLM + 15×Text`）**133.3 t/s**，峰值仅占 **28.8 GiB CMM** |
| **冷启动与显存占用** | 冷启动就绪 **48–50 s**；满配 16 并发 + 256K + 多模态峰值 CMM 仅 **28.8 GiB** | 48 GiB CMM 标准分区富余约 **19 GiB**，全流程零串话、零内存泄漏 |

---

## 2. 快速开始

**环境要求**：AX8860 / AX8860P，推荐 SDK `V0.9.0+`（最低兼容 `V0.5.1+`），建议将模型放置于 NVMe SSD。通过 [`ax-config`](https://github.com/AXERA-TECH/ax-config) 配置 OS 与 CMM 分区：
- **32 GB 总内存**：推荐配置为 **6 GiB OS + 26 GiB CMM**，支持 `NP=1` 32K/128K（峰值 **18.7 GiB CMM**）及 `NP=4 / 8 / 16` 128K（峰值 **22.6–24.7 GiB CMM**）。启动时须显式指定 `CTX=131072` 并调小 `CACHE_RAM` 以防 OS 内存不足。
- **64 GB 及以上总内存**（推荐）：配置为 **16 GiB OS + 48 GiB CMM**，开箱默认即可满跑 `NP=1..16` + **256K** 上下文 + 多模态（峰值仅占约 **28.8 GiB CMM**）。

HF 下载文件不含执行权限，统一用 `sh` 调用脚本。

### 2.1 下载模型

```sh
hf download AXERA-TECH/Qwen3.8-27B-AX8860-llama.cpp --local-dir Qwen3.8-27B
cd Qwen3.8-27B
```

### 2.2 启动 OpenAI 兼容服务（按场景选一条）

```sh
# ① 单用户极速（推荐：默认 32K 上下文 + DFlash2 + 关闭思考）
sh run.sh -s 8080

# ② 单用户 Agent / MCP 推荐（128K 上下文 + DFlash2 + LCP 前缀缓存）
CTX=131072 sh run.sh -s 8080

# ③ 4 路并发服务（默认 256K 统一 KV 池 + DFlash2 + LCP/RAM 缓存）
NP=4 sh run.sh -s 8080

# ④ 8 路并发服务（默认 256K 统一 KV 池 + DFlash2，数学最高 393.5 t/s）
NP=8 sh run.sh -s 8080

# ⑤ 16 路高并发服务（64 GB 内存默认 256K 统一 KV 池 + 自适应 DFlash2，数学最高 575.0 t/s）
NP=16 sh run.sh -s 8080

# ⑥ 32 GB 总内存：6 GiB OS + 26 GiB CMM（须调小 CACHE_RAM 防 OS OOM，多并发指定 CTX=131072）
CACHE_RAM=1024 CTXCP=4 sh run.sh -s 8080                                # 单用户 32K（~18.7 GiB CMM）
NP=8 CTX=131072 CACHE_RAM=512 CTXCP=2 sh run.sh -s 8080                 # 8 路并发 128K（~23.2 GiB CMM）
NP=16 CTX=131072 CACHE_RAM=256 CTXCP=2 sh run.sh -s 8080                # 16 路并发 128K（~24.7 GiB CMM）
```

常用切换与命令行工具：

```sh
sh run.sh "The capital of France is" 64             # 单次文本补全
sh run.sh -i bus.jpg "请描述这张图片。" 256          # 图文理解
sh run.sh -c                                        # 终端多轮对话
DFLASH=0 NP=16 sh run.sh -s 8080                    # 关闭投机解码（16 并发原生解码 132.3 t/s）
REASONING=auto sh run.sh -s 8080                    # 开启按需思考模式（默认关闭）
CACHE_DIR=/path/to/cache sh run.sh -s 8080          # 使用 SSD 持久化 Prompt Cache
sh bench.sh                                         # 一键复现基础与投机场景基准
```

> 冷启动加载约 **48–50 秒**（含主模型 MXFP4 权重、视觉编码器与 DFlash2 草稿权重；自动兼容新旧系统固件）。

### 2.3 发送测试请求

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "用三句话介绍爱芯 AX8860。"}],
    "max_tokens": 256,
    "temperature": 0,
    "presence_penalty": 0
  }'
```

---

## 3. 详细性能基准

> 以下表格为 AX8860 / AX8860P 平台实测结果（`--jinja --reasoning off`，`temp=0.0` 除非另行注明；全程零报错、零跨槽串话、零显存泄漏）。

### 3.1 单用户投机解码性能（不开投机 vs DFlash2）

| 测试场景（最多 256 tok） | 不开投机 (`DFLASH=0`) | DFlash2（默认） | 投机提速 |
|---|---:|---:|---:|
| 麦克劳林推导（Maclaurin）[^maclaurin] | 14.1 t/s | **92.2 t/s** | **6.53×** |
| 代码生成（Fibonacci） | 14.1 t/s | **75.3 t/s** | **5.34×** |
| SVG 动画编程[^svg] | 14.1 t/s | **68.7 t/s** | **4.87×** |
| 中译英翻译 | 14.1 t/s | **61.5 t/s** | **4.36×** |
| 代码编写（贪心） | 14.1 t/s | **58.8 t/s** | **4.17×** |
| 数学解题 | 14.1 t/s | **55.9 t/s** | **3.96×** |
| Markdown 表格 | 14.1 t/s | **47.2 t/s** | **3.35×** |
| 代码编写（推荐采样） | 14.1 t/s | **39.1 t/s** | **2.77×** |
| 英文故事 | 14.1 t/s | **32.8 t/s** | **2.33×** |
| 中文短文（贪心 / 推荐采样） | 14.1 t/s | **20.5 / 16.1 t/s** | **1.45× / 1.14×** |

[^maclaurin]: Prompt: `"Derive the Maclaurin series up to the x^7 term for e^x, sin(x), cos(x), and ln(1+x) step by step, then use them to evaluate lim_{x->0} (sin(x) - x + x^3/6) / x^5."`
[^svg]: Prompt: `"Generate a complete, self-contained animated SVG of a pelican riding a bicycle, with spinning wheels, pedaling legs, flapping wings, and a moving background."`

### 3.2 单用户基线与长上下文 Prefill

| 维度 | 实测性能 | 备注 |
|---|---|---|
| 4K Prompt Prefill | **1,326.7 t/s** | 单路基础解码 **14.0–14.1 t/s** |
| 12K–16K Prompt Prefill | **1,263.0 t/s** | 大海捞针精确召回 |
| Prompt Cache 保存与命中 | 保存 186 MiB 仅 **16–18 ms** | 38K 长上下文前缀缓存 TTFT 仅 **~459 ms** |

### 3.3 多用户并发性能（`-np 2 / 4 / 8 / 16`，统一分页 KV `-kvu`）

#### A. DFlash2 投机解码多并发（默认开启，256 tok/路）

| 并发配置 | 负载场景 | 聚合解码吞吐 | 单用户均速 | 端到端吞吐 |
|---|---|---:|---:|---:|
| **2 并发** | 2× 代码生成（128 tok） | **122.3 t/s** | **60.7 t/s** | 104.0 t/s |
| **4 并发** | 4× 数学推导 | **267.9 t/s** | **69.5 t/s** | 227.9 t/s |
| **4 并发** | 4× 综合峰值 / 混合负载 | **224.9 / 107.0 t/s** | **62.8 / 47.3 t/s** | 199.2 / 95.0 t/s |
| **4 并发图文** | `2IMG + 2TXT` / `4IMG`（128 tok） | — | — | **57.6 / 48.7 t/s** |
| **8 并发** | 8× 数学推导 | **393.5 t/s** | **51.6 t/s** | 325.5 t/s |
| **8 并发** | 8× 综合峰值 / 混合负载 | **330.8 / 172.4 t/s** | **45.3 / 35.3 t/s** | 275.0 / 145.4 t/s |
| **16 并发** | 16× 数学推导 | **575.0 t/s** | **36.6 t/s** | 454.4 t/s |
| **16 并发** | 16× 综合峰值（数学 + 代码） | **468.3 t/s** | **31.5 t/s** | 390.7 t/s |
| **16 并发** | 16× 混合负载（中/英/代码/数学） | **243.1 t/s** | **25.0 t/s** | 214.5 t/s |
| **16 并发 256K 图文混跑** | `1×VLM + 15×Text`（混温 `T=0/0.7`） | **133.3 t/s** | **12.2 t/s** | 128.9 t/s |

#### B. 普通多并发（关闭投机 `DFLASH=0`）

| 并发路数 | 聚合解码吞吐 | 单用户均速 | 峰值 CMM |
|---|---:|---:|---:|
| `NP=1` | **14.0 t/s** | **13.9 t/s** | ~19.5 GiB |
| `NP=2` | **27.4 t/s** | **13.6 t/s** | ~20.1 GiB |
| `NP=4` | **50.3 t/s** | **12.5 t/s** | ~20.6 GiB |
| `NP=8` | **85.8 t/s** | **10.7 t/s** | ~21.5 GiB |
| `NP=16` | **132.3 t/s** | **8.3 t/s** | **21.9 GiB** |

> 口径说明：聚合解码吞吐 = 总生成 token ÷ 最慢槽解码耗时；端到端吞吐 = 总生成 token ÷ 整波墙钟耗时（含 Prefill 与网络开销）；单用户均速为各并发槽解码速度均值。

---

## 4. 使用说明与关键配置

- **DFlash2 投机解码**（默认开启，支持 `NP=1..16`）：目录包含草稿权重时 `run.sh -s` 默认开启 DFlash2（支持纯文本与多模态并发），如需关闭可设置 `DFLASH=0`。
  - `NP=5..8` 与 `NP=9..16` 均默认开启自适应大块投机路径（`auto`）；如需手动微调档位，可通过 `GGML_AXERA_Q38_27B_8X8=auto|1|0` 或 `GGML_AXERA_Q38_27B_16X8=auto|1|0` 控制。
  - 贪心请求建议显式传入 `presence_penalty: 0`。
- **显存与多并发上下文规划**：
  - 系统 CMM 固定保留约 `1.1 GiB`（可用匿名 CMM ≈ 配置值减 `1.1 GiB`）。
  - **32 GB 总内存**：推荐 **6 GiB OS + 26 GiB CMM**，实测覆盖 `NP=1` 32K（`18.7 GiB` CMM）至 `NP=4 / 8 / 16` 128K（`22.6 / 23.2 / 24.7 GiB` CMM）；启动时请显式传入 `CTX=131072`、`CACHE_RAM=256~1024` 与 `CTXCP=2~4` 防 OS 内存不足。
  - **64 GB 及以上总内存**：推荐 **16 GiB OS + 48 GiB CMM**；`NP > 1` 默认 `-c 262144 -kvu`，满配 **16 并发 + 256K + 多模态** 峰值仅占 **28.8 GiB CMM**，仍有近 19 GiB 富余。
- **冷启动与固件兼容**：默认自动探测并适配新旧系统固件，无需额外配置（可设 `GGML_AXERA_NVME_CMM=0` 显式关闭高速直读）。
- **思考模式与采样默认值**：服务端默认关闭思考（`--reasoning off`）、`presence_penalty` 默认为 `0`（适配 Agent 与代码/工具调用；可设 `PRESENCE_PENALTY=1.5` 恢复模型卡设置）。
- **兼容性**：运行时独占 NPU 4 核；MXFP4 GGUF 权重需使用本仓库配套的 `llama.cpp` 运行。

---

## 5. 文件清单与正确性

| 文件 / 目录 | 说明 | 大小 / 校验 |
|---|---|---|
| `qwen3.8-27b-mxfp4.gguf` | 主模型权重（MXFP4 GGUF） | 14.8 GB，md5 `32f5a603d4f75edb16ccf7ff3a35bdd6` |
| `mmproj-qwen3.8-27b-bf16.gguf` | 视觉编码器 | 931 MB，md5 `d2b989d06a0eb9109bab182ec2ff03f2` |
| `Qwen3.8-27B-DFlash2-Q8_0.gguf` | DFlash2 投机草稿权重（Q8_0 GGUF，Apache-2.0） | 1.92 GiB，md5 `128d85f1eef5bb08e281cb760e68f7c6` |
| `bin/` | 板端 `llama.cpp` 全部 6 个静态可执行程序 | — |
| `kernels/` | 全套 NPU 算子（覆盖单路与 2–16 路并发）与 `manifest.json` | 44 项算子映射 |
| `run.sh` / `bench.sh` / `chat_template.jinja` | 启动脚本（支持 `NP=1..16`）、基准脚本与服务端对话模板 | — |

**正确性验证摘要**：
- **功能与精度验证**：文本补全、数学推导、图文理解（单路 / 4 并发 / 16 并发混跑）、4K / 16K 大海捞针（普通与 DFlash2 双路径）全部精确通过；
- **多并发长稳与隔离**：4 并发 256K 12 轮冷启混跑、单路 16 轮增长上下文、8 路 48 轮工具调用与 16 并发全量压测均 100% 通过，全程零串话、零报错、零内存泄漏。

---

## 6. 源码、许可与更新日志

- **llama.cpp**：[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp/tree/opt/qwen38-27b-dflash2-multiuser) (`opt/qwen38-27b-dflash2-multiuser`)
- **ax-dsl-kernels**：[ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels/tree/opt/qwen38-27b-dflash2-multiuser) (`opt/qwen38-27b-dflash2-multiuser`)
- **许可协议**：主模型、视觉编码器与 DFlash2 草稿权重均遵循 **Apache-2.0** 许可协议（源自 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)）。

### 近期主要更新

- **2026-12-31**：**新增 16 路多用户并发（默认自适应大块投机）、4 / 8 路并发全面提速与冷启动优化**
  - 新增 **16 路并发**（`NP=16`）全栈支持并升级大块验证算子，默认开箱启用自适应投机调度，聚合解码最高达 **575.0 t/s**（数学）/ **468.3 t/s**（综合峰值）/ **243.1 t/s**（混合负载），纯原生 16 并发达 **132.3 t/s**；满配 256K + 图文混跑达 **133.3 t/s** 且峰值仅占 **28.8 GiB CMM**；
  - 全面优化 4 / 8 路并发算子，8 路数学并发达 **393.5 t/s**、综合峰值达 **330.8 t/s**；
  - 优化权重与视觉编码器冷启动加载并自动兼容新旧系统固件，修复多轮缓存加载边界问题；同步更新 `run.sh`（支持 `NP=16`）与全套板端二进制。

<details>
<summary>展开历史更新记录</summary>

- **2026-12-28**：全量文本算子洁净重编与多并发长稳加固，修复部分接受后的多轮缓存回退及并发边界问题。
- **2026-12-25**：全面升级无损单用户与多用户 DFlash2 引擎，支持 8 核并行状态保存与 256K 多用户 LCP/RAM 前缀缓存。
- **2026-12-16 ~ 2026-12-18**：新增 2–8 路多并发、动态统一分页 KV 与 DFlash2 多并发投机支持。
- **2026-11-09 ~ 2026-11-11**：首发 Qwen3.8-27B MXFP4 静态板端包与 `chat_template.jinja` 对话模板。

</details>
