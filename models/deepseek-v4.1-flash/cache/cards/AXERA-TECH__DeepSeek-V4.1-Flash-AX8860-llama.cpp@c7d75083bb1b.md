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
  - axshmem
  - neulink
---

# DeepSeek-V4.1-Flash on 4×AX8860 (`llama.cpp` + `ggml-axera`)

在 **4×AX8860**（PCIe 多卡 NPU + AXCL 3.1.0 + 4 进程 AXSHMEM 图内 NeuLink AllReduce）上使用纯静态 C++ `llama.cpp`（`ggml-axera` 多芯后端）运行 **DeepSeek-V4.1-Flash**：40 层 MLA + SWA-128 + CSA2 稀疏注意力 + 384 专家 MoE（EP4 每芯 96 专家，`top_k=6`）+ 4-stream mHC，全链路启用 **TP=4 Attention + EP=4 MoE + 图内 2-Bank Ping-Pong NeuLink（零 `libaxccl`）**、**`T=2048` Macro-Prefill**、**TP=4 原生 3 层 DSpark MTP + AVX2 低秩 Markov + N-gram 无损投机解码**、**多并发（`-np 1..8`）** 与 **OpenAI 兼容服务**。

Run **DeepSeek-V4.1-Flash** (40-layer MLA + SWA-128 + CSA2 sparse attention + 384-expert MoE with EP4, 4-stream mHC) on **4×Axera AX8860** NPU cards via static C++ `llama.cpp` (`ggml-axera`), featuring **full-stack TP=4 Attention + EP=4 MoE + 4-process AXSHMEM in-graph 2-bank ping-pong NeuLink AllReduce (zero `libaxccl`)**, **Macro-Prefill `T=2048`**, **TP=4 native 3-layer DSpark MTP + AVX2 Markov + N-gram lossless speculative decoding**, **multi-concurrency (`-np 1..8`)**, and an **OpenAI-compatible HTTP server**.

## 上游模型权重链接 / Upstream Model Weights (Not Bundled)

本仓库仅托管轻量运行资产（静态二进制、5.1 MB 零张量 GGUF Tokenizer 外壳、Strict-AOT `.axmodel` 核与一键启动脚本），**不重复托管 476 GB 官方权重**。请直接从 Hugging Face 官方仓库下载未修改的原版权重：

This repository hosts only lightweight runtime artifacts (static binaries, 5.1 MB zero-tensor GGUF tokenizer shell, Strict-AOT `.axmodel` kernels, and launch scripts) and **does not redistribute the 476 GB upstream safetensors weights**. Download the unmodified official weights directly from Hugging Face:

- **官方 NVFP4 权重（本引擎直接加载 / Recommended, loaded directly by `ggml-axera`）**：
  - **[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)** (`MIT`)
- **官方基础模型卡片 / Upstream Base Model**：
  - **[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)** (`MIT`)

> 启动时，`ggml-axera` 通过零 `mmap` `pread` + 12 线程 AVX2 `PSHUFB` 在 4 个独立进程中并行将官方 NVFP4 safetensors 权重实时无损解包为 AX8860 原生 MXFP4 / MXFP8（Native 模式 100% 无损），4 卡 40 层冷启动装载仅需 **`85–96 s`**。

## 实测性能（`SPEC_ON` vs `SPEC_OFF`）/ Measured Performance

- **硬件与软件平台 / Hardware & Software**：
  - **宿主机 / Host**：x86-64 Linux（AVX2+FMA、`glibc >= 2.34`，支持 Ubuntu 22.04+；建议 Host RAM ≥ 64 GB）
  - **加速卡 / Accelerators**：**4×AX8860** PCIe 多卡（实测 LPDDR5X **`7496 Mbps`**；单芯峰值 `239.87 GB/s`，4 芯聚合 `959.49 GB/s`；Native 4K 稳态 CMM **`73.8 GiB` (SPEC_ON) / `71.9 GiB` (SPEC_OFF)**，每芯余量 >32 GiB）
  - **驱动与固件 / Driver & Firmware**：**AXCL `3.1.0` / 固件 `V0.13.1`**（`libaxcl_engine.so`、`libaxcl_sys.so`、`libaxshmem.so`，默认 `/usr/local/axhelix/lib`，可通过 `AXCL_LIB_DIR` 覆盖），自动发现物理 1-Hop C2C 环并运行时 36-site `SET_IMM` 零拷贝绑定，**零 `libaxccl`**
- **核心优化特性 / Key Architecture Highlights**：
  - **全链路 TP=4 Attention + EP=4 MoE**：Decode 与 Prefill 全程每芯仅持 16 Heads / 2 o_groups，消除权重多芯复制并节省 ~5 GiB/芯 CMM。
  - **图内 2-Bank Ping-Pong NeuLink AllReduce**：将 80 次层间 BF16 AllReduce 直接融进 Attention / MoE NPU 指令流，配合 2-IPC Mega-Cmd 融合调度。
  - **原生 TP=4 3 层 DSpark MTP + AVX2 Top-K Markov + N-gram 无损投机**：自适应草稿宽度 `K(C) = [5, 5, 3, 3]` + 硬件事务 `carry_pool` 零重放。
- **测试口径 / Measurement Setup**：
  - 全量 40 层 100% 无损 Native 真权重 + 真实 3 层 DSpark MTP，贪心解码（`temperature=0.0`），HTTP SSE 端到端实测，默认 `4K/slot × 8 slots = 32K`（`-np 8 --kv-unified -b 2048 -ub 2048 --jinja`）。
  - 等效 MBU 按单 token 激活权重 `11.75 GB` 核算：`MBU = (Tok/s × 11.75 GB) / 959.5 GB/s`；物理 DDR 利用率按 4 芯实际读取字节（TP=4 Attn + 去重活跃专家 + TP=4 MTP + KV）除以 `959.5 GB/s`。

### 1. 单路业务场景（100% 无损 Native，`SPEC_ON` vs `SPEC_OFF`）

| 测试场景 / Domain | Prompt / 生成 | TTFT (ON / OFF) | `SPEC_ON` Decode | `SPEC_OFF` Decode | 投机加速 | TPOT (ON / OFF) | 平均 `τ` | 等效 MBU (ON / OFF) | 物理 DDR (ON / OFF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MATH**（数学推理, 192 tok） | `41 / 191` | `0.270 / 0.240 s` | **`46.52 t/s`** | `17.00 t/s` | **`2.74×`** | **`21.39` / `58.51 ms`** | `4.15` | `57.0% / 20.8%` | `40.5% / 21.1%` |
| **PYTHON**（算法与单测, 192 tok） | `30 / 192` | `0.189 / 0.172 s` | **`38.88 t/s`** | `17.17 t/s` | **`2.26×`** | **`25.59` / `57.94 ms`** | `3.56` | `47.6% / 21.0%` | `39.5% / 21.3%` |
| **ZH_QA**（中文问答, 192 tok） | `27 / 192` | `0.176 / 0.159 s` | **`32.22 t/s`** | `17.08 t/s` | **`1.89×`** | **`30.87` / `58.23 ms`** | `2.82` | `39.5% / 20.9%` | `41.3% / 21.2%` |
| **EN_TECH**（英文技术对比, 192 tok） | `28 / 174` | `0.183 / 0.168 s` | **`26.37 t/s`** | `16.87 t/s` | **`1.56×`** | **`37.71` / `58.95 ms`** | `2.42` | `32.3% / 20.7%` | `39.4% / 20.9%` |
| **4 领域标准均值 (192 tok)** | `31.5 / 187` | `0.205 / 0.185 s` | **`36.00 t/s`** | **`17.03 t/s`** | **`2.11×`** | **`28.89` / `58.41 ms`** | `3.24` | **`44.1% / 20.9%`** | **`40.2% / 21.1%`** |
| **CODE_EDIT**（代码重构, 320 tok） | `286 / 320` | `0.607 / 0.593 s` | **`35.90 t/s`** | `17.13 t/s` | **`2.10×`** | **`27.76` / `58.19 ms`** | `3.20` | `44.0% / 21.0%` | `40.6% / 21.3%` |

### 2. 多并发扩展（`C = 1, 2, 4, 8`，每路 192 tok SSE 满载，0 乱码）

| 并发度 `C` | `SPEC_ON` 单路 / 合计 | `SPEC_OFF` 单路 / 合计 | 投机增益 | 平均 TTFT (ON / OFF) | 平均 TPOT (ON / OFF) | 等效 MBU (ON / OFF) | 物理 DDR (ON / OFF) |
|:---:|---:|---:|---:|---:|---:|---:|---:|
| **`C = 1`** | **`46.61 / 46.61 t/s`** | `16.77 / 16.77 t/s` | **`2.78×`** | `0.254 / 0.241 s` | **`21.34` / `59.31 ms`** | `57.1% / 20.5%` | `40.6% / 20.8%` |
| **`C = 2`** | **`27.80 / 55.61 t/s`** | `14.83 / 29.66 t/s` | **`1.87×`** | `0.418 / 0.410 s` | **`35.79` / `67.07 ms`** | `68.1% / 36.3%` | `45.6% / 28.1%` |
| **`C = 4`** | **`18.49 / 73.96 t/s`** | `12.49 / 49.96 t/s` | **`1.48×`** | `0.692 / 0.685 s` | **`54.73` / `79.64 ms`** | `90.6% / 61.2%` | `48.2% / 37.3%` |
| **`C = 8`** | **`12.31 / 98.46 t/s`** | `9.76 / 78.04 t/s` | **`1.26×`** | `1.203 / 1.244 s` | **`81.93` / `102.00 ms`** | **`120.6% / 95.6%`** | **`58.6% / 42.3%`** |

### 3. Prefill 扩展（`T=2048` 宏预填充）、多轮 Prefix KV 复用与 256K 长上下文验证

- **中短上下文 Prefill 扩展（`60 → 3,913 tok`）**：
  - `276 tok`：`490–495 t/s` · `1,141 tok`：`588–596 t/s` · **`2,293 tok`（`T=2048` Macro-Prefill）：`865.0` (ON) / `867.5 t/s` (OFF)（TTFT `2.64 s`）** · `2,571 tok` 精确召回门禁：`822.6 / 831.4 t/s`（`hit=True`）· `3,913 tok`：`763–766 t/s`。
- **多轮 Prefix KV 缓存复用（2,145 tok 文档，4 轮连续对话）**：
  - Turn 1 冷启动 `TTFT 2.56–2.59 s`；Turn 2–4 实现 **98.3%–98.9%** 前缀命中，**`TTFT` 压降至 `0.154–0.254 s`**（加速 **10–15×**），`SPEC_ON` Decode 达 **`34.5–44.0 tok/s`**。
- **超长上下文里程碑（`4K → 256K`，独立 256K AOT 包，`-c 262144`）**：
  - **`4K / 16K / 32K / 64K / 128K / 256K`** 共 **12/12（`SPEC_ON` 6/6 + `SPEC_OFF` 6/6）100% 精确大海捞针召回**；16K Prefill `490.8–492.0 t/s`，**251,924 tokens** 下仍维持 Prefill `360.2 t/s`、`SPEC_ON` Decode **`12.71 t/s`** vs `SPEC_OFF` `9.18 t/s`。

> **可选实验态 4-bit 模式 / Experimental 4-bit Mode**：仓库仍保留 `kernels_mxfp4/`（`PRECISION=mxfp4`），但无校准 4-bit PTQ 在复杂代码重构（`CODE_EDIT`）上存在偶发重复退化风险。**生产无损上线强烈推荐使用默认 `PRECISION=native`**。

## 目录结构 / Repository Structure

```text
DeepSeek-V4.1-Flash-AX8860-llama.cpp/
├── dsv41_shell_4k.gguf         # 零张量 GGUF Tokenizer 与元数据外壳 (5.1 MB)
├── WEIGHTS.md5                 # dsv41_shell_4k.gguf MD5 校验值
├── SHA256SUMS                  # 脚本、清单与静态二进制 SHA-256 校验清单
├── BIN_COMMIT                  # 静态二进制对应的 llama.cpp commit (f679229b7)
├── KERNELS_COMMIT              # NPU 算子对应的 ax-dsl-kernels commit (f5dd3ac)
├── LICENSE                     # MIT License
├── NOTICE                      # 第三方组件与上游权重声明
├── README.md
├── run.sh                      # POSIX (/bin/sh) 一键启动脚本 (Server / CLI / WebUI)
├── bench.sh                    # C=1/2/4/8 并发性能复现脚本
├── webui_proxy.py              # 轻量零依赖流式 Web Chat UI 代理
├── bin/
│   ├── llama-server            # 静态编译 x86-64 OpenAI 兼容服务端 (0 自定义 .so, 0 libaxccl)
│   └── llama-cli               # 静态编译 x86-64 命令行工具 (0 自定义 .so, 0 libaxccl)
├── kernels/                    # Native 100% 无损 TP4+EP4 图内 NeuLink Strict-AOT 核 (默认)
│   ├── *.axmodel               # 295 个预编译 AX8860 .axmodel (含 184 个图内 NeuLink 模板)
│   ├── *.patch_table.txt       # 184 个 36-site SET_IMM 运行时物理地址修补表
│   ├── manifest.json           # 301 条目 SHA-256 强校验清单
│   └── kernels.md5             # 479 个核与修补表 MD5 校验清单
└── kernels_mxfp4/              # 可选实验态 4-bit MXFP4 NPU 核 (PRECISION=mxfp4)
    ├── *.compiled.axmodel      # 124 个预编译 4 核 AX8860 .axmodel
    ├── manifest.json           # 124 条目 SHA-256 强校验清单
    └── kernels.md5             # 124 个 .axmodel MD5 校验清单
```

> `bin/` 下可执行文件均以 `-DBUILD_SHARED_LIBS=OFF` 静态链接并 `strip`，仅依赖宿主机系统库（`GLIBC <= 2.34`）与 AXCL 系统运行库（`libaxcl_engine.so`、`libaxcl_sys.so`），不含任何自定义 `.so` 与软链接。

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
# 1) 启动 4 卡 Native 无损服务端（默认 8 并发、TP4+EP4 图内 NeuLink、3L DSpark 投机解码、端口 8000）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -s 8000

# 2) 可选：在另一终端启动轻量 Web Chat UI（浏览器访问 http://<host>:8080/）
sh run.sh -w 8080 8000

# 3) 可选：复现 C=1/2/4/8 多并发性能基准
sh bench.sh http://127.0.0.1:8000 192

# 4) 可选：关闭投机解码对照（SPEC_OFF）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 DSPARK=0 NGRAM=0 sh run.sh -s 8000

# 5) 可选：单次命令行推理 / 交互对话
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh "17*23+45=?" 128
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -c
```

## 校验与稳定性 / Verification & Stability

- **零在线编译**：全部 `.axmodel` 与 `.patch_table.txt` 均经 `manifest.json`（SHA-256）严格校验，运行期 100% Strict-AOT 命中。
- **0 B 显存泄漏**：4 卡优雅退出后 `axcl-smi` 实测 CMM 恒归基线 `[38, 38, 38, 38] MiB`，0 孤儿进程、0 SHM 残留。
- **多并发与连续压测**：`C=1/2/4/8` 全档位 8/8 路语义完整、`bad_utf8 = 0`，连续多轮 Prefix KV 复用与 SWA rollback 边界回归 100% 通过。
- **校验命令**：
  ```sh
  sha256sum -c SHA256SUMS
  md5sum -c WEIGHTS.md5
  (cd kernels && md5sum -c kernels.md5)
  ```

## 源码 / Sources

- `llama.cpp`: [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `axera-dev` (PR branch `UOPiceman:opt/dsv41-neulink-tp4` @ `f679229b7`)
- `ax-dsl-kernels`: [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels) `main` (PR branch `UOPiceman:opt/dsv41-neulink-tp4` @ `f5dd3ac`)

## 许可协议 / License

本项目发布包、上游模型权重（[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)、[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)）及 `llama.cpp` 均遵循 **MIT License**，详见 `LICENSE` 与 `NOTICE`。

## 更新 / Changelog

- **2026-12-19**：发布 TP=4 Attention + EP=4 MoE + 4 进程 AXSHMEM 图内 2-Bank Ping-Pong NeuLink 终版发行包（`llama.cpp` `f679229b7` + `ax-dsl-kernels` `f5dd3ac`）：彻底去除 `libaxccl`、新增 `T=2048` Macro-Prefill（峰值 `867.5 tok/s`）与 TP=4 3L DSpark MTP、修复多轮 SWA Prefix 回滚边界并收敛全部实验开关；4×AX8860 (7496 Mbps) 实测单路 `SPEC_OFF 17.03 t/s`、`MATH SPEC_ON 46.52 t/s`（`C=1 46.61 t/s`）、4 领域均值 `36.00 t/s`、`C=8 98.46 t/s`，装载提速至 `85–96 s`，稳态 CMM 降至 `71.9–73.8 GiB`。
- **2026-12-18**：首次发布 DeepSeek-V4.1-Flash 4×AX8860 `llama.cpp` 发行包（`llama.cpp` `59d99780b` + `ax-dsl-kernels` `1b06cd1`），内置 Native 136 核与实验态 4-bit MXFP4 124 核 Strict-AOT 清单、原生 3 层 DSpark MTP + AVX2 Markov 投机解码及流式 Web Chat UI。
