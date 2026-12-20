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

中文 | [English](README_EN.md)

在 **4×AX8860** PCIe 多卡平台上使用静态编译 C++ `llama.cpp`（`ggml-axera` 多芯后端）运行 **DeepSeek-V4.1-Flash**（40 层 MLA + SWA-128 + CSA2 稀疏注意力 + 384 专家 MoE，4-stream mHC）。引擎直接无损加载官方 NVFP4 权重（**100% 无损 Native**），内置 **DSpark 无损投机解码**、**1–8 路多并发**、**Prefix KV 缓存复用** 与 **OpenAI 兼容服务**。

---

## 1. 核心性能一览

> 测试平台：x86-64 Linux + **4×AX8860**（AXCL `3.1.0` / 固件 `V0.13.1`），全量 40 层 **100% 无损 Native** 实测，贪心解码（`temperature=0.0`），HTTP SSE 端到端统计（默认 `4K/slot × 8 = 32K`）。

| 维度 | 实测性能（100% 无损 Native） | 核心亮点 |
|---|---|---|
| **单用户极速（默认开启投机）** | 最高 **55.1 t/s** · 数学 **52.4 t/s** · 代码 **45.6 t/s** · 中文问答 **36.8 t/s** · 4 领域均值 **42.1 t/s** | 较关闭投机最高 **2.31×** 加速，严格无损 |
| **单用户基线（关闭投机）** | **23.5–23.9 t/s**（TPOT 约 42 ms） | 单层全融合 + 图内 NeuLink，零 `libaxccl` |
| **多并发高吞吐（`-np 1..8`）** | 4 并发合计 **85.4 t/s**（21.3 t/s/路）；8 并发合计 **105.0 t/s**（13.1 t/s/路） | 8 路满载 0 乱码；关闭投机 8 路仍达 **87.6 t/s** |
| **Prefill 与多轮缓存** | `2K` 宏预填充峰值 **823 t/s**（`4K` **737 t/s**）；多轮前缀命中 **98.3%–98.9%** | 多轮 TTFT **2.7 s → 0.15 s**（**11–18×** 加速） |
| **256K 超长上下文验证** | `4K–256K` **12/12** 大海捞针 100% 召回；252K 下 Prefill **360 t/s** / Decode **12.7 t/s** | 独立 256K AOT 包验证（当前发布包默认 4K/slot） |

---

## 2. 快速开始

### 环境要求

- **宿主机**：x86-64 Linux（支持 AVX2+FMA，`glibc >= 2.34`，Ubuntu 22.04+），建议 Host RAM `>= 64 GB`。
- **加速卡**：**4×AX8860** PCIe 多卡；Native 4K 稳态**单芯 CMM 占用 `72.2 GiB`（`SPEC_ON`）/ `70.4 GiB`（`SPEC_OFF`）**，每芯余量 `>32 GiB`（需单芯 128 GB 版 AX8860）。
- **驱动与运行库**：**AXCL 3.1.0** / 固件 **V0.13.1**（需 `libaxcl_engine.so`、`libaxcl_sys.so`、`libaxshmem.so`，默认路径 `/usr/local/axhelix/lib`，可通过 `AXCL_LIB_DIR` 覆盖）。

### 2.1 下载运行包

本仓库仅托管轻量运行资产（静态二进制、5.1 MB 零张量 GGUF Tokenizer 外壳、预编译 `.axmodel` 与脚本），**不重复托管官方权重**。

```sh
hf download AXERA-TECH/DeepSeek-V4.1-Flash-AX8860-llama.cpp --local-dir DeepSeek-V4.1-Flash-AX8860-llama.cpp
cd DeepSeek-V4.1-Flash-AX8860-llama.cpp
```

### 2.2 下载官方 NVFP4 权重（~429 GB）

直接从 Hugging Face 下载未修改的原版权重（本引擎运行时自动完成无损解包）：

- **推荐加载权重**：[`nvidia/DeepSeek-V4.1-Flash-NVFP4`](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)（`MIT`）
- **上游基础模型**：[`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)（`MIT`）

```sh
hf download nvidia/DeepSeek-V4.1-Flash-NVFP4 --local-dir ./DeepSeek-V4.1-Flash-NVFP4
```

> 启动时，`ggml-axera` 通过零 `mmap` `pread` + 12 线程 AVX2 `PSHUFB` 在 4 进程中并行将官方 NVFP4 safetensors 无损解包为 AX8860 原生格式，4 卡 40 层冷启动装载约 **90–105 s**。

### 2.3 启动服务与常用命令

> HF 下载的文件默认无执行权限，直接通过 `sh run.sh` 调用即可（脚本会自动为 `bin/*` 补齐 `+x`）。

```sh
# 1) 启动 4 卡 Native 无损服务端（默认 8 并发、4K/slot = 32K、开启 DSpark 投机解码、端口 8000）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -s 8000

# 2) 可选：在另一终端启动轻量 Web Chat UI（浏览器访问 http://<host>:8080/）
sh run.sh -w 8080 8000

# 3) 可选：一键复现 C=1/2/4/8 并发基准
sh bench.sh http://127.0.0.1:8000 192

# 4) 可选：关闭投机解码作为基线对照（SPEC_OFF）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 DSPARK=0 NGRAM=0 sh run.sh -s 8000

# 5) 可选：单次命令行补全 / 终端交互对话
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh "17*23+45=?" 128
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -c
```

发送测试请求：

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "17*23+45=?"}],
    "max_tokens": 128,
    "temperature": 0
  }'
```

常用环境变量速查：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CHECKPOINT` | `./DeepSeek-V4.1-Flash-NVFP4` | 官方 NVFP4 权重目录路径 |
| `NP` | `8` | 并发槽位数（`1..8`，每槽位 4096 ctx） |
| `DSPARK` | `1` | `1` 开启原生 3 层 DSpark MTP + AVX2 Markov 投机；`0` 关闭 |
| `NGRAM` | `1` | `1` 开启 CPU N-gram 混合投机；`0` 关闭 |
| `PRECISION` | `native` | `native`（默认，100% 无损）；`mxfp4`（实验态 4-bit，见第 4 节说明） |
| `AXCL_LIB_DIR` | `/usr/local/axhelix/lib` | AXCL 运行库目录 |

---

## 3. 详细性能基准

> 以下均在 4×AX8860 上以全量 40 层 Native 无损模式、默认 `-np 8 --kv-unified -b 2048 -ub 2048 --jinja`、`temperature=0.0` 通过 HTTP SSE 端到端实测。

### 3.1 单用户分场景解码（`SPEC_ON` vs `SPEC_OFF`）

| 测试场景 | Prompt / 生成 | TTFT (`ON / OFF`) | `SPEC_OFF` | **`SPEC_ON`（默认）** | 投机加速 / 平均 `τ` |
|---|---:|---:|---:|---:|---:|
| **MATH**（数学推理） | `41 / 192` | `0.261 / 0.244 s` | `23.86 t/s` | **`52.37 t/s`** | **`2.19×`** (`τ=4.00`) |
| **PYTHON**（算法与单测） | `30 / 192` | `0.183 / 0.168 s` | `23.75 t/s` | **`45.64 t/s`** | **`1.92×`** (`τ=3.69`) |
| **ZH_QA**（中文问答） | `27 / 192` | `0.168 / 0.156 s` | `23.50 t/s` | **`36.83 t/s`** | **`1.57×`** (`τ=2.82`) |
| **EN_TECH**（英文技术对比） | `28 / 190` | `0.177 / 0.165 s` | `23.51 t/s` | **`33.56 t/s`** | **`1.43×`** (`τ=2.60`) |
| **4 领域标准均值** | `31.5 / 191.5` | `0.197 / 0.183 s` | **`23.66 t/s`** | **`42.10 t/s`** | **`1.78×`** (`τ=3.28`) |
| **CODE_EDIT**（代码重构） | `286 / 320` | `0.611 / 0.601 s` | `23.81 t/s` | **`38.12 t/s`** | **`1.60×`** (`τ=2.91`) |

### 3.2 多并发扩展（`sh bench.sh`，每路 192 tok SSE 满载，0 乱码）

> 口径说明：下表使用仓库内 `bench.sh` 混合并发基准（其中 `C=1` 为首条算术推理提示词，因此单路峰值高于上表 4 领域均值）。

| 并发度 `C` | `SPEC_OFF`（单路 / 合计） | **`SPEC_ON`（单路 / 合计）** | 投机增益 | 平均 TTFT (`ON / OFF`) | 平均 TPOT (`ON / OFF`) |
|:---:|---:|---:|---:|---:|---:|
| **`C = 1`** | `23.82 / 23.82 t/s` | **`55.11 / 55.11 t/s`** | **`2.31×`** | `0.248 / 0.236 s` | **`18.05`** / `41.76 ms` |
| **`C = 2`** | `18.04 / 36.08 t/s` | **`33.85 / 67.70 t/s`** | **`1.88×`** | `0.396 / 0.401 s` | **`29.39`** / `55.14 ms` |
| **`C = 4`** | `14.83 / 59.32 t/s` | **`21.34 / 85.36 t/s`** | **`1.44×`** | `0.677 / 0.667 s` | **`47.16`** / `67.06 ms` |
| **`C = 8`** | `10.95 / 87.60 t/s` | **`13.12 / 104.97 t/s`** | **`1.20×`** | `1.211 / 1.217 s` | **`76.95`** / `90.87 ms` |

### 3.3 Prefill 吞吐与多轮 Prefix KV 缓存复用

**中短上下文 Prefill 扩展（`T=2048` 宏预填充）：**

| 输入长度 | `SPEC_ON` Prefill | `SPEC_OFF` Prefill | 备注 |
|---:|---:|---:|---|
| `276 tok` | `483.4 t/s` | `494.9 t/s` | 短 prompt |
| `564 tok` | `521.8 t/s` | `531.0 t/s` | — |
| `1,141 tok` | `579.5 t/s` | `584.3 t/s` | — |
| **`2,293 tok`** | **`823.3 t/s`** | **`822.0 t/s`** | `T=2048` 宏预填充峰值（TTFT `2.79 s`） |
| `2,571 tok` | `787.1 t/s` | `788.7 t/s` | 精确召回门禁 `hit=True` |
| `3,913 tok` | `736.8 t/s` | `739.4 t/s` | 4K 上下文 |

**多轮 Prefix KV 缓存复用（2,145 tok 文档，4 轮连续对话）：**

- **Turn 1（冷启动）**：`TTFT 2.71–2.74 s`
- **Turn 2–4（前缀命中 `98.3%–98.9%`，`cache_n = 2193 / 2262 / 2352`）**：`TTFT` 压降至 **0.147–0.246 s**（提速 **11–18×**），`SPEC_ON` Decode 最高达 **47.31 t/s**（Turn 3）与 **45.35 t/s**（Turn 4）。

### 3.4 超长上下文里程碑（`4K → 256K`）

> 以下为**独立 256K AOT 包**（`-c 262144`）验证结果；当前发布包默认提供 `4K/slot × 8 = 32K`。

- **`4K / 16K / 32K / 64K / 128K / 256K`** 全档位 **12/12**（`SPEC_ON` 6/6 + `SPEC_OFF` 6/6）**100% 精确大海捞针召回**。
- **16K**：Prefill `490.8–492.0 t/s`。
- **256K（实测 251,924 tokens）**：仍保持 Prefill **360.2 t/s**、`SPEC_ON` Decode **12.71 t/s**（`SPEC_OFF` `9.18 t/s`）。

---

## 4. 核心优化与精度说明

- **单层全融合 + 图内 NeuLink（零 `libaxccl`）**：自动发现物理 1-Hop C2C 环，将每层 Attention、MoE 与双次图内 2-Bank Ping-Pong NeuLink AllReduce 融为单图（`Attn + NL_even + MoE + NL_odd`，56-site 双缓冲 `SET_IMM` 运行时零拷贝绑定），单步 NPU 启动数减半（`80 → 40`）。
- **精确维度核与单次打包 DMA**：提供精确 `T=1/6` 主模型核与 `T=5`（单路）/ `T=20`（`C=4`）/ `T=40`（`C=8`）单层全融合 TP=4 3 层 DSpark MTP 核；将每步 36 次 Host 元数据 H2D 合并为单次 256B 对齐 `meta_slab` DMA + 4-row L1-blocked AVX2 FMA 投影 + 完整 AXCL DMA↔NPU Stream Fences。
- **全链路 TP=4 Attention + EP=4 MoE + 无损投机**：Decode 与 `T=2048` Macro-Prefill 全程每芯仅持 16 Heads / 2 `o_groups` 与 96 专家（`top_k=6`），结合原生 3 层 DSpark MTP + AVX2 低秩 Markov + N-gram 无损投机与硬件事务 `carry_pool` 零重放。
- **关于实验态 4-bit 模式（`PRECISION=mxfp4`）**：仓库保留早期 Wave-3 `kernels_mxfp4/`（不含图内 NeuLink 与单层全融合），无校准 4-bit PTQ 在复杂代码重构（`CODE_EDIT`）上存在偶发重复退化风险。生产上线请使用默认的 **Native 无损模式**（`PRECISION=native`，更快且 100% 无损）。

---

## 5. 仓库结构与稳定性校验

```text
DeepSeek-V4.1-Flash-AX8860-llama.cpp/
├── dsv41_shell_4k.gguf         # 零张量 GGUF Tokenizer 与元数据外壳 (5.1 MB)
├── run.sh                      # POSIX 一键启动脚本 (Server / CLI / WebUI)
├── bench.sh                    # C=1/2/4/8 并发基准复现脚本
├── webui_proxy.py              # 零依赖流式 Web Chat UI 代理
├── bin/
│   ├── llama-server            # 静态编译 x86-64 OpenAI 兼容服务端
│   └── llama-cli               # 静态编译 x86-64 命令行工具
├── kernels/                    # 默认 Native 100% 无损单层全融合 Strict-AOT 核
│   ├── *.axmodel               # 507 个预编译 .axmodel（含 380 个图内 NeuLink 模板）
│   ├── *.patch_table.txt       # 380 个 36/56-site SET_IMM 地址修补表
│   ├── manifest.json           # 531 条目 SHA-256 校验清单
│   └── kernels.md5             # 887 个文件 MD5 校验清单
├── kernels_mxfp4/              # 可选实验态 4-bit NPU 核 (PRECISION=mxfp4，124 核)
├── SHA256SUMS / WEIGHTS.md5    # 完整性校验清单
├── BIN_COMMIT / KERNELS_COMMIT # 对应源码 commit (424cb3f63 / 26ac07f)
└── LICENSE / NOTICE            # MIT 许可与第三方声明
```

> `bin/` 下二进制均以 `-DBUILD_SHARED_LIBS=OFF` 静态链接并 `strip`，仅依赖宿主机系统库（`GLIBC <= 2.34`）与 AXCL 系统运行库，无任何自定义 `.so`。

**稳定性与完整性校验：**

- **零在线编译**：全部 `.axmodel` 与 `.patch_table.txt` 均通过 `manifest.json`（SHA-256）严格校验，运行期 100% Strict-AOT 命中。
- **0 B 显存泄漏**：4 卡优雅退出后 `axcl-smi` 实测 CMM 恒归基线 `[38, 38, 38, 38] MiB`，0 孤儿进程、0 SHM 残留。
- **多并发回归**：`C=1/2/4/8` 全档位 8/8 路语义完整、`bad_utf8 = 0`，连续多轮 Prefix KV 复用与 SWA rollback 边界测试 100% 通过。

```sh
sha256sum -c SHA256SUMS
md5sum -c WEIGHTS.md5
(cd kernels && md5sum -c kernels.md5)
```

---

## 6. 源码、许可与更新记录

- **源码**：
  - `llama.cpp`：[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `axera-dev` @ `424cb3f63`
  - `ax-dsl-kernels`：[ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels) `main` @ `26ac07f`
- **许可协议**：本发布包、上游权重（[`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)、[`nvidia/DeepSeek-V4.1-Flash-NVFP4`](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)）及 `llama.cpp` 均遵循 **MIT License**，详见 `LICENSE` 与 `NOTICE`。

### 更新记录

- **2026-12-20**（`424cb3f63` / `26ac07f`）：上线单层全融合（56-site 双缓冲 `SET_IMM`，40 launches/step）、精确 `T=1/5/6/20/40` 核与单次打包 `meta_slab` DMA；单路无投机基线提速 <strong>+40.4%</strong>（`17.03 → 23.86 t/s`），开启投机单路最高 **55.11 t/s**、4 领域均值 **42.10 t/s**、8 并发合计 **104.97 t/s**。
- **2026-12-19**（`f679229b7` / `f5dd3ac`）：上线全链路 TP=4 Attention + EP=4 MoE 与图内 NeuLink AllReduce（彻底移除 `libaxccl`），新增 `T=2048` Macro-Prefill 与 TP=4 3L DSpark MTP，修复多轮 SWA Prefix 回滚边界。
- **2026-12-18**（`59d99780b` / `1b06cd1`）：首次发布 4×AX8860 `llama.cpp` 发行包，支持 Native / 实验态 4-bit Strict-AOT、3L DSpark MTP + Markov 投机解码及轻量 Web Chat UI。
