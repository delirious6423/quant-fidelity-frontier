---
library_name: llama.cpp
pipeline_tag: image-text-to-text
base_model:
  - Qwen/Qwen3.8-Flash-Next
language:
  - zh
  - en
tags:
  - axera
  - ax8860
  - gguf
  - fp8
  - nvfp4
  - moe
  - speculative-decoding
---

# Qwen3.8-Flash-Next on AX8860 (llama.cpp + ggml-axera)

中文 | [English](README_EN.md)

在爱芯 **AX8860 / AX8860P** 上用 `llama.cpp` 运行 **Qwen3.8-Flash-Next**（125B-A6B，48 层混合 GDN/QSA MoE，512 专家 / 每 token 激活 10 个，支持文本 + 图像输入，最长 **256K** 上下文），内置严格无损的直接 NPU **DFlash2 投机解码**（`1×8` / `4×8` / `8×4` 全矩阵）、**1–8 路多用户并发与跨槽打包 Prefill**（`-np 1..8 -kvu`）、**自动 32-Slab 20.25 GiB CMM 热行 PLE 缓存**与 **4 分片 GGUF 流式直载 CMM**，提供 OpenAI 兼容服务。

---

## 1. 核心性能一览

> 以下结果均在 AX8860 / AX8860P 平台实测（默认关闭思考 `--reasoning off`，4 分片 GGUF 直载，BF16 KV 与 FP32 GDN 状态，提交 `01e86149c`）；全部算子均通过硬件屏障与访存一致性校验。

| 维度 | 实测性能 | 核心亮点 |
|---|---|---|
| **单用户极速（DFlash2 默认开启）** | 数学峰值 **107.2 t/s**（1,536 tok）· 代码 **93.8–99.6 t/s** · 数学（512 tok）**96.1 t/s** · 非贪心（`T=0.6`）**88.9 t/s** · SVG **60.7 t/s** · 2K–8K 摘要 **47.9–53.9 t/s** | 9 场景均速 **64.68 t/s**（`max_tokens=512`，长输出峰值 **107.2 t/s** / **2.69×**），高熵自适应守底，零额外目标权重 CMM |
| **单用户基线（不开投机）** | Prefill **1,505 t/s**（8K）/ **1,334 t/s**（4K）/ **1,086 t/s**（2K）；Decode **40.05 t/s** 均速（60K **40.2 t/s**） | 48 层融合无损 Decode，256K 全窗高速低衰减，Host 零气泡 |
| **多用户并发（`-np 2 / 4 / 8`）** | 2 并发 **90.8 t/s**（**47.2/u**，`4×8`）；4 并发 **105.0 t/s**（**29.4/u**，`4×8`）；8 并发 **138.1 t/s**（**18.6/u**，`8×4`；纯 `Batch8` **84.1–88.8 t/s**） | `NP=2..4` 自动启用 `4×8`（`n_max=7`），`NP=5..8` 启用 `8×4`（`n_max=3`）+ 组级自适应切 `Batch8` |
| **跨槽打包并发 Prefill** | 4 路并行 1K 长提示聚合 Prefill **941.6 t/s** (**+40.9%**) | 并发纯文本 Prefill 共享 MoE 权重读取波次，4/4 零串扰精确输出 |
| **256K 超长上下文** | 60K / 200K / 250K Prefill **1,262 / 1,186 / 1,167 t/s**；60K 解码 **54.5 t/s** · 250K 满窗 **40.0 t/s** | 60K / 200K / 250K 大海捞针 100% 精确召回，250K 全程 Prefill 稳定 >1,160 t/s |
| **32-Slab PLE 缓存与 GGUF 直载** | 冷启动 **54–58 s**（峰值 OS 内存增量 **1.31 GiB**）；`-np 8 -c 262144` 全开 CMM 峰值 **98.7 / 112 GiB**（余 **13.3 GiB**） | 自动 **20.25 GiB** 32-Slab（`67.1M` 槽位）CMM 热行 PLE 缓存，零碎片、0 KB CMM 泄漏 |

---

## 2. 快速开始

**环境要求**：AX8860 / AX8860P（需 **128 GB 内存**配置，推荐通过 [`ax-config`](https://github.com/AXERA-TECH/ax-config) 配置为 **16 GiB OS + 112 GiB CMM**），兼容 SDK `V0.9.0+`；建议将模型放置于 NVMe SSD。HF 下载文件不含执行权限，统一用 `sh` 调用脚本。

### 2.1 下载模型

```sh
hf download AXERA-TECH/Qwen3.8-Flash-Next-AX8860-llama.cpp --local-dir Qwen3.8-Flash-Next
cd Qwen3.8-Flash-Next
```

### 2.2 启动 OpenAI 兼容服务（按场景选一条）

```sh
# ① 单用户极速（默认 32K 上下文 + DFlash2 n_max=7 + 自动 20.25 GiB 32-Slab PLE 缓存 + 关闭思考）
sh run.sh -s 8080

# ② Coding Agent / MCP 客户端推荐（128K + 轻量思考 low + DFlash2 n_max=5 + temp=0.6）
CTX=131072 REASONING=on REASONING_EFFORT=low DFLASH_NMAX=5 sh run.sh -s 8080

# ③ 单用户 256K 全上下文服务
CTX=262144 sh run.sh -s 8080

# ④ 4 路多用户并发（自动启用 -kvu 统一动态分页 KV 池 + 跨槽打包 Prefill + DFlash2 4×8 n_max=7）
NP=4 CTX=131072 sh run.sh -s 8080

# ⑤ 8 路多用户并发 + 256K 共享上下文池（自动启用 4×8/8×4 + 20.25 GiB PLE，峰值 CMM 98.7 / 112 GiB）
NP=8 CTX=262144 sh run.sh -s 8080
```

常用切换与命令行工具：

```sh
sh run.sh "The capital of France is" 64              # 单次文本补全
sh run.sh -i bus.jpg "请描述这张图片。" 256           # 图文理解
sh run.sh -c                                         # 终端多轮对话
DFLASH=0 sh run.sh -s 8080                           # 关闭投机解码（纯原生 / 多用户切 Batch8）
PLE_CMM_MIB=0 sh run.sh -s 8080                      # 关闭自动 20.25 GiB PLE CMM 热行缓存（纯 SSD mmap）
sh bench.sh                                          # 一键复现基础性能
```

> 冷启动加载约 **54–58 秒**（直接从 4 分片 FP8 GGUF 流式解包至 CMM，零本地二次磁盘缓存，峰值 OS 内存增量约 1.31 GiB）。

### 2.3 发送测试请求

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "用三句话介绍爱芯 AX8860。"}],
    "max_tokens": 256,
    "temperature": 0
  }'
```

### 2.4 使用 `ax-model-manager` 一键部署（推荐）

仓库根目录已内置 `model.json`（v6，兼容 [`ax-model-manager`](https://github.com/AXERA-TECH/ax-model-manager) `>= v0.8.5`；所有预设均启用混合循环前缀缓存 `-ctxcp`、自动 32-Slab `20.25 GiB` PLE 缓存与推荐采样 `temp=0.6 / top_p=0.95 / top_k=20`），导入后可直接在界面选择 7 套预设：

| 预设 Profile | 并发 `-np` | 上下文 `-c` | 缓存 (`ctxcp / cache_ram`) | 投机解码 | 思考模式 | 适用场景 |
|---|---:|---:|---|---|---|---|
| `default` | 1 | 32K | `6 / 6144 MiB` | DFlash2 (`1×8`, `n_max=7`) | 关闭 (`off`) | 默认单用户极速体验 |
| `agent-think-low` | 1 | 128K | `6 / 6144 MiB` | DFlash2 (`1×8`, `n_max=5`) | 轻量思考 (`on / low`) | **Coding Agent / MCP 工具调用推荐** |
| `long-256k` | 1 | 256K | `6 / 6144 MiB` | DFlash2 (`1×8`, `n_max=7`) | 关闭 (`off`) | 256K 长文档问答与检索 |
| `long-256k-think` | 1 | 256K | `6 / 6144 MiB` | DFlash2 (`1×8`, `n_max=5`) | 按需 (`auto`) | 256K 长上下文 + 按需思考 |
| `multi-4` | 4 | 128K (`-kvu`) | `4 / 2048 MiB` | DFlash2 (`4×8`, `n_max=7` + 门控) | 关闭 (`off`) | 4 并发高吞吐服务（含跨槽打包 Prefill） |
| `multi-8` | 8 | 128K (`-kvu`) | `2 / 2048 MiB` | DFlash2 (`4×8` / `8×4` + 门控) | 关闭 (`off`) | 8 并发高吞吐服务（含跨槽打包 Prefill） |
| `multi-8-256k` | 8 | 256K (`-kvu`) | `2 / 0 MiB` | DFlash2 (`4×8` / `8×4` + 门控) | 关闭 (`off`) | 8 并发 + 256K 统一动态分页 KV 池 |

---

## 3. 详细性能基准

> 以下结果均在 **AX8860 / AX8860P** 平台实测（256K 服务端，无 `.bin` 4 分片 GGUF 直载，自动 32-Slab `20.25 GiB` PLE CMM 热行缓存，`--jinja --reasoning off`，`temp=0.0` 除非另行注明）；全程 0 报错、0 空 EOS、0 KB CMM 泄漏。

### 3.1 单用户投机解码性能（不开投机 vs `DFlash2` 默认 `n_max=7`）

基于 5 层非因果 NPU Draft kernel（`~5.4 ms`）一次猜测 7 个 token，48 层融合无损 `Verify8` kernel（`~54.0–57.4 ms`）单次并行验证 8 个位置；原生 `decode` 为 `24.6 ms/step`（均速 `40.05 t/s`）；低接受率场景由单用户自适应门控平滑守底。

| 测试场景 | 不开投机 (`off`) | **DFlash2（默认 `n_max=7`）** | DFlash2 提速 / 说明 |
|---|---:|---:|---|
| 代码生成（`short`） | 40.2 t/s | **93.8 t/s**（净会话 **99.6 t/s**） | **2.33×–2.48×**（73.8%–76.8% 接受率） |
| 数学推导（`maclaurin_t0`，512 tok） | 39.9 t/s | **96.1 t/s** | **2.41×**（80.4% 接受率；1,536 tok 长输出达 **105.2–107.2 t/s**，90.1% 接受率 / 均长 7.31） |
| 非贪心采样（`maclaurin`, `T=0.6`） | 38.9 t/s | **88.9 t/s** | **2.29×** · 温度采样直通（74.9% 接受率） |
| HTML / SVG 动画（`svg_pelican`） | 39.8 t/s | **60.7 t/s** | **1.53×**（42.5% 接受率） |
| 2K 摘要（`p2k`） | 40.5 t/s | **47.9 t/s** | **1.18×** |
| 4K 摘要（`p4k`） | 40.6 t/s | **48.7 t/s** | **1.20×** |
| 8K 摘要（`p8k`） | 41.0 t/s | **53.9 t/s** | **1.32×** |
| 60K 大海捞针（`n60k`，60K prompt） | 40.2 t/s | **54.5 t/s** | **1.36×** · 精确召回 |
| 中文自由续写（`chinese`） | 39.5 t/s | **37.7 t/s** | **0.96×** · 自适应门控守底 |
| **9 场景算术均速** | **40.05 t/s** | **64.68 t/s** | **1.61×** |

> 输出长度口径说明：上表 9 场景均采用 `max_tokens=512`（`short` 代码 `93.8–99.6 t/s`）；在 `max_tokens=1536` 长输出数学推导（Maclaurin）下，32-Slab `PLE_CMM` + DFlash2 `1×8` 实测达 **105.2–107.2 t/s**（`90.1%` 接受率，单步均长 `7.31/8`）。

### 3.2 单用户 Prefill 与 256K 长上下文大海捞针

256K 全开服务端（`-c 262144 -b 4096 -ub 4096`，含 ViT 与 DFlash2，无 `.bin` 直载，采用无损 BF16-KV `qsa.dense` / `qsa.tuned` / `qsa.sparse` + 分桶 FP32 GDN + 单次 `ple` / `embed`）：

| Prompt 长度 | Token 数 | Prefill 速度 | 纯 Decode（OFF） | DFlash2 解码 | 大海捞针召回 |
|---|---:|---:|---:|---:|---|
| 2K (`p2k.txt`) | 2,001 | **1,086 t/s** | 40.5 t/s | **47.9 t/s** | — |
| 4K (`p4k.txt`) | 3,985 | **1,334 t/s** | 40.6 t/s | **48.7 t/s** | — |
| 8K (`p8k.txt`) | 8,044 | **1,505 t/s** | 41.0 t/s | **53.9 t/s** | — |
| 60K (`n60k.txt`) | 60,047 | **1,262 t/s** | 40.2 t/s | **54.5 t/s** | **PASS** |
| 200K (`n200k.txt`) | 200,062 | **1,186 t/s** | 38.4 t/s | **34.3 t/s** | **PASS** |
| 250K (`n250k.txt`) | 250,062 | **1,167 t/s** | 37.6 t/s | **40.0 t/s** | **PASS** |

### 3.3 多用户并发性能（`-np 1 / 2 / 4 / 8`，`-c 262144 -kvu`）

统一 256K 动态分页 KV 池（`-np 8 -c 262144 -kvu`，`max_tokens=256`，`temp=0.0`，无 `.bin` 直载）；`NP=2..4` 自动路由至 **`DFlash2 4×8`** (`n_max=7`)，`NP=5..8` 自动路由至 **`DFlash2 8×4`** (`n_max=3`)：

| 并发配置 | 负载场景 | 纯 `Batch8` 聚合（人均） | **`DFlash2 4×8 / 8×4` + 门控聚合（人均）** | 对比 `Batch8` / 说明 |
|---|---|---:|---:|---|
| **1 并发（单用户）** | 代码数学 / 混合 / 中文对话 | 39.5–40.2 t/s | **86.7 / 61.4 / 36.6 t/s** | 单用户走 `Verify8`（`1×8`），零回退 |
| **2 并发（`4×8`）** | 2× 代码/数学 (`peak`) | 49.4 t/s (24.6/u) | **90.8 t/s** (**47.2/u**) | **1.84×**（人均 **1.92×**） |
| **2 并发（`4×8`）** | 2× 混合 / 2× 中文对话 | 49.6 / 49.2 t/s | 46.5 / 47.9 t/s | 组级自适应门控守底 |
| **4 并发（`4×8`）** | 4× 代码/数学 (`peak`) | 65.6 t/s (16.3/u) | **105.0 t/s**（**29.4/u**） | **1.60×**（人均 **1.80×**；128-tok **103.8 t/s**, **32.3/u**） |
| **4 并发（`4×8`）** | 4× 混合负载 (`mixed`) | 65.9 t/s (16.4/u) | **70.9 t/s**（**25.9/u**） | **1.08×**（人均 **1.58×**） |
| **4 并发（`4×8`）** | 4× 中文对话 (`cn_chat`) | 67.0 t/s (16.7/u) | **65.5 t/s**（**16.4/u**） | 自动无缝切 `Batch8`（仅 2.2% 探测开销） |
| **8 并发（`8×4`）** | 8× 代码/数学 (`peak`) | 86.9 t/s (10.8/u) | **138.1 t/s**（**18.6/u**，wall 110.9 t/s） | **1.59×**（人均 **1.72×**） |
| **8 并发（`8×4`）** | 8× 混合负载 (`mixed`) | 84.1 t/s (10.5/u) | **98.5 t/s**（**15.5/u**） | **1.17×**（人均 **1.48×**） |
| **8 并发（`8×4`）** | 8× 中文对话 (`cn_chat`) | 88.8 t/s (11.1/u) | **87.3 t/s**（**10.9/u**） | 自动无缝切 `Batch8`（仅 1.7% 探测开销） |
| **4 路并发 Prefill** | 4× ~1,135 tok 打包 Prefill | — | **941.6 t/s**（4,538 tok 聚合） | **跨槽打包 Prefill（+40.9%）**，共享 MoE 读取波次 |

> 口径说明：聚合速度为 `总生成 token / 最慢槽解码耗时`（`agg_eval`）；人均速度为各用户 `predicted_per_second` 均值。`-np 8 -c 262144 -kvu` + DFlash2（`1×8` + `4×8` + `8×4`）+ 自动 32-Slab `20.25 GiB` PLE 缓存全开峰值 CMM 占用 **98.7 / 112 GiB**（仍余 **13.3 GiB**，退出 0 KB 泄漏）。

<details>
<summary>展开：NPU 算子矩阵、32-Slab PLE 缓存与多用户并发回归详情</summary>

- **6 枚多用户无损 NPU 算子**（共 74.2 MB，全部通过硬件屏障与访存一致性校验，零额外目标权重 CMM）：
  - `q38fn_dec_batch8.axmodel`（18.24 MB）：动态活跃批 `B = 1..8`，256K 动态分页 QSA KV 池，独立槽位 FP32 GDN 状态与页表；
  - `q38fn_dflash2_draft_4x8.axmodel`（6.09 MB）+ `q38fn_verify_4x8_fused.axmodel`（21.03 MB）：服务 `NP=2..4` 并发（`n_max=7`，每轮验证 `4×8 = 32` 位置，单次 `df2_draft_4x8` `6.5 ms` + `df2_verify_4x8` `123.9–129.0 ms`），组级自适应门控阈值 `mean_len < 2.50` 切换 `Batch8`；
  - `q38fn_dflash2_draft_8x4.axmodel`（6.14 MB）+ `q38fn_verify_8x4_fused.axmodel`（21.46 MB）+ `q38fn_lm_head32.axmodel`（1.27 MB）：服务 `NP=5..8` 并发（`n_max=3`，每轮验证 `8×4 = 32` 位置，单次 `df2_draft_8x4` `7.5 ms` + `df2_verify_8x4` `164.9–165.3 ms`），组级自适应门控阈值 `mean_len < 1.85` 切换 `Batch8`；`4×8` 与 `8×4` 共享统一 32 行 `h_final` / `lm_head32` 与原生 `T=8` 双缓冲 GDN delta 池。
- **32-Slab `20.25 GiB` CMM 热行 PLE 缓存**：
  - 将 `2^26 = 67,108,864` 槽位切分为 32 个 2 的幂次 Slab（每 Slab `2^21` 槽位 = `648.00 MiB` 精确 4 KiB 对齐），无碎片、O(1) 无分支哈希查表；基于 `anonymous` CMM 分区自动自适应分档（`20.25 -> 10.125 -> 5.0625 GiB -> off`，始终保留 `≥ 10 GiB` CMM 余量），单/多用户实测热行命中率达 `38.7%–53.2%`。
- **完整正确性与并发隔离回归**（`-np 8 -c 262144 -kvu`，0 报错，0 空 EOS，0 KB CMM 泄漏）：
  - `distinct_np4_t06`（4 路并发 `T=0.6` 走 `4×8` + `lm_head32`）：**4/4 PASS**；
  - `distinct_np8_t06`（8 路并发 `T=0.6` 走 `8×4` + `lm_head32`）：**8/8 PASS**；
  - `packed_prefill_4x1000`（4 路并发 4,538 tok 打包 Prefill）：**941.6 t/s**，4/4 独立摘要零串扰；
  - `lcp4`（4 路多轮 Turn-2 + Turn-4 RAM 恢复）：**4/4 + 4/4** 精确召回零串话；
  - `vision_plus_text_4`（`bus.jpg` + 3 路文本并发）与单用户 `vlm_bus`（`pp=398.0 t/s, tg=35.8 t/s`）：**100% PASS**；
  - `ppl_dense_1024`：`PPL = 2.4689`（`mean_nll = 0.90379`，`top1 = 44/64`，`top5 = 59/64`，严格无损）。

</details>

---

## 4. 使用说明与关键配置

- **4 分片 GGUF 流式直载 CMM**：
  - 启动时按分片顺序流式读取 FP8 主模型权重，跳过 54.4 GB 的 PLE 分片（保持 SSD mmap），经异步刷写线程与 `POSIX_FADV_DONTNEED` 直写 69.36 GiB NPU 权重至 CMM（冷启动 **54–58 s**，峰值 OS 内存增量仅 1.31 GiB，零本地二次磁盘缓存）。
  - 默认 `GGML_AXERA_Q38F_BANKS_SOURCE=auto`：直接从 4 分片 GGUF 加载权重（如本地额外放置离线 `.bin` 亦可自动识别）。
- **自动 32-Slab `20.25 GiB` CMM 热行 PLE 缓存**：
  - 54 GiB n-gram 嵌入表（`per_layer_token_embd`）保留在 SSD 按需 mmap，默认依据 `anonymous` CMM 可用余量自动分配 **32-Slab 20.25 GiB**（`67,108,864` 槽位，保留 `≥ 10 GiB` CMM 余量；余量不足时自动降档至 `10.125 GiB` / `5.0625 GiB` 或关闭）；可通过 `PLE_CMM_MIB=<MiB>` 手动覆盖或 `PLE_CMM_MIB=0` 关闭；大批量 Prefill 自动旁路，避免冲刷 Decode 热行。
- **全矩阵投机解码与思考模式（含 Agent / MCP 工具调用建议）**：
  - DFlash2 仅 `llama-server` 支持，复用目标模型全部 NPU 权重与 KV/GDN 状态，零额外目标权重 CMM；单用户走 `1×8`（默认 `n_max=7`），2–4 并发自动切换 **`4×8`** (`n_max=7`)，5–8 并发自动切换 **`8×4`** (`n_max=3`)；多用户并发纯文本提示自动启用**跨槽打包 Prefill**（`GGML_AXERA_Q38F_PACKED_PREFILL=0` 可关闭）。
  - 纯文本对话与极速体验可使用默认 `--reasoning off`；接入 **Coding Agent / MCP 客户端**时，推荐使用 `agent-think-low` 预设（`--reasoning on --reasoning-effort low --spec-draft-n-max 5 --temp 0.6 --top-p 0.95 --top-k 20`），避免关闭思考导致工具调用前过早结束输出，同时保持极短思考开销与高触发率。
- **Prefill 批大小与兼容性**：
  - 手动调用 `llama-server` / `llama-completion` 时建议保留 `-b 4096 -ub 4096`（`run.sh` 已内置）；多并发请务必传入 `-np <2..8> -kvu`。
  - 运行时独占 NPU 4 核；仅本仓库对应的 `llama.cpp` fork 可加载此 GGUF 架构。

---

## 5. 文件清单与正确性

| 文件 / 目录 | 说明 | 大小 / 校验 |
|---|---|---|
| `qwen3.8-flash-next-fp8-0000{1..4}-of-00004.gguf` | 主模型（FP8，4 分片），启动时流式直载 CMM，加载指向第 1 片 | 共 **129.2 GB**（120.3 GiB），校验见 `PACKAGE.md5` |
| `mmproj-qwen3.8-flash-next-bf16.gguf` | 视觉编码器（BF16） | 908 MB，md5 `5f31c507e476a1a94f5e50ddd5fb856a` |
| `bin/` | ARM64 可执行程序（`01e86149c`：`llama-server` / `llama-completion` / `llama-mtmd-cli` / `llama-perplexity` / `llama-cli`） | 90 MB |
| `kernels/` | 35 枚无损 NPU kernel（22 枚新版 Prefill 算子 + `decode` + `vit` + DFlash2 `1×8` / `4×8` / `8×4` + `Batch8` + `LM_Head{8,32}`）及 DFlash2 Draft 权重、`bind.json`、`manifest.json`、`dflash2-banks.json`、`kernels.md5` | `dflash2-npu-banks.bin` 666 MB、`dflash2-selector-cpu.bin` 254 MB（整包约 **123 GiB**） |
| `model.json` | `ax-model-manager` 7 套预设配置（v6，内置 `agent-think-low`、`-ctxcp` 前缀缓存、`4×8`/`8×4` 多用户与推荐默认采样） | — |
| `run.sh` / `bench.sh` | 统一启动脚本（自动 20.25 GiB PLE 缓存 + `4×8`/`8×4` + 打包 Prefill）与基准复现脚本 | — |

**正确性验证摘要**：
- **4 分片 GGUF 直载与算子一致性校验**：56.25 GiB 路由专家 bank、7.03 GiB 专家 scale 与全部 18 个 dense 端口校验 **100% 比特一致**；全部 30 枚新版 `.axmodel` 算子均通过硬件屏障与访存一致性校验。
- **无损算子与长上下文**：`ppl_dense_1024` 实测 `PPL = 2.4689`；60K、200K、250K 大海捞针全部 100% 精确召回。
- **视觉与多并发隔离**：`bus.jpg` 在单用户与 4 路文本并发混合下均准确识别蓝白 EMT 电动公交与 `"cero emisiones"` 标识；`distinct_np4_t06`、`distinct_np8_t06`、`packed_prefill_4x1000`、`lcp4` 与 `vision_plus_text_4` 全部 0 报错、0 空 EOS、0 KB CMM 泄漏通过。（注：NPU 多核归约下运行间非逐比特确定，同一请求 `temperature=0` 重复发送可能存在细微续写差异。）

---

## 6. 源码与更新日志

- **llama.cpp**：[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp/tree/qwen38-fn-multiuser) (`qwen38-fn-multiuser` @ `01e86149c`)
- **ax-dsl-kernels**：[ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels/tree/qwen38-fn-multiuser) (`qwen38-fn-multiuser` @ `8fd7d2b`)
- **ax-model-manager**：[AXERA-TECH/ax-model-manager](https://github.com/AXERA-TECH/ax-model-manager) (`>= v0.8.5`)

### 版本记录

- **2026-12-27**（`01e86149c`）：**无损长窗 Prefill 重构 + `4×8` 多用户 DFlash2 + 跨槽打包 Prefill + 32-Slab 20.25 GiB PLE 缓存**
  - **新版无损 Prefill 算子**：22 枚精简 Prefill 算子（单次 `embed` / `ple` + 分桶 FP32 GDN + `qsa.dense` / `qsa.tuned` / `qsa.sparse` / `qsa.pm.qo` + 5 档 MoE），替代旧版 60+ 分片算子；2K–250K Prefill 提升至 **1,086 / 1,334 / 1,505 / 1,262 / 1,186 / 1,167 t/s**，60K/200K/250K 大海捞针 100% PASS。
  - **全量无损融合算子与 `4×8` 多用户 DFlash2**：新增 `q38fn_dflash2_draft_4x8` + `q38fn_verify_4x8_fused`（`NP=2..4` 启用 `n_max=7`），2 并发达 **90.8 t/s**（**47.2/u**）、4 并发达 **105.0 t/s**（**29.4/u**）；`NP=5..8` 走 `8×4` 达 **138.1 t/s**（**18.6/u**）；单用户均速提升至 **40.05 t/s**（OFF）/ **64.68 t/s**（DFlash2，`max_tokens=512`；`svg_pelican` **60.7 t/s**，1,536 tok 数学峰值 **107.2 t/s**）。
  - **跨槽打包 Prefill 与 32-Slab `20.25 GiB` PLE 缓存**：4 路并发 1K 提示共享 MoE 读取波次达 **941.6 t/s** (**+40.9%**)；32-Slab `20.25 GiB`（`67.1M` 槽位）CMM 热行缓存自动适配 `anonymous` 分区并保留 `13.3 GiB` CMM 余量（峰值 `98.7 / 112 GiB`）；冷启动缩短至 **54–58 s**，修复多路 `GGML_AXERA_ARGMAX` 首 token 串槽与 CMM OOM 回退，全部 30 枚新版算子均通过硬件屏障与访存一致性校验。
- **2026-12-20**（`320d29834`）：**多用户并发 + 无损 DFlash2 + Agent 前缀缓存修复 + 4 分片 GGUF 直载发布**
  - 首发 1–8 路多用户并发（`Batch8` + `DFlash2 8×4` + `LM_Head32`）、单用户无损 DFlash2、10.125 GiB PLE 热行缓存与 4 分片 GGUF 直载，整包精简至 123 GiB。
- **2026-12-16**：融合 kernel 版本上线。
- **2026-12-10**：首发版本，支持文本 + 图像输入，上下文最长 262144。
