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

在爱芯 **AX8860 / AX8860P** 上用 `llama.cpp` 运行 **Qwen3.8-Flash-Next**（125B-A6B，48 层混合 GDN/QSA MoE，512 专家 / 每 token 激活 10 个，支持文本 + 图像输入，最长 **256K** 上下文），内置严格无损的直接 NPU **DFlash2 投机解码**、**1–8 路多用户并发**（`-np 1..8 -kvu`）、**10.125 GiB CMM 热行 PLE 缓存**与 **4 分片 GGUF 流式直载 CMM**，提供 OpenAI 兼容服务。

---

## 1. 核心性能一览

> 实测环境：AX8860P / A256S Kit（4 核 NPU，LPDDR5X-8533，16 GiB OS + 112 GiB CMM，SDK `V0.11.0`，兼容 `V0.9.0+`；提交 `320d29834`），无 `.bin` 4 分片 GGUF 直载，默认关闭思考（`--reasoning off`），全程严格 N0/N1 无损验证（`DISABLE_BF16_NMC=1`、BF16 KV、FP32 GDN 状态）。

| 维度 | 实测性能 | 核心亮点 |
|---|---|---|
| **单用户极速（DFlash2 默认开启）** | 代码 **96.1–101.2 t/s** · 数学 **97.7 t/s** · 非贪心（`T=0.6`）**85.0 t/s** · SVG **53.2–58.3 t/s** · 2K–8K 摘要 **47.7–50.9 t/s** | 较不开投机最高 **2.80×** 提速，9 场景均速 **62.8 t/s**，高熵自适应守底，零额外目标权重 CMM |
| **单用户基线（不开投机）** | Prefill **1,337 t/s**（8K）/ **1,212 t/s**（4K）；Decode **36.2–38.0 t/s**（60K **37.4 t/s**） | 48 层融合无损 Decode 稳定输出，60K 长上下文几乎无衰减，Host 零气泡 |
| **多用户并发（`-np 2 / 4 / 8`）** | 4 并发聚合 **93.2 t/s**（单人 **25.3 t/s**，128-tok 达 **101.4 t/s**）；8 并发聚合 **125.7 t/s**（单人 **16.7 t/s**；无投机 `Batch8` 稳态 **81.9–86.6 t/s**） | 共享 MoE 带宽，单次启动 `8×4` DFlash2 + 组级自适应无缝切换 `Batch8` |
| **256K 超长上下文** | 60K / 200K / 250K Prefill **1,053 / 872 / 849 t/s**；60K 解码 **48.6 t/s** · 250K 满窗 **33.2 t/s** | 60K / 200K / 250K 大海捞针 100% 精确召回，支持 68K 长文并发 |
| **多轮前缀缓存与 PLE 加速** | LCP + RAM Cache 多轮 100% 命中（**43.8–49.5 t/s**）；54 GiB SSD PLE 配 **10.125 GiB CMM 热行缓存** | 热门词表命中率 40%–94%，大批量 Prefill 自动旁路不污染热行 |
| **4 分片 GGUF 流式直载 CMM** | 冷启动 **62–66 s**（峰值 OS 内存增量仅 **1.31 GiB**）；`-np 8 -c 262144` 运行态 CMM **91.5 / 112 GiB** | 整包仅 **123 GiB**，无需额外离线 `.bin` 副本与二次缓存，满载仍余 **22.6 GiB** CMM |

---

## 2. 快速开始

**环境要求**：**128 GB 内存版** AX8860 / AX8860P 开发板（推荐通过 [`ax-config`](https://github.com/AXERA-TECH/ax-config) 配置为 **16 GiB OS + 112 GiB CMM**），兼容 SDK `V0.9.0+`；模型文件建议放在 NVMe SSD 上。HF 下载文件不含执行权限，统一用 `sh` 调用脚本。

### 2.1 下载模型

```sh
hf download AXERA-TECH/Qwen3.8-Flash-Next-AX8860-llama.cpp --local-dir Qwen3.8-Flash-Next
cd Qwen3.8-Flash-Next
```

### 2.2 启动 OpenAI 兼容服务（按场景选一条）

```sh
# ① 单用户极速（默认 32K 上下文 + DFlash2 n_max=7 + 10.125 GiB PLE 缓存 + 关闭思考）
sh run.sh -s 8080

# ② Agent / MCP / WorkBuddy 推荐（128K + 轻量思考 low + DFlash2 n_max=5 + temp=0.6）
CTX=131072 REASONING=on REASONING_EFFORT=low DFLASH_NMAX=5 sh run.sh -s 8080

# ③ 单用户 256K 全上下文服务
CTX=262144 sh run.sh -s 8080

# ④ 4 路多用户并发（自动启用 -kvu 统一动态分页 KV 池 + Batch8 / DFlash2 8x4）
NP=4 CTX=131072 sh run.sh -s 8080

# ⑤ 8 路多用户并发 + 256K 共享上下文池（CMM 占用 91.5 / 112 GiB）
NP=8 CTX=262144 sh run.sh -s 8080
```

常用切换与命令行工具：

```sh
sh run.sh "The capital of France is" 64              # 单次文本补全
sh run.sh -i bus.jpg "请描述这张图片。" 256           # 图文理解
sh run.sh -c                                         # 终端多轮对话
DFLASH=0 sh run.sh -s 8080                           # 关闭投机解码（纯原生 / 多用户切 Batch8）
PLE_CMM_MIB=0 sh run.sh -s 8080                      # 关闭 10.125 GiB PLE CMM 热行缓存（纯 SSD mmap）
sh bench.sh                                          # 一键复现基础性能
```

> 冷启动加载约 **62–66 秒**（直接从 4 分片 FP8 GGUF 流式解包至 CMM，零本地二次磁盘缓存，峰值 OS 内存增量约 1.3 GiB）。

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

仓库根目录已内置 `model.json`（兼容 [`ax-model-manager`](https://github.com/AXERA-TECH/ax-model-manager) `>= v0.8.5`；所有预设均启用混合循环前缀缓存 `-ctxcp` 与推荐采样 `temp=0.6 / top_p=0.95 / top_k=20`），导入后可直接在界面选择 7 套预设：

| 预设 Profile | 并发 `-np` | 上下文 `-c` | 缓存 (`ctxcp / cache_ram`) | 投机解码 | 思考模式 | 适用场景 |
|---|---:|---:|---|---|---|---|
| `default` | 1 | 32K | `6 / 6144 MiB` | DFlash2 (`n_max=7`) | 关闭 (`off`) | 默认单用户极速体验 |
| `agent-think-low` | 1 | 128K | `6 / 6144 MiB` | DFlash2 (`n_max=5`) | 轻量思考 (`on / low`) | **Agent / MCP / WorkBuddy 工具调用推荐** |
| `long-256k` | 1 | 256K | `6 / 6144 MiB` | DFlash2 (`n_max=7`) | 关闭 (`off`) | 256K 长文档问答与检索 |
| `long-256k-think` | 1 | 256K | `6 / 6144 MiB` | DFlash2 (`n_max=5`) | 按需 (`auto`) | 256K 长上下文 + 按需思考 |
| `multi-4` | 4 | 128K (`-kvu`) | `4 / 2048 MiB` | DFlash2 (`8×4` + 门控) | 关闭 (`off`) | 4 并发高吞吐服务 |
| `multi-8` | 8 | 128K (`-kvu`) | `2 / 2048 MiB` | DFlash2 (`8×4` + 门控) | 关闭 (`off`) | 8 并发高吞吐服务 |
| `multi-8-256k` | 8 | 256K (`-kvu`) | `2 / 0 MiB` | DFlash2 (`8×4` + 门控) | 关闭 (`off`) | 8 并发 + 256K 统一动态分页 KV 池 |

---

## 3. 详细性能基准

> 以下均在 **AX8860P / A256S Kit**（LPDDR5X-8533，16 GiB OS + 112 GiB CMM，256K 服务端，无 `.bin` 4 分片 GGUF 直载，10.125 GiB PLE CMM 热行缓存，`--jinja --reasoning off`，`temp=0.0` 除非另行注明）实板测得。

### 3.1 单用户投机解码性能（不开投机 vs `DFlash2` 默认 `n_max=7`）

基于 5 层非因果 NPU Draft kernel（`~5.4 ms`）一次猜测 7 个 token，48 层融合无损 `Verify8 v3` kernel（`~58.7 ms`，有效离散带宽 `177–185 GB/s`）单次并行验证 8 个位置；低接受率场景由单用户自适应门控平滑守底，不低于原生解码速度。

| 测试场景 | 不开投机 (`off`) | **DFlash2（默认 `n_max=7`）** | DFlash2 提速 / 说明 |
|---|---:|---:|---|
| 代码生成（`short`） | 36.2 t/s | **96.1 t/s**（净会话 **98.9–101.2 t/s**） | **2.65×–2.80×** |
| 数学推导（`maclaurin_t0`） | 37.6 t/s | **97.7 t/s** | **2.60×** |
| 非贪心采样（`maclaurin`, `T=0.6`） | 37.6 t/s | **85.0 t/s** | **2.26×** · 温度采样直通 |
| HTML / SVG 动画（`svg_pelican`） | 37.4 t/s | **53.2 t/s**（净会话 **58.3 t/s**） | **1.42×–1.56×** |
| 2K 摘要（`p2k`） | 37.6 t/s | **50.3 t/s** | **1.34×** |
| 4K 摘要（`p4k`） | 37.6 t/s | **50.9 t/s** | **1.35×** |
| 8K 摘要（`p8k`） | 38.0 t/s | **47.7 t/s**（`ADAPTIVE=1` **49.7 t/s**） | **1.25×–1.31×** |
| 60K 大海捞针（`n60k`，67.9K prompt） | 37.4 t/s | **48.6 t/s** | **1.30×** · 精确召回 |
| 中文自由续写（`chinese`） | 37.3 t/s | **36.1 t/s** | **0.97×** · 自适应门控守底 |
| **9 场景算术均速** | **37.4 t/s** | **62.8 t/s** | **1.68×** |

### 3.2 单用户 Prefill 与 256K 长上下文大海捞针

256K 全开服务端（`-c 262144 -b 4096 -ub 4096`，含 ViT 与 DFlash2，无 `.bin` 直载）：

| Prompt 长度 | Token 数 | Prefill 速度 | 纯 Decode（OFF） | DFlash2 解码 | 大海捞针召回 |
|---|---:|---:|---:|---:|---|
| 2K (`p2k.txt`) | ~2,000 | **932 t/s** | 37.6 t/s | **50.3 t/s** | — |
| 4K (`p4k.txt`) | ~3,900 | **1,212 t/s** | 37.6 t/s | **50.9 t/s** | — |
| 8K (`p8k.txt`) | ~7,800 | **1,337 t/s** | 38.0 t/s | **47.7 t/s** | — |
| 60K (`n60k.txt`) | ~67,900 | **1,053 t/s** | 37.4 t/s | **48.6 t/s** | **PASS** |
| 200K (`n200k.txt`) | ~226,200 | **872 t/s** | 36.0 t/s | **32.8 t/s** | **PASS** |
| 250K (`n250k.txt`) | ~249,700 | **849 t/s** | 32.3 t/s | **33.2 t/s** | **PASS** |

### 3.3 多用户并发性能（`-np 1 / 2 / 4 / 8`，`-c 262144 -kvu`）

统一 256K 动态分页 KV 池（`-np 8 -c 262144 -kvu`，`max_tokens=256`，`temp=0.0`，无 `.bin` 直载）：

| 并发配置 | 负载场景 | 纯 `Batch8` 聚合（人均） | **`DFlash2 8×4` + 自适应门控聚合（人均）** | 对比 `Batch8` / 说明 |
|---|---|---:|---:|---|
| **1 并发（单用户）** | 代码数学 / 混合 / 中文对话 | 36.2–37.6 t/s | **83.5 / 62.7 / 34.8 t/s** | 单用户走 `Verify8`，零回退 |
| **2 并发** | 2× 代码/数学 (`peak`) | 48.4 t/s (24.2/u) | **74.8 t/s** (**38.1/u**) | **1.55×** |
| **2 并发** | 2× 混合 / 2× 中文对话 | 48.0 / 48.1 t/s | 46.3 / 46.6 t/s | 门控自动护底 |
| **4 并发** | 4× 代码/数学 (`peak`) | 65.6 t/s (16.4/u) | **93.2 t/s**（**25.3/u**） | **1.42×** · 128-tok 达 **101.4 t/s** |
| **4 并发** | 4× 混合负载 (`mixed`) | 65.1 t/s (16.3/u) | **70.5 t/s**（**22.5/u**） | **1.08×** · 人均 **1.38×** |
| **4 并发** | 4× 中文对话 (`cn_chat`) | 65.9 t/s (16.5/u) | **64.4 t/s**（**16.2/u**） | 自动无缝切 `Batch8`（仅 2.2% 探测开销） |
| **8 并发** | 8× 代码/数学 (`peak`) | 84.9 t/s (10.7/u) | **125.7 t/s**（**16.7/u**，wall 102.6 t/s） | **1.48×** |
| **8 并发** | 8× 混合负载 (`mixed`) | 81.9 t/s (10.3/u) | **87.5 t/s**（**13.7/u**） | **1.07×** · 人均 **1.33×** |
| **8 并发** | 8× 中文对话 (`cn_chat`) | 86.6 t/s (10.9/u) | **84.1 t/s**（**10.6/u**） | 自动切 `Batch8`（~66% 有效带宽利用率） |

> 口径说明：聚合速度为 `总生成 token / 最慢槽解码耗时`（`agg_eval`）；人均速度为各用户 `predicted_per_second` 均值。`-np 8 -c 262144 -kvu` + DFlash2 + 10.125 GiB PLE 缓存全开 CMM 占用 **91.5 / 112 GiB**（仍余 **22.6 GiB**）。

<details>
<summary>展开：底层硬件利用率、多用户 NPU 算子架构与 10 套并发隔离回归详情</summary>

- **底层硬件利用率**（A256S NPU 有效带宽上限 250 GB/s）：
  - 单用户 `Verify8 v3` 有效带宽达 **177–185 GB/s**（高于普通 `decode` 的 `172 GB/s`），单轮 65–67 ms 中 `df2_verify8` 占 **88.5%** （`58.66 ms`）、`df2_draft` 占 **8.2%** （`5.43 ms`）、Host n-gram 仅 **1.2%** （`0.77 ms`）。
  - 8 并发纯 `Batch8` 达 `~94.2 ms/step`（每步覆盖 ~35–40 个唯一专家/层，约 15.5 GB 有效权重量），实测有效带宽约 **165 GB/s**（~66% MBU）。
- **4 枚多用户无损 NPU 算子**（共 49.8 MB，0 OCM spill，零额外目标权重 CMM）：
  - `q38fn_dec_batch8.axmodel`（19.45 MB）：动态活跃批 `B = 1..8`，256K 动态分页 QSA KV 池（512 页 × 512 token），独立槽位 FP32 GDN 状态与页表；
  - `q38fn_dflash2_draft_8x4.axmodel`（6.45 MB）+ `q38fn_verify_8x4_fused.axmodel`（22.65 MB）+ `q38fn_lm_head32.axmodel`（1.27 MB）：单次启动服务 2–8 路并发（`S × 4 ≤ 32` token/轮），组级自适应门控在平均接受长度 `< 2.15` 时原子切换至 `Batch8`。
- **10 套多用户正确性与隔离回归**（`-np 8 -c 262144 -kvu`，`LOG_ERRORS: ZERO_ERRORS`）：
  - `batch4`（40.5 t/s）、`batch8`（45.1 t/s）、`temp06_4`（34.2 t/s）、`temp06_8`（43.7 t/s）、动态升降并发 `dyn141`（1→4→1：78.7 / 40.8 / 108.9 t/s）、多轮 `lcp4` ×3（12/12 Turn2 + 12/12 Turn4 RAM 恢复精确命中零串话）、多模态 `vision4`（`bus.jpg` + 3 路文本并发零串扰）、长上下文 `needle60k`（68,070 tok @ `pp=1015.5 / tg=37.1 t/s` + 2 路并发文本精确召回）全部 **100% PASS**。

</details>

---

## 4. 使用说明与关键配置

- **4 分片 GGUF 流式直载 CMM**：
  - 启动时按分片顺序流式读取 FP8 主模型权重，跳过 54.4 GB 的 PLE 分片（保持 SSD mmap），经异步刷写线程与 `POSIX_FADV_DONTNEED` 直写 69.36 GiB NPU 权重至 CMM（峰值 OS 内存增量仅 1.31 GiB，零本地二次磁盘缓存）。
  - 默认 `GGML_AXERA_Q38F_BANKS_SOURCE=auto`：直接从 4 分片 GGUF 加载权重（如本地额外放置离线 `.bin` 亦可自动识别）。
- **10.125 GiB CMM 热行 PLE 缓存**：
  - 54 GiB n-gram 嵌入表（`per_layer_token_embd`）保留在 SSD 按需 mmap，配合 `GGML_AXERA_Q38F_PLE_CMM_MIB=10368`（默认自动启用，CMM 余量 `< 24 GiB` 时自动降档至 5 GiB 或关闭）缓存热点词表行；大批量 Prefill（`n > 16`）自动旁路，避免冲刷 Decode 热行。
- **投机解码与思考模式（含 Agent / MCP 工具调用建议）**：
  - DFlash2 仅 `llama-server` 支持，复用目标模型全部 NPU 权重与 KV/GDN 状态，零额外目标权重 CMM；单用户默认 `n_max=7`，2–8 并发自动切换 `8×4`（`n_max=3`）。
  - 纯文本对话与极速体验可使用默认 `--reasoning off`；接入 **WorkBuddy / MCP / 多工具 Agent** 时，推荐使用 `agent-think-low` 预设（`--reasoning on --reasoning-effort low --spec-draft-n-max 5 --temp 0.6 --top-p 0.95 --top-k 20`），避免关闭思考导致工具调用前过早结束输出，同时保持极短思考开销与高触发率。
- **Prefill 批大小与兼容性**：
  - 手动调用 `llama-server` / `llama-completion` 时建议保留 `-b 4096 -ub 4096`（`run.sh` 已内置）；多并发请务必传入 `-np <2..8> -kvu`。
  - 运行时独占 NPU 4 核；仅本仓库对应的 `llama.cpp` fork 可加载此 GGUF 架构。

---

## 5. 文件清单与正确性

| 文件 / 目录 | 说明 | 大小 / 校验 |
|---|---|---|
| `qwen3.8-flash-next-fp8-0000{1..4}-of-00004.gguf` | 主模型（FP8，4 分片），启动时流式直载 CMM，加载指向第 1 片 | 共 **129.2 GB**（120.3 GiB），校验见 `PACKAGE.md5` |
| `mmproj-qwen3.8-flash-next-bf16.gguf` | 视觉编码器（BF16） | 908 MB，md5 `5f31c507e476a1a94f5e50ddd5fb856a` |
| `bin/` | ARM64 板端程序（`320d29834`：`llama-server` / `llama-completion` / `llama-mtmd-cli` / `llama-perplexity` / `llama-cli`） | 90 MB |
| `kernels/` | 全部无损 NPU kernel（单用户 `decode` + Prefill `r{256..2048}` + DFlash2 + 多用户 `Batch8` / `8×4`）及 DFlash2 Draft 权重、`kernels.md5` | `dflash2-npu-banks.bin` 666 MB、`dflash2-selector-cpu.bin` 254 MB（整包约 **123 GiB / 131.4 GB**） |
| `model.json` | `ax-model-manager` 7 套预设配置（v5，内置 `agent-think-low`、`-ctxcp` 前缀缓存与推荐默认采样） | — |
| `run.sh` / `bench.sh` | 统一启动脚本与基准复现脚本 | — |

**正确性验证摘要**：
- **4 分片 GGUF 直载一致性**：56.25 GiB 路由专家 bank、7.03 GiB 专家 scale 与全部 18 个精确 dense 端口主机校验 **100% 比特一致**，`-c 256 --chunks 3` 内部中文测试集 PPL 实测 `37.06`。
- **无损算子与大海捞针**：`decode.axmodel` 与 `Verify8 v3` 均在 `DISABLE_BF16_NMC=1` 下通过逐字符贪心验证；60K、200K、250K 单用户及 68K 多用户并发大海捞针全部精确召回。
- **视觉与多并发隔离**：`bus.jpg` 在 CLI、单用户与 4 并发文本混合下均准确识别蓝白 EMT 电动公交与 `"cero emisiones"` 标识；10 套多用户回归（含多轮 RAM Cache 恢复与 `temp=0.6`）全部零报错通过。（注：NPU 多核归约下运行间非逐比特确定，同一请求 `temperature=0` 重复发送可能存在细微续写差异。）

---

## 6. 源码与更新日志

- **llama.cpp**：[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp/tree/qwen38-fn-multiuser) (`qwen38-fn-multiuser` @ `320d29834`)
- **ax-dsl-kernels**：[ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels/tree/qwen38-fn-multiuser) (`qwen38-fn-multiuser` @ `2c6964c`)
- **ax-model-manager**：[AXERA-TECH/ax-model-manager](https://github.com/AXERA-TECH/ax-model-manager) (`>= v0.8.5`)

### 版本记录

- **2026-12-20**（`320d29834`）：**多用户并发 + 无损 DFlash2 + Agent 前缀缓存修复 + 4 分片 GGUF 直载发布**
  - **1–8 路多用户并发**（`-np 1..8 -kvu`）：新增 4 枚无损多用户 NPU 算子（`Batch8` + 单次启动 `DFlash2 8×4` + `LM_Head32`，共 49.8 MB）、256K 统一动态分页 KV 池与组级自适应门控；4 并发聚合 **93.2–101.4 t/s**，8 并发聚合 **125.7 t/s**（纯 `Batch8` 稳态 **81.9–86.6 t/s**），通过 10 套并发隔离回归。
  - **单用户 DFlash2 与 PLE 热行缓存**：无损 `decode.axmodel` + `Verify8 v3`（默认 `n_max=7`）+ 10.125 GiB CMM PLE 热行缓存，单用户代码/数学峰值 **96.1–101.2 t/s**，9 场景均速 **62.8 t/s**。
  - **Agent / MCP 深度适配与混合前缀缓存**：新增 `N-1` 尾单 token Context Checkpoint 锚点、RAM Prompt Cache 陈旧 Checkpoint 自动裁剪与 `seqstate` 512-token 页边界防护；`model.json`（v5）新增 `agent-think-low`、统一开启 `-ctxcp` 与推荐采样（`temp=0.6 / top_p=0.95 / top_k=20`），整包精简至 **123 GiB**。
- **2026-12-16**：融合 kernel 版本上线。
- **2026-12-10**：首发版本，支持文本 + 图像输入，上下文最长 262144。
