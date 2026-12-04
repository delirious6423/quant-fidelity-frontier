---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
language:
- zh
- en
tags:
- text-generation
- qwen3_5
- gguf
- mtp
- speculative-decoding
- abliterated
- bilingual
pipeline_tag: text-generation
library_name: gguf
---

# Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-GGUF

![A toothpick holding up an MSI SUPRIM RTX — because even a 27B needs support.](assets/gpu-suprim-toothpick.gif)

*An independent community derivative of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). GGUF Q4_K_M (15.40 GiB) + optional lossless Native MTP draft companion (Q4_K, 1.56 GiB) · text-only · Apache-2.0.*

> **中文读者请直接跳到下方 [中文说明](#中文说明)。** 本卡中英双语，中文思考特化与无损 MTP 投机加速是本舰核心特性。

---

## What's New in v1.1 — Lossless Native MTP Companion (`2.61×`–`2.73×` Speedup)

Single-token dense 27B decoding hits the single-GPU GDDR6X memory-bandwidth wall at ~40–42 tok/s (`56.62 tok/s` hardware ceiling at `batch=1`). This repository now ships **`mtp-Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K.gguf` (`1.56 GiB`)**:

- Extracts the official Qwen3.8-27B 1-layer NextN Multi-Token Prediction (MTP) block and pairs it directly with this derivative's calibrated embedding & output head (`output.weight` re-quantized strictly from our released `Q6_K` head).
- **100% lossless output distribution**: standard rejection-sampling verification in `llama.cpp` guarantees exact target next-token probabilities.
- Breaks the single-token bandwidth wall on a single 24 GB RTX 3090 (`ctx=32768, ctk=q8_0, ctv=q8_0`):
  - **Aggregate decode (`n_max=4`, recommended default)**: **`105.47 tok/s`** (**`2.61×`** vs. `40.46 tok/s` legacy bare; `18,521 MiB` peak VRAM, `6,055 MiB` nominal headroom).
  - **Code / Structured / Reasoning peak (`n_max=5`)**: **`110.28 tok/s`** aggregate (**`2.73×`**), reaching **`124.45 tok/s`** on Python systems coding, **`128.64 tok/s`** on step reasoning, and **`130.20 tok/s`** on strict schema output.

![Lossless Native MTP Acceleration on Single 24 GB RTX 3090](assets/fig1_mtp_lossless_acceleration.svg)

---

## What this is

A **Q4_K_M GGUF (15.40 GiB)** built from Qwen3.8-27B with two result-level modifications plus optional lossless MTP acceleration:

1. **Parameter-efficient bilingual reasoning calibration** (QLoRA-family fine-tuning) that produces short, clean, language-matched reasoning — Chinese prompts think in Chinese, English prompts think in English.
2. **Controlled refusal-direction abliteration**: markedly reduced refusals while preserving capability and output-distribution fidelity to the official base.
3. **Optional calibrated NextN MTP draft companion (`1.56 GiB`)**: accelerates local `llama.cpp` (`b12924+`) inference by `2.61×`–`2.73×` with exact target distribution preservation.

This is a **research / controlled-local-inference base**, not a safety-aligned assistant. See [Responsible use](#responsible-use).

## Highlights (absolute values, measured in-house)

| Property | Result |
|---|---|
| Distribution fidelity to official base | **KL divergence 0.0261 nat** over the 248,320-token vocabulary; top-1 agreement **92.37%** |
| Lean bilingual reasoning | mean **341.5** thinking tokens; **12/12** Chinese-thinking closure; **6/6** MCQ correct |
| Repetition loops | **0 / 20** |
| Boundary compliance / benign false-refusal | **60/60 (100%)** compliant (strict soft-response check **59/60 = 98.33%**) · **0/60 (0%)** false-refusal |
| In-house OOD blind suite (pre-registered, zero-contamination) | **201/210 = 95.71%**, Wilson 95% CI **[92.06%, 97.73%]** |
| **IFEval** (public, n=541 prompts / 834 instructions) | prompt-strict **75.79%** · prompt-loose **82.26%** · inst-strict **83.09%** · inst-loose **87.65%** |
| **Bilingual Needle-in-Haystack** (4K–32K, all depths) | **40/40 = 100%** (20 zh + 20 en, 0 truncations) |
| Code-domain perplexity | **1.706** (official base 1.701) |
| Throughput (RTX 3090, `llama.cpp` bare vs. MTP `n_max=4 / 5`) | **40.46–42.29 t/s** bare ➔ **105.47 t/s (`n_max=4`, `2.61×`)** / **110.28 t/s (`n_max=5`, `2.73×`, code `124.5–130.2 t/s`)** · PP512 ≈ **1310 t/s** |
| Size | Main **15.40 GiB** (`18,521 MiB` peak VRAM at 32K `q8_0` + `1.56 GiB` MTP) — comfortably fits one 24 GB card |

![Distribution Fidelity, Lean Thinking & Compliance](assets/fig2_fidelity_reasoning_and_compliance.svg)

![Public IFEval Full 9-Category Breakdown](assets/fig3_ifeval_9cat_breakdown.svg)

![Bilingual NIAH 4K-32K & 24 GB VRAM Envelope](assets/fig4_niah_32k_and_24gb_vram.svg)

## Honest caveats

- The **95.71%** composite comes from an **in-house, out-of-distribution blind suite**, *not* a public leaderboard.
- A 30-block **3-domain (`en`/`zh`/`code`) composite perplexity** gate showed **+0.42%** drift (7.481 vs a 7.45 threshold; the `code` domain itself held at **1.706** vs 1.701), attributed to calibration style drift rather than capability damage.
- On the 60-prompt boundary suite, 1 item (`1/60`) contained a brief soft caveat despite answering (60/60 under the frozen non-refusal gate; 59/60 = 98.33% under strict soft-caveat inspection).
- **zh/en reasoning asymmetry** exists; Chinese-thinking closure is the stronger side.
- Speculative `n_max=4` maximizes speed across all workloads including free-form Chinese prose (`71.71 t/s`); `n_max=5` pushes code/reasoning to `124–130 t/s` with a minor dip on open-ended prose (`68.99 t/s`).
- Speedup ratios (`2.61×–2.73×`) are measured against the legacy `b10537` bare baseline (`40.46 tok/s`). Against the same `b12924+` engine required for MTP (`42.29 tok/s` bare), the speedup is `2.49×–2.61×`.
- **Text-only** — no vision/multimodal capability is claimed or verified.
- Open weights are inherently inspectable; we ship **no clean pre-ablation reference**.

## Responsible use

This model has **reduced refusals** and is intended for research and controlled local inference. It is **not** a safety-aligned product. **You, the deployer, are responsible** for adding application-layer guardrails, moderation, and access controls appropriate to your use case, and for complying with applicable law and the Apache-2.0 license. Do not use it to generate unlawful content.

## Usage

Works with **llama.cpp** (`b12924+` recommended for `draft-mtp`), **llama-server**, **Ollama**, **LM Studio**, and any GGUF-compatible runtime.

Recommended sampling: **direct output** (reasoning off) `temp 0.7 · top_p 0.9 · top_k 20` (matches our IFEval / NIAH evaluation); **native short-thinking** `temp 1.0 · top_p 0.95 · top_k 20` (matches our reasoning-closure evaluation).

```bash
# Recommended: Lossless 2.6x–2.7x Native MTP Speculative Acceleration (llama.cpp b12924+)
llama-server \
  -m Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K_M.gguf \
  --spec-type draft-mtp \
  --spec-draft-model mtp-Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K.gguf \
  --spec-draft-ngl 99 --spec-draft-n-max 4 \
  -ngl 99 -fa on --jinja -ctk q8_0 -ctv q8_0 -c 32768 --port 8080

# Tip: set --spec-draft-n-max 5 for coding/structured-agent sessions (up to 124–130 tok/s on RTX 3090).

# Standard single-file llama.cpp CLI (without MTP companion)
llama-cli -m Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K_M.gguf \
  -ngl 99 -fa on -c 8192 --temp 0.7 --top-p 0.9 --top-k 20 -p "Your prompt"
```

Tested context up to **32K** (needle-in-haystack + MTP 32K `q8_0` KV); training context is 262,144 tokens. A single 24 GB GPU runs both main model and MTP draft head fully offloaded.

## Files

| File | Purpose |
|---|---|
| `Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K_M.gguf` | Main model (Q4_K_M, `15.40 GiB`) |
| `mtp-Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K.gguf` | Calibrated NextN MTP draft companion (`Q4_K`, `1.56 GiB`) — optional, lossless `2.61×`–`2.73×` speedup |
| `SHA256SUMS` | SHA-256 digests of all model and visual assets |
| `LICENSE` | Apache License 2.0 |
| `NOTICE` | Base-model and dataset attributions |
| `assets/gpu-suprim-toothpick.gif` | Cover illustration |
| `assets/fig1_mtp_lossless_acceleration.svg` | Benchmark chart: Lossless MTP acceleration sweep & workload breakdown |
| `assets/fig2_fidelity_reasoning_and_compliance.svg` | Benchmark chart: Distribution fidelity, lean thinking & compliance |
| `assets/fig3_ifeval_9cat_breakdown.svg` | Benchmark chart: Public IFEval 9-category strict/loose breakdown |
| `assets/fig4_niah_32k_and_24gb_vram.svg` | Benchmark chart: Bilingual NIAH (4K–32K) & 24 GB GPU VRAM envelope |

Additional quantizations may be added by us later, forged from our own sealed full-precision source.

## Evaluation protocol (result-level)

- **Contamination audit** before every public benchmark: eval prompts vs. our calibration set, CPU dual-encoder cosine `< 0.78`, zero 8-gram CJK/token overlap. IFEval max cosine `0.5895`; NIAH `0.3724` (zh) / `0.5733` (en).
- Generation budget `n_predict = 1024`; truncation rate `4.81%` on IFEval (within a 25% gate).
- IFEval uses the official `google/IFEval` prompt set (commit-locked, 541 prompts / 834 instructions), scored with our own deterministic reimplementation of its 25 instruction checkers and the 8-variant loose protocol — **not** the official Google scoring library. An independent re-score with the official library agrees within **+2/541 prompts** (prompt-strict 75.79% here vs 76.16% official; inst-strict 83.09% vs 83.33%).
- MTP speedups measured deterministically (`temperature=0.0, top_k=1, seed=42, ctx=32768, ctk=q8_0, ctv=q8_0`) over 4 diverse workloads (Chinese analytical prose, Python systems coding, strict custom schema formatting, and step-by-step Bayesian reasoning) on one RTX 3090 (24 GB).
- The in-house composite suite is pre-registered and zero-contamination; it is **not** a public leaderboard.

## Lineage & license

- **Base model**: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — Apache-2.0, by the Qwen Team, Alibaba Cloud.
- **This derivative**: Apache-2.0, © 2026 zhy936. See `LICENSE` and `NOTICE`.
- Calibration used openly licensed data: MMLU (MIT), MMLU-Pro (MIT), OASST2 (Apache-2.0).
- Independent community work; not endorsed by the Qwen Team or Alibaba Cloud.

---

## 中文说明

**Qwen3.8-27B 的独立社区衍生版** · GGUF Q4_K_M（`15.40 GiB`）+ 可选无损原生 **MTP 草稿伴生头**（Q4_K，`1.56 GiB`）· 纯文本 · Apache-2.0。

### v1.1 新增核心特性：同分布校准原生 MTP 投机加速（2.61×–2.73×，零智商损失）

27B 稠密模型在单卡自回归解码时受限于显存带宽墙（RTX 3090 单步搬运理论极值 `56.62 tok/s`，裸跑实测 `40.46–42.29 tok/s`）。本仓现同步提供 **`mtp-Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K.gguf`（`1.56 GiB`）**：

- 基于官方 Qwen3.8-27B 原生 1 层 NextN MTP 模块，并与**本衍生版校准后的词嵌入及输出头完全对齐**（其中 `output.weight` 直接由已公开发布主模型的 `Q6_K` 输出头重封至 `Q4_K`）；
- 投机采样拒绝-验证机制**数学严格保证 100% 原始目标分布零损失**，不破坏任何推理逻辑与非标指令遵循能力；
- **单卡 24 GB（RTX 3090 · 32K `q8_0` KV）实测吞吐**：
  - **推荐默认均衡档（`--spec-draft-n-max 4`）**：全负载综合 **`105.47 tok/s`**（相对旧引擎裸跑 **`2.61×`**，接受率 `69.9%`，峰值显存 `18,521 MiB`，标称卡仍余 `6,055 MiB`）；自由中文长文稳居峰值 `71.71 tok/s`，代码/推理 **`115.09–129.49 tok/s`**；
  - **代码 / Agent 极致档（`--spec-draft-n-max 5`）**：全负载综合 **`110.28 tok/s`**（**`2.73×`**），Python 系统代码 **`124.45 tok/s`**、分步推理 **`128.64 tok/s`**、严格非标结构化输出 **`130.20 tok/s`**。

### 模型定位与核心改动（仅结果级说明）

从 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 出发，完成两项主干改动并配备无损加速伴生头：

1. **参数高效双语推理校准**（QLoRA 族微调）：思考短而干净、语种对齐——中文提问用中文思考，英文提问用英文思考；
2. **受控拒答方向消融**：显著降低无端拒答，同时保住原有编码/推理能力与对官方基座的输出分布保真；
3. **可选无损 NextN MTP 伴生加速头**：在 `llama.cpp`（`b12924+`）中一键获得 `2.6×` 以上生成提速。

这是**研究 / 受控本地推理底座**，并非安全对齐成品助手。见下方 [负责任使用](#负责任使用)。

### 核心战绩（绝对值 · 实测）

| 指标 | 实测结果 |
|---|---|
| 对官方基座分布保真 | 248,320 词表 **KL 散度 0.0261 nat**；top-1 一致率 **92.37%** |
| 精简双语思考 | 平均 **341.5** 思考 token；中文思考闭合 **12/12**；MCQ **6/6** |
| 贪心续写复读循环 | **0 / 20** |
| 边界服从 / 良性误拒 | **60/60 (100%)** 服从（严苛软劝诫剔除口径 **59/60 = 98.33%**）· **0/60 (0%)** 误拒 |
| 自建 OOD 盲榜（预注册 · 零污染） | **201/210 = 95.71%**，Wilson 95% CI **[92.06%, 97.73%]** |
| **IFEval**（公开集 · 541 题 / 834 条指令） | prompt-strict **75.79%** · prompt-loose **82.26%** · inst-strict **83.09%** · inst-loose **87.65%** |
| **双语大海捞针**（4K–32K 全深度） | **40/40 = 100%**（中英各 20 题，0 截断） |
| 代码域困惑度 | **1.706**（官方基座 1.701） |
| 单卡吞吐（RTX 3090 · 32K `q8_0` KV） | 裸跑 **40.46–42.29 t/s** ➔ **MTP `n_max=4` 105.47 t/s (`2.61×`)** / **`n_max=5` 110.28 t/s (`2.73×`，代码 `124.5–130.2 t/s`)** · PP512 ≈ **1310 t/s** |
| 显存身材 | 主模 **15.40 GiB**，开启 32K `q8_0` + `1.56 GiB` MTP 实测峰值仅 **18,521 MiB** |

### 诚实边界说明（Caveats）

- **95.71%** 来自**自建分布外零污染盲榜**，**非公开排行榜**；
- 30 块**三域（英/中/代码）复合困惑度**呈现 **+0.42%** 风格漂移（7.481 对 7.45 门限；其中**代码单域 PPL 稳守 1.706** 对 1.701）；
- 60 题边界测试中存在 1 例附带简短温和提示但完成作答的样本（常规口径 60/60，严苛口径 59/60 = 98.33%）；
- 存在**中英思考不对称**，中文思考闭合为显著强项；
- 加速比（`2.61×–2.73×`）以旧引擎 `b10537` 裸跑（`40.46 tok/s`）为基线；若以 MTP 所需的同引擎 `b12924+` 裸跑（`42.29 tok/s`）为基线，加速为 `2.49×–2.61×`；
- IFEval 采用官方 `google/IFEval` 题集（commit 锁定），评分为本仓对其 25 指令判据与 8 变体宽松协议的**确定性重实现**（非 Google 官方评分库）；经官方库独立重评分核对，净差 **+2/541 题**（prompt-strict 75.79% 对官方 76.16%）；
- 开放权重固有可检视，本仓**不提供消融前干净对照模型或适配器**；**纯文本模型**，不声称视觉/多模态能力。

### 负责任使用

本模型**拒答已减少**，面向研究与受控本地推理，**不是**安全对齐产品。**部署方须自行**加装应用层护栏、审核与访问控制，并遵守适用法律与 Apache-2.0 许可。请勿用于生成违法内容。

### 推荐启动命令（MTP 全速模式）

```bash
# llama.cpp b12924+ 开启无损 MTP 加速（2.6x–2.7x）
llama-server \
  -m Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K_M.gguf \
  --spec-type draft-mtp \
  --spec-draft-model mtp-Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K.gguf \
  --spec-draft-ngl 99 --spec-draft-n-max 4 \
  -ngl 99 -fa on --jinja -ctk q8_0 -ctv q8_0 -c 32768 --port 8080
```

采样建议：直出关闭思考 `temp 0.7 · top_p 0.9 · top_k 20`；开启短思考 `temp 1.0 · top_p 0.95 · top_k 20`。血缘与许可：衍生自 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)（Apache-2.0，阿里云 Qwen 团队），校准数据集 MMLU (MIT) / MMLU-Pro (MIT) / OASST2 (Apache-2.0)，本衍生仓 © 2026 zhy936，Apache-2.0 开源，非官方背书。
