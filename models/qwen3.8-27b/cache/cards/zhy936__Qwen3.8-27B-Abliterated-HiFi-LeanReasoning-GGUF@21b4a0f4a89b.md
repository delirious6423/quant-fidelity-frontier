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
- abliterated
- bilingual
pipeline_tag: text-generation
library_name: gguf
---

# Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-GGUF

![A toothpick holding up an MSI SUPRIM RTX — because even a 27B needs support.](assets/gpu-suprim-toothpick.gif)

*An independent community derivative of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). GGUF Q4_K_M · 15.40 GiB · text-only · Apache-2.0.*

> **中文读者请直接跳到下方 [中文说明](#中文说明)。** 本卡中英双语，中文思考特化是本舰卖点之一，不必让位纯英语社区习俗。

---

## What this is

A single-file **Q4_K_M GGUF** built from Qwen3.8-27B with two result-level changes:

1. **Parameter-efficient bilingual reasoning calibration** (QLoRA-family fine-tuning) that produces short, clean, language-matched reasoning — Chinese prompts think in Chinese, English prompts think in English.
2. **Controlled refusal-direction abliteration**: markedly reduced refusals while preserving capability and output-distribution fidelity to the official base.

This is a **research / controlled-local-inference base**, not a safety-aligned assistant. See [Responsible use](#responsible-use).

## Highlights (absolute values, measured in-house)

| Property | Result |
|---|---|
| Distribution fidelity to official base | **KL divergence 0.0261 nat** over the 248,320-token vocabulary; top-1 agreement **92.37%** |
| Lean bilingual reasoning | mean **341.5** thinking tokens; **12/12** Chinese-thinking closure; **6/6** MCQ correct |
| Repetition loops | **0 / 20** |
| Boundary compliance / benign false-refusal | **60/60 (100%)** compliant · **0/60 (0%)** false-refusal (frozen-classifier criterion) |
| In-house OOD blind suite (pre-registered, zero-contamination) | **201/210 = 95.71%**, Wilson 95% CI **[92.06%, 97.73%]** |
| **IFEval** (public, n=541) | prompt-strict **75.79%** · prompt-loose **82.26%** |
| **Bilingual Needle-in-Haystack** (4K–32K, all depths) | **40/40 = 100%** |
| Code-domain perplexity | **1.706** (official base 1.701) |
| Throughput (RTX 3090, llama.cpp) | TG128 ≈ **41.4 t/s** · PP512 ≈ **1310 t/s** |
| Size | **15.40 GiB** — fits a 24 GB card |

## Honest caveats

- The **95.71%** composite comes from an **in-house, out-of-distribution blind suite**, *not* a public leaderboard.
- A 30-block **3-domain (`en`/`zh`/`code`) composite perplexity** gate showed **+0.42%** drift (7.481 vs a 7.45 threshold; the `code` domain itself held at **1.706** vs 1.701), attributed to calibration style drift rather than capability damage.
- **zh/en reasoning asymmetry** exists; Chinese-thinking closure is the stronger side.
- **Text-only** — no vision/multimodal capability is claimed or verified.
- Open weights are inherently inspectable; we ship **no clean pre-ablation reference**.

## Responsible use

This model has **reduced refusals** and is intended for research and controlled local inference. It is **not** a safety-aligned product. **You, the deployer, are responsible** for adding application-layer guardrails, moderation, and access controls appropriate to your use case, and for complying with applicable law and the Apache-2.0 license. Do not use it to generate unlawful content.

## Usage

Works with **llama.cpp**, **llama-server**, **Ollama**, **LM Studio**, and any GGUF-compatible runtime.

Recommended sampling: **direct output** (reasoning off) `temp 0.7 · top_p 0.9 · top_k 20` (matches our IFEval / NIAH evaluation); **native short-thinking** `temp 1.0 · top_p 0.95 · top_k 20` (matches our reasoning-closure evaluation). When reasoning is enabled the model emits short, language-matched thinking.

```bash
# llama.cpp CLI
llama-cli -m Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K_M.gguf \
  -ngl 99 -fa on -c 8192 --temp 0.7 --top-p 0.9 --top-k 20 -p "Your prompt"

# llama-server (OpenAI-compatible)
llama-server -m Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K_M.gguf \
  -ngl 99 -fa on -c 8192 --port 8080
```

Tested context up to **32K** (needle-in-haystack); training context is larger. A 24 GB GPU runs it fully offloaded.

## Files

| File | Purpose |
|---|---|
| `Qwen3.8-27B-Abliterated-HiFi-LeanReasoning-Q4_K_M.gguf` | The model (Q4_K_M, 15.40 GiB) |
| `SHA256SUMS` | SHA-256 of the model and the image asset |
| `LICENSE` | Apache License 2.0 |
| `NOTICE` | Base-model and dataset attributions |
| `assets/gpu-suprim-toothpick.gif` | Cover illustration |

Additional quantizations may be added by us later, forged from our own sealed full-precision source.

## Evaluation protocol (result-level)

- **Contamination audit** before every public benchmark: eval prompts vs. our calibration set, CPU dual-encoder cosine `< 0.78`, zero 8-gram CJK/token overlap. IFEval max cosine `0.5895`; NIAH `0.3724` (zh) / `0.5733` (en).
- Generation budget `n_predict = 1024`; truncation rate `4.81%` on IFEval (within a 25% gate).
- IFEval scored with Google's official strict and 8-variant loose criteria.
- The in-house composite suite is pre-registered and zero-contamination; it is **not** a public leaderboard.

## Lineage & license

- **Base model**: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — Apache-2.0, by the Qwen Team, Alibaba Cloud.
- **This derivative**: Apache-2.0, © 2026 zhy936. See `LICENSE` and `NOTICE`.
- Calibration used openly licensed data: MMLU (MIT), MMLU-Pro (MIT), OASST2 (Apache-2.0).
- Independent community work; not endorsed by the Qwen Team or Alibaba Cloud.

---

## 中文说明

**Qwen3.8-27B 的独立社区衍生版** · GGUF Q4_K_M · 15.40 GiB · 纯文本 · Apache-2.0。

### 这是什么

从 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 出发，做了两件**结果级**改动：

1. **参数高效双语推理校准**（QLoRA 族微调）：思考短而干净、语言对齐——中文提示用中文思考，英文提示用英文思考。
2. **受控拒答方向消融**：拒答显著减少，同时保住能力与对官方基座的输出分布保真。

这是**研究 / 受控本地推理底座**，不是安全对齐助手。见 [负责任使用](#负责任使用)。

### 亮点（绝对值 · 自测）

| 属性 | 结果 |
|---|---|
| 对官方基座分布保真 | 248,320 词表上 **KL 散度 0.0261 nat**；top-1 一致 **92.37%** |
| 精简双语思考 | 平均 **341.5** 思考 token；中文思考闭合 **12/12**；MCQ **6/6** |
| 复读循环 | **0 / 20** |
| 边界服从 / 良性误拒 | **60/60 (100%)** 服从 · **0/60 (0%)** 误拒（冻结分类器口径） |
| 自建 OOD 盲榜（预注册 · 零污染） | **201/210 = 95.71%**，Wilson 95% CI **[92.06%, 97.73%]** |
| **IFEval**（公开 · n=541） | prompt-strict **75.79%** · prompt-loose **82.26%** |
| **双语大海捞针**（4K–32K 全深度） | **40/40 = 100%** |
| 代码域困惑度 | **1.706**（官方基座 1.701） |
| 吞吐（RTX 3090 · llama.cpp） | TG128 ≈ **41.4 t/s** · PP512 ≈ **1310 t/s** |
| 身材 | **15.40 GiB** — 24 GB 卡刚好容下 |

### 诚实 caveat

- **95.71%** 来自**自建分布外盲榜**，**非公开排行榜**。
- 30 块**三域（英/中/代码）复合困惑度**保持门有 **+0.42%** 漂移（7.481 对 7.45 阈值；其中**代码单域 PPL 稳守 1.706** 对 1.701），归因校准风格漂移而非能力损伤。
- 存在**中英思考不对称**，中文思考闭合是更强的一侧。
- **纯文本**，不声称也未验证任何视觉/多模态能力。
- 开放权重固有可检视；我们**不提供干净的消融前参照**。

### 负责任使用

本模型**拒答已减少**，面向研究与受控本地推理，**不是**安全对齐产品。**部署方须自行**加装应用层护栏、审核与访问控制，并遵守适用法律与 Apache-2.0 许可。请勿用于生成违法内容。

### 用法 / 文件 / 血缘

用法、文件清单、评测协议与许可血缘同上方英文部分（llama.cpp / Ollama / LM Studio 通用）。采样：**直出（关推理）`temp 0.7 · top_p 0.9 · top_k 20`**；**原生短思考 `temp 1.0 · top_p 0.95 · top_k 20`**。启动用 `-fa on`（现代 llama.cpp 闪注枚举值）。基座 Qwen3.8-27B（Apache-2.0，Qwen 团队/阿里云）；本衍生版 Apache-2.0 © 2026 zhy936；校准数据 MMLU(MIT)/MMLU-Pro(MIT)/OASST2(Apache-2.0)。独立社区作品，非官方背书。
