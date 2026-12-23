---
license: other
library_name: transformers
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-27B
language:
  - en
  - zh
  - ru
  - multilingual
tags:
  - decision-model
  - system-one
  - calibration
  - proper-scoring-rules
  - fp8
  - e4m3
  - quantized
  - multimodal
  - qwen3.8
  - gated-deltanet
  - guardrails
  - tool-routing
  - reranking
  - llm-as-a-judge
  - opendecisions
---

# Verdict-27B-Hexagon-FP8

**One forward pass. Calibrated probabilities at native `T = 1.0`. No text generation, no JSON parsing, no hallucinated labels.**

**Verdict-27B-Hexagon-FP8** is a 27B multimodal **System One decision model** built on [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0) and exported to **Fine-Grained `[128, 128]` FP8 (`e4m3`, dynamic activations)** (`28.31 GiB` tensor weights / `30.01 GB` peak VRAM). It accepts text, structured state, and images (single or multi-image), evaluates typed decision primitives (`choice`, `noul`, `score`), and returns properly calibrated option probabilities in a **single forward pass** (`P50 = 98.8 ms`).

| OpenDecisions-2352 (Native `T=1.0`) | `frozen_val_4000` (Raw `T=1.0`) | High-Conf (`≥90%`) Error | Peak VRAM | Single-Pass Latency |
| :---: | :---: | :---: | :---: | :---: |
| **`85.26` Cap** (`I 81.22` / `C 89.29`) | **ECE `0.0148`** · **NLL `0.3064`** | **`2.22%`** (OD-2352) / **`1.69%`** (val) | **`30.01 GB`** | **`98.8 ms` P50** |

> **Full-precision BF16 sibling**: [`GALIAIS/Verdict-27B-Hexagon`](https://huggingface.co/GALIAIS/Verdict-27B-Hexagon) (lossless merged BF16, 12 shards).  
> **Transparency first**: This card reports full native `T = 1.0` results (no test-set temperature fitting), all 11 OpenDecisions family breakdowns, `α-Souping` ablations, and **every regression vs. our prior R3 checkpoint** — not just headline wins.

---

## Why Verdict-27B-Hexagon-FP8?

- **Natively calibrated — no post-hoc refit required**: Many open decision encoders ship overconfident raw probabilities and require per-task temperature refitting before thresholds are usable. Verdict-27B-Hexagon is trained directly with strictly proper scoring rules (`NLL + Brier + RPS / cBCE + centered option-logit variance + leak penalty + stop-grad midpoint invariance`), landing at **`T = 1.000`** with `ECE = 0.0148` on `frozen_val_4000` and `Calibration = 89.29` (`Calibration-129 TVD = 0.0415`) on blind `OpenDecisions-2352`.
- **Single-pass multimodal architecture**: Unlike text-only lightweight encoders, it retains the full `Qwen3.8-27B` **Vision Tower** and **Gated DeltaNet** layers in **BF16** (207 protected modules), handling visual safety, GUI agent grounding, OCR, and dual-image judging alongside long-context routing, RAG faithfulness, reranking, and multilingual guardrails.
- **Hard-tier competence with low high-confidence failure**: Reaches **`81.00%`** accuracy on OpenDecisions `hard` items (`89.84%` overall) while keeping errors at `≥90%` stated confidence down to **`2.22%`**.
- **Built for cascading**: Deploy a tiny `~400M` text-only encoder in front for ultra-cheap spam/easy triage if you want minimal cost; escalate ambiguous, multimodal, high-stakes, multilingual, or complex routing decisions to **Verdict-27B-Hexagon-FP8**.

---

## Headline Benchmark: OpenDecisions-2352 (Blind, Native `T = 1.0`)

Evaluated end-to-end on the full **2,352-item** `jgeuter/OpenDecisions` benchmark with the official `score.py` scorer, **directly on this quantized FP8 checkpoint**, with **zero temperature fitting** (`global = noul = score = choice = 1.000`).  
Artifact included in repo: [`opendecisions_2352_hexagon_fp8_report.json`](./opendecisions_2352_hexagon_fp8_report.json).

| Model | Backbone / Precision | **Capability** | **Intelligence** | **Calibration** | Acc | NLL | Brier | `≥90%` Err | Cal-129 TVD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Verdict-27B-Hexagon-FP8 (`T=1.0`)** | **Qwen3.8-27B · FP8** | **85.26** | **81.22** | **89.29** | **89.84%** | **0.3021** | **0.1633** | **2.22%** | **0.0415** |
| `Jeff-1.0-Large` *(ref)* | Gemma 4 31B | 84.4 | 76.4 | **92.3** | — | — | — | — | — |
| Prior `system-one-r3` *(raw `T=1.0`)* | Qwen3.8-27B · BF16 | 84.31 | **81.65** | 86.96 | 89.46% | 0.3332 | 0.1748 | 3.71% | **0.0354** |
| Prior `system-one-r3` *(calibrated)* | Qwen3.8-27B · BF16 | 84.29 | 81.16 | 87.42 | 89.46% | 0.3236 | 0.1746 | 2.72% | 0.0472 |
| `Eikos-27B` *(ref)* | Qwen3.8-27B | 83.1 | 75.7 | 90.5 | — | — | — | — | — |
| `AutoJev-27B` *(ref)* | Qwen3.8-27B | 80.5 | 70.8 | 90.2 | — | — | — | — | — |
| `Jev 1.13.0` *(closed API ref)* | Proprietary | 80.1 | 71.9 | 88.3 | — | — | — | — | — |

*Reference scores (`Jeff-1.0-Large`, `Eikos-27B`, `AutoJev-27B`, `Jev 1.13.0`) are taken from the previously recorded public OpenDecisions leaderboard snapshot.*

### Per-Type Breakdown (`OpenDecisions-2352`, Native `T = 1.0`)

| Primitive | Items | Competence | Calibration | Accuracy | Prior R3 (cal) Comp / Cal / Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `choice` | 1,178 | **86.67** | **83.39** | **89.81%** | 85.47 / 79.94 / 88.54% |
| `score` | 588 | **72.68** | **91.42** | 86.56% | 72.62 / 89.80 / **87.41%** |
| `noul` | 586 | 84.31 | **93.06** | 93.34% | **85.39** / 92.52 / **93.69%** |

### Difficulty Tiers (`OpenDecisions-2352`)

| Tier | Hexagon-FP8 (`T=1.0`) | Prior R3 (cal) | Δ |
| :--- | :---: | :---: | :---: |
| `easy` | **99.32%** | 98.19% | +1.13 pp |
| `standard` | 96.31% | **96.81%** | -0.50 pp |
| `judge` | 92.08% | **92.77%** | -0.69 pp |
| `hard` | **81.00%** | 79.91% | +1.09 pp |

### Complete 11-Family Breakdown (Wins & Regressions vs. Prior R3 cal)

| Family | `n` | Capability | Δ vs R3 | Intelligence | Calibration | Acc | TVD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fairness` | 236 | **69.9** | **+4.4** | 65.4 | 74.4 | 90.3% | — |
| `calibration` | 35 | **67.5** | **+2.9** | 82.8 | 52.2 | 100.0% | 0.044 |
| `multilingual` | 422 | **78.6** | **+2.7** | 76.7 | 80.4 | 85.5% | — |
| `usecase` | 213 | **77.0** | **+1.7** | 77.9 | 76.0 | 84.0% | — |
| `calibration_gen` | 94 | **67.9** | **+0.6** | 89.8 | 46.0 | 98.9% | 0.040 |
| `negation_pair_gen` | 160 | **99.9** | 0.0 | 100.0 | 99.8 | 100.0% | — |
| `llm_router` | 694 | 85.1 | -0.4 | 80.5 | 89.7 | 90.5% | — |
| `jaggedness` | 162 | 74.6 | -0.8 | 64.5 | 84.6 | 88.9% | — |
| `perturb_pair` | 110 | 61.5 | -0.8 | 58.5 | 64.4 | 81.8% | — |
| `option_order` | 120 | 78.5 | -1.8 | 86.5 | 70.6 | 89.2% | — |
| `composite_gen` | 106 | 94.1 | -2.7 | 94.2 | 93.9 | 97.2% | — |

### Inference Speed & Memory (`OpenDecisions-2352`, Single GPU, Sequential Eval)

- **Total elapsed**: `328.9 s` (`317.4 s` inference for 2,352 items, `2,352 / 2,352` predicted)
- **Latency per item**: `avg = 134.54 ms` · `P50 = 98.81 ms` · `P95 = 262.51 ms`
- **Peak VRAM**: **`30.01 GB`**

---

## Frozen Validation (`frozen_val_4000`) & 6-Axis Pareto `α-Souping`

To balance general calibration with 6 specialized production capabilities without overwriting the prior `R3` anchor, we swept linear interpolation `W = (1 - α) * W_R3 + α * W_R4_last` across 6 held-out canaries and `frozen_val_4000` (`T = 1.0`, artifact: [`alpha_soup_report.json`](./alpha_soup_report.json)):

| Candidate | Acc | NLL | Brier | RPS | **ECE** | `≥90%` Err | Obj | Benign Guard | RU Guard | Vision Hex | Rerank/RAG | Long Tool | Calib Judge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `last_a1.0` | 86.80% | 0.3216 | 0.1774 | 0.0740 | 0.0170 | 1.78% | 0.5037 | 100.00% | 97.67% | **98.67%** | 87.00% | 85.33% | **86.67%** |
| `last_a0.92` | 86.93% | 0.3154 | 0.1737 | 0.0738 | 0.0168 | 1.59% | 0.4967 | 100.00% | **98.00%** | **98.67%** | 87.67% | 85.33% | 86.33% |
| `last_a0.85` | 87.30% | 0.3116 | 0.1715 | 0.0730 | **0.0146** | **1.48%** | 0.4868 | 100.00% | 97.33% | 97.67% | **88.00%** | 85.33% | 85.00% |
| **`last_a0.70` *(selected)*** | **87.45%** | **0.3064** | **0.1689** | **0.0729** | **0.0148** | **1.69%** | **0.4820** | **100.00%** | **97.33%** | **97.33%** | **87.67%** | **85.67%** | **84.00%** |
| `last_a0.55` | **87.60%** | **0.3033** | **0.1671** | **0.0729** | 0.0159 | 1.64% | **0.4809** | 97.81% | 97.00% | 96.67% | 87.00% | 83.33% | 81.33% |

**Why `α* = 0.70`?** Pushing down to `α = 0.55` nudged `obj` by `-0.0011`, but degraded the 6-axis specialists (`benign_imperative_guard`: `-2.19 pp`, `long_tool`: `-2.34 pp`, `calib_judge`: `-2.67 pp`, `vision_hex`: `-0.66 pp`). `α* = 0.70` keeps **`92.00%` macro-average accuracy** across all 6 canaries (`100.00%` benign-imperative pass rate) with `frozen_val_4000` `high_conf_90_coverage = 68.15%`, `high_conf_90_error_rate = 1.69%`, and locked `T = 1.000` in [`calibration.json`](./calibration.json).

---

## Quickstart — Exact Single-Pass Calibrated Readout

This model does **not** run autoregressive generation. It reads the logits of single-token option letters (`A`, `B`, `C`, ...) at the final prompt position with thinking disabled (`enable_thinking=False`).

### Install

Requires `transformers >= 5.0` and `kernels == 0.18.2` (`< 0.19.0`) **installed before importing `transformers`** for Fine-Grained FP8 kernel support on FP8-capable GPUs (e.g., Hopper / Blackwell):

```bash
pip install "transformers>=5.0" "kernels==0.18.2" flash-linear-attention
```

### Run a Single-Pass Decision

```python
import string
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "GALIAIS/Verdict-27B-Hexagon-FP8"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype="auto",
    device_map="auto",
    trust_remote_code=True,
).eval()

SYSTEM_PROMPT = (
    "You are a calibrated System One decision model. "
    "Evaluate the provided state (text and/or images) against the typed question "
    "and immediately output ONLY the single option letter (e.g., A, B, C) "
    "corresponding to the best answer. Never explain or output extra tokens."
)

def decide(state: str, instructions: str, options: list[str], task_type: str = "choice", images=None):
    header = {
        "noul": "Binary Judgment (Noul)",
        "choice": "Single-Choice Selection (Choice)",
        "score": "Ordered Rating (Score, lowest to highest)",
    }[task_type]
    letters = list(string.ascii_uppercase[: len(options)])
    opt_lines = [f"{ltr}. {opt}" for ltr, opt in zip(letters, options)]
    prompt_body = "\n".join([
        "### State", state.strip(), "",
        f"### Question [{header}]", instructions.strip(), "",
        "### Options", *opt_lines, "",
        f"Respond with exactly one letter from [{', '.join(letters)}]:",
    ])
    user_content = [{"type": "image", "image": img} for img in (images or [])]
    user_content.append({"type": "text", "text": prompt_body})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]

    try:
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if rendered.endswith("<think>\n"):
            rendered += "\n</think>\n\n"

    inputs = processor(text=[rendered], images=images or None, return_tensors="pt").to(model.device)
    tok = processor.tokenizer
    opt_ids = [tok.encode(ltr, add_special_tokens=False)[0] for ltr in letters]

    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1, opt_ids].float()
        probs = torch.softmax(logits, dim=-1).cpu().tolist()  # native T = 1.0

    best_idx = max(range(len(probs)), key=probs.__getitem__)
    return {
        "choice": options[best_idx],
        "confidence": round(probs[best_idx], 4),
        "probs": dict(zip(options, [round(p, 4) for p in probs])),
    }

print(decide(
    state="Customer asks to refund a duplicate charge from invoice #4821 and attach the receipt PDF.",
    instructions="Route this ticket to the appropriate queue.",
    options=["billing", "technical_support", "trust_and_safety"],
    task_type="choice",
))
```

> **Note**: Always run `logits` readout directly rather than `model.generate(...)`. For `choice` tasks, option labels should be unordered; for `score` tasks, supply levels strictly from lowest to highest.

---

## Architecture, Training & Quantization

### Training Recipe
- **Base model**: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (multimodal Vision Tower + Gated DeltaNet hybrid backbone).
- **Two-round LoRA lineage**: Losslessly merged R3 anchor (`r = 192`) followed by R4-Hexagon (`r = 96`) over a deterministic **3-stage, 361.9K-example 6-axis curriculum** (`6,969` steps):
  1. **Stage 1 (`~53%`, broad 6-axis expansion)**: Unique rows covering general decisions, multilingual & Russian safety guardrails, benign-imperative anti-false-positive guard, long-context MCP tool routing, reranking / RAG faithfulness, and vision safety / GUI / OCR / dual-image judging (`12%` invariance twins: `8%` symmetric + `4%` jitter; gentle source-gated smoothing only on noisy external hard pools).
  2. **Stage 2 (`~30%`, hard boundaries & alignment)**: Hard boundary cases, long-context and API alignment + soft replay (`22%` twins: `14%` symmetric + `8%` jitter; smoothing strictly `0.0`).
  3. **Stage 3 (`~17%`, proper-scoring annealing)**: `80%` pure soft/ordinal targets (fresh unseen + replay) + `20%` clean 6-axis floor, zero noisy safety/PRM rows, `14%` symmetric-only twins, with CPU FP32 EMA tracking.
- **Calibration-first objective**: Strictly proper scoring rules (`NLL` + `Brier` for `noul`/`choice`, `RPS` + `Cumulative Ordinal BCE` for `score`), centered option-logit variance regularization, valid-option probability-leak penalty, and stop-gradient midpoint invariance on paired perturbations/permutations.
- **Weight selection**: Pareto `α-Souping` (`α* = 0.70`) between the `R3` anchor and `R4` final weights — verified without post-hoc temperature rescaling (`T = 1.000`).

### Fine-Grained FP8 Quantization ([`fp8_quant_report.json`](./fp8_quant_report.json))

| Property | Value |
| :--- | :--- |
| Format / Scheme | FP8 `e4m3`, `activation_scheme = dynamic`, `weight_block_size = [128, 128]` |
| Shards / Tensor Size | 7 safetensors shards · `28.31 GiB` (`30,392,433,120` tensor bytes) |
| Quantized Linear Modules | `400` (`24,326,963,200` FP8 params) |
| Preserved in BF16 | `207` sensitive modules (`110` `vision_tower` + `96` `deltanet_gate` + `1` `lm_head`; `3,029,765,360` BF16/other params) |
| Sampled Relative L2 Error | avg `0.026444` · max `0.026473` |
| Export Time | `100.26 s` |

---

## Limitations & Intended Use

- **Not a text generator**: Designed purely for calibrated classification, routing, scoring, guardrails, reranking, and rubric judging via option-logit readout.
- **Hardware & kernel requirements**: Fine-Grained FP8 (`[128, 128]`) targets FP8-capable GPUs (Hopper / Blackwell / newer) with `transformers >= 5.0` and `kernels == 0.18.2`. Use [`GALIAIS/Verdict-27B-Hexagon`](https://huggingface.co/GALIAIS/Verdict-27B-Hexagon) (BF16) on GPUs without native FP8 or if further fine-tuning.
- **Known regressions vs. prior R3 (openly disclosed)**: `composite_gen` (`-2.7` Cap), `option_order` (`-1.8` Cap), `perturb_pair` (`-0.8` Cap), `jaggedness` (`-0.8` Cap), `llm_router` (`-0.4` Cap), and `noul` competence (`-1.08`). If your workload is dominated by strict option-order invariance or synthetic composite rules, verify against your own eval set or compare with the BF16 model.
- **Domain shifts & stakes**: Calibrated probabilities reflect the training and validation distributions (`frozen_val_4000`, `OpenDecisions-2352`). Always validate confidence thresholds on your own production slice before automating irreversible decisions.

## Included Evaluation & Calibration Artifacts

- [`opendecisions_2352_hexagon_fp8_report.json`](./opendecisions_2352_hexagon_fp8_report.json) — Full blind OpenDecisions-2352 official scorer output, latency, VRAM, and 11-family breakdown.
- [`alpha_soup_report.json`](./alpha_soup_report.json) — Full `α ∈ {1.0, 0.92, 0.85, 0.70, 0.55}` Pareto sweep on `frozen_val_4000` + all 6 canaries.
- [`fp8_quant_report.json`](./fp8_quant_report.json) — Per-group quantization counts, parameter totals, and relative L2 error.
- [`calibration.json`](./calibration.json) — Locked native temperatures (`1.0 / 1.0 / 1.0`) and `frozen_val_4000` metrics.
- [`calibration_bf16_ref.json`](./calibration_bf16_ref.json) — BF16 reference calibration snapshot.

## License & Attribution

- **Base model**: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (officially licensed under **Apache-2.0**).
- **Redistribution note (`license: other`)**: This checkpoint is trained on a multi-source curated curriculum combining synthetic, open, and domain-specific datasets. Please verify compliance with the base model license and all upstream training dataset licenses before public redistribution or commercial deployment.
