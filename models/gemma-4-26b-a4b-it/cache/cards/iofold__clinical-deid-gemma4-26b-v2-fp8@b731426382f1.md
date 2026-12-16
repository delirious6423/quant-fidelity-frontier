---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
tags:
  - clinical-deid
  - de-identification
  - phi
  - hipaa
  - fp8
  - compressed-tensors
  - vllm
  - zero-phi
  - healthcare
library_name: transformers
---

# Clinical De-ID v2 — Gemma-4-26B-A4B-it Superset-23 Extractor (FP8-Dynamic)

Zero-PHI **23-label typed superset clinical de-identification LLM** (`google/gemma-4-26B-A4B-it` LoRA `r=32` merged in BF16 and deterministically pre-quantized to `compressed-tensors` **FP8-Dynamic**, `27.2 GB` disk / `26.5 GB` VRAM with `language_model_only=True`).

## Quantization & Parity Verification
- Quantized with `clinical_deid/quantize_gemma4.py --format fp8-dynamic`: `205` text linear projections + `11,520` MoE expert projections (`vision_tower` and `router` untouched).
- **BF16 ↔ FP8 Parity Gate (16 diverse validation notes):** `16/16` valid JSON, `16/16` `stop`, `char_mask_jaccard = 0.9776`, `exact_typed_span_f1 = 0.9665`, `0/0` clinical-collision FPs, `16×` faster under vLLM 0.30.

## Verified Benchmarks (v2 Pipeline on Untouched `eval_fresh_300` & `eval_934`)

| Configuration | Policy | Word P | Word R | **Word F1** | Full-Entity R | Unseen Surface R | CleanW FP ↓ | Collisions ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemma-4 v2 FP8 Solo** (`eval_fresh_300`) | `omics-v0008-22` | **`99.08%`** | `96.28%` | `97.66%` | `92.72%` | `88.89%` | **`0.000%`** | **`0/5,751`** |
| **DeBERTa-v2 + Gemma-4 v2 FP8** (`eval_fresh_300`) | `hipaa-safe-harbor` | `96.43%` | **`99.69%`** | `98.03%` | **`99.36%`** | **`99.34%`** | `0.398%` | **`0/5,751`** |
| **DeBERTa-v2 + Gemma-4 v2 FP8** (`eval_fresh_300`) | `omics-v0008-22` | `97.22%` | **`98.95%`** | `98.08%` | **`98.55%`** | **`98.74%`** | `0.414%` | **`0/5,751`** |
| **Full Wired v2 (+Pass-V2)** (`eval_fresh_300`) | `hipaa-safe-harbor` | **`98.07%`** | **`99.06%`** | **`98.57%`** | `98.75%` | `98.68%` | **`0.107%`** | **`0/5,751`** |
| **Full Wired v2 (+Pass-V2)** (`eval_fresh_300`) | `omics-v0008-22` | **`98.58%`** | `97.91%` | **`98.24%`** | `97.55%` | `97.63%` | **`0.175%`** | **`0/5,751`** |
| **DeBERTa-v2 + Gemma-4 v2 FP8** (`eval_934`) | `hipaa-preshifted-dates` | `94.48%` | **`99.54%`** | `96.95%` | **`99.32%`** | **`99.33%`** | `0.065%` | — |

## Serving (vLLM)

```python
from vllm import LLM
llm = LLM(
    model="iofold/clinical-deid-gemma4-26b-v2-fp8",
    dtype="bfloat16",
    language_model_only=True,
    max_model_len=8192,
    gpu_memory_utilization=0.88,
)
```
