---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - quantization
  - int8
  - w8a8
  - compressed-tensors
  - qwen3_5
---

# Qwen3.8-27B-W8A8

INT8 W8A8 per-channel quantization of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) saved in standard `compressed-tensors` (`int-quantized`) format with no group-wise scales and no online rotation required at inference time.

## Quantization Summary

| Component | Format | Granularity |
|---|---|---|
| Bulk decoder linear weights (400 projections) | Signed `INT8`, symmetric | Static per-output-channel (`BF16` scale, no group scales) |
| Bulk decoder linear activations | Signed `INT8`, symmetric | Dynamic per-token |
| `lm_head`, `embed_tokens`, `linear_attn.in_proj_{a,b}`, `conv1d`, norms, `visual.*`, `mtp.*` | `BF16` | Unquantized |

### Method
- Offline block-512 Walsh-Hadamard rotations folded into `embed_tokens`, decoder residual paths, and `lm_head` (folding the final RMSNorm gain so no online Hadamard transform is needed at inference).
- Sequential layer-by-layer calibration combining FP64 column-ordered GPTQ, coordinate descent with closed-form per-channel scale refitting, and block-level Gumbel-Softmax quantization (GSQ) with dynamic per-token INT8 activations in the forward pass.

## Quality Recovery (vs. `Qwen/Qwen3.8-27B` BF16)

Evaluated teacher-forced against the BF16 reference on 448 multi-domain prompts (566,669 generated response tokens):

| Model | EAR [95% CI] | Likelihood Kept (`PPL_ref / PPL_quant`) [95% CI] |
|---|---|---|
| **Qwen3.8-27B-W8A8 (this checkpoint)** | **97.85%** [97.67%, 98.03%] | **99.54%** [99.49%, 99.59%] |
| `Qwen/Qwen3.8-27B-FP8` (official FP8 block-128) | 97.53% [97.36%, 97.71%] | 99.43% [99.38%, 99.48%] |
| Naive RTN W8A8 (per-channel minmax, no rotation) | 95.55% [95.27%, 95.82%] | 97.95% [97.82%, 98.08%] |

- **Expected Acceptance Rate (EAR)** ([arXiv:2605.02404](https://arxiv.org/abs/2605.02404)): mean per-token distribution overlap $\sum_k \min(P(k), Q(k))$ over the top-64 next-token distribution (100% = identical distributions).
- **Likelihood kept**: $\text{PPL}(P) / \text{PPL}(Q) = \exp(-\text{mean}(\log P(x) - \log Q(x)))$ on the BF16 reference's generated tokens (100% = identical perplexity).

## Usage

```python
from vllm import LLM

llm = LLM("casperhansen/Qwen3.8-27B-W8A8")
```
