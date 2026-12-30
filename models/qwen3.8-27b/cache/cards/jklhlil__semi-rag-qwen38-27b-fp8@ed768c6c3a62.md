---
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: vllm
language:
  - zh
  - en
license: apache-2.0
datasets:
  - jklhlil/semi-rag-qwen38-27b-workspace
tags:
  - semiconductor
  - wafer-fab
  - rag
  - qwen
  - fp8
  - llm-compressor
  - compressed-tensors
  - vllm
  - dpo
  - sft
---

# semi-rag-qwen38-27b-fp8

**Calibration-Free `FP8_DYNAMIC` Quantized `Qwen/Qwen3.8-27B` (SFT + On-Policy DPO) for Semiconductor Fab RAG**

- **Full Code & Benchmark Repo**: [github.com/jklhlil01/qwen27b-semiconductor-finetune](https://github.com/jklhlil01/qwen27b-semiconductor-finetune)
- **Recommended 4-bit Production Model (Smaller & Higher Citation Precision)**: [`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16)
- **SFT + DPO LoRA Adapters**: [`jklhlil/semi-rag-qwen38-27b-adapters`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-adapters)

## Model Summary

`semi-rag-qwen38-27b-fp8` (`33.48 GiB`) is the calibration-free `FP8_DYNAMIC` quantization of our DPO-aligned semiconductor wafer fab `Qwen3.8-27B` model, quantized on a single A100-80GB using `llm-compressor` while preserving all 48 `linear_attn` layers, `lm_head`, `embed_tokens`, `visual`, and `mtp` layers in BF16.

| Metric (500-Q Isolated Eval) | `semi-rag-qwen38-27b-fp8` | `semi-rag-qwen38-27b-w4a16` (Recommended) |
| :--- | :---: | :---: |
| **Disk Footprint** | `33.48 GiB` | **`25.00 GiB`** |
| **FActScore Atomic Recall** | `95.31%` | **`95.83%`** |
| **RAGAS Faithfulness** | `98.68%` | `98.66%` |
| **ALCE Citation Prec / Rec** | `97.47% / 98.07%` | **`99.25% / 99.91%`** |
| **Cross-Tool Contamination / False Refusal** | **`0.00% / 0.00%`** | **`0.00% / 0.00%`** |

Best suited for Hopper/Ada/Blackwell GPUs with native FP8 Tensor Cores (`H100` / `H200` / `L40S` / `RTX PRO 6000`). On Ampere (`A100`), use [`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16) for both higher accuracy and `3.73×` Marlin speedup.
