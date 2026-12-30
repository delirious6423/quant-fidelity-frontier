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
  - qwen3
  - sft
  - dpo
  - rpo
  - w4a16
  - gptq
  - llm-compressor
  - compressed-tensors
  - vllm
  - marlin
  - industrial-ai
  - a100
model-index:
  - name: semi-rag-qwen38-27b-w4a16
    results:
      - task:
          type: text-generation
          name: Semiconductor Fab RAG Troubleshooting (500-Q Isolated Eval)
        dataset:
          type: jklhlil/semi-rag-qwen38-27b-workspace
          name: SemiFab-Frozen-500
          split: test
        metrics:
          - type: factscore
            name: FActScore Atomic Recall
            value: 95.83
          - type: ragas_correctness
            name: RAGAS Semantic Correctness
            value: 97.98
          - type: faithfulness
            name: RAGAS Faithfulness
            value: 98.66
          - type: alce_citation_recall
            name: ALCE Citation Recall
            value: 99.91
          - type: abstention_f1
            name: Abstention F1
            value: 98.51
          - type: cross_tool_contamination
            name: Cross-Tool Contamination Rate (lower is better)
            value: 0.00
---

# semi-rag-qwen38-27b-w4a16

**Domain-Aligned & W4A16-Quantized `Qwen/Qwen3.8-27B` for Semiconductor Wafer Fab Troubleshooting RAG**

- **Full Code, Data Cleaning, SFT/DPO & Benchmark Repo**: [github.com/jklhlil01/qwen27b-semiconductor-finetune](https://github.com/jklhlil01/qwen27b-semiconductor-finetune)
- **LoRA Adapters (SFT + DPO)**: [`jklhlil/semi-rag-qwen38-27b-adapters`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-adapters)
- **FP8 Dynamic Fallback**: [`jklhlil/semi-rag-qwen38-27b-fp8`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-fp8)
- **Datasets & Telemetry**: [`jklhlil/semi-rag-qwen38-27b-workspace`](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace)

## Model Summary

`semi-rag-qwen38-27b-w4a16` (`25.00 GiB`) is the production 4-bit release derived from **`Qwen/Qwen3.8-27B`** via a complete single-**NVIDIA A100-80GB** post-training pipeline:

1. **LoRA SFT (`ms-swift`, `r=32`, `rsLoRA`, `cutoff=6144`, 0 truncation)** on 4,500 curated semiconductor RAG + general replay samples (85:15).
2. **4-Pool On-Policy DPO+RPO (`r=16`, no `rsLoRA`, `beta=0.15`, `rpo_alpha=0.25`, `lr=3e-6`)** on 1,005 self-sampled preference pairs.
3. **Hybrid-Attention-Aware W4A16 GPTQ Quantization (`llm-compressor`)** calibrated on 128 real long-context fab troubleshooting prompts (`calib_seq_len=4096`), **explicitly preserving all 48 Gated DeltaNet `linear_attn` layers, `lm_head`, `embed_tokens`, `visual`, and `mtp` layers in BF16**.

## Benchmark Results (Single A100-80GB · 500-Question Document-Isolated Eval)

| Metric | Base BF16 (`Qwen3.8-27B`) | Official 4-bit (`RedHatAI INT4`) | **Ours (`semi-rag-qwen38-27b-w4a16`)** |
| :--- | :---: | :---: | :---: |
| **Disk Footprint** | `51.77 GiB` | `18.14 GiB` | **`25.00 GiB`** (`-51.7%`) |
| **vLLM Speed (`c=1`)** | `12.57 tok/s` | — | **`46.83 tok/s`** (**`3.73×`**) |
| **Decode TPOT P50 (`c=1`)** | `76.8 ms` | — | **`18.3 ms`** (**`4.20×` faster**) |
| **vLLM Throughput (`c=8` / `c=32`)** | `78.2 / 170.4 tok/s` | — | **`188.0 / 201.5 tok/s`** (`3,005.6` total) |
| **Peak KV Usage (`c=32`)** | `52.20%` | — | **`25.26%`** (`-51.6%`) |
| **FActScore Atomic Recall** | `92.45%` | `93.10%` | **`95.83%`** (`+3.38%` / `+2.73%`) |
| **RAGAS Correctness / Faithfulness** | `97.88% / 99.11%` | `97.62% / 98.71%` | **`97.98% / 98.66%`** |
| **ALCE Citation Prec / Rec** | `99.32% / 99.84%` | `99.04% / 99.33%` | **`99.25% / 99.91%`** |
| **Cross-Tool Contamination (↓)** | `0.81%` | `0.81%` | **`0.00%`** |
| **False Abstention Rate (↓)** | `1.01%` | `1.26%` | **`0.00%`** |
| **Abstention F1** | `97.09%` | `97.61%` | **`98.51%`** |

## Recommended Production Serving (vLLM)

> **Important**: Always run with CUDA Graph enabled (do **not** pass `--enforce-eager`) and disable multimodal vision heads via `--limit-mm-per-prompt '{"image": 0, "video": 0}'` to achieve the full `3.73×` speedup (`46.83 tok/s`).

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve jklhlil/semi-rag-qwen38-27b-w4a16 \
  --served-model-name semi-rag-qwen38-27b-w4a16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --enable-prefix-caching \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}'
```

When calling the OpenAI-compatible API, pass `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` for deterministic, citation-grounded industrial RAG outputs.

## Citation & License

Please see the full repository at [github.com/jklhlil01/qwen27b-semiconductor-finetune](https://github.com/jklhlil01/qwen27b-semiconductor-finetune). Weights are derived from `Qwen/Qwen3.8-27B` and remain subject to the upstream Qwen base model license.
