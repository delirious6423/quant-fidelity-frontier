---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
datasets:
  - HuggingFaceH4/ultrachat_200k
language:
  - en
tags:
  - qwen3_5
  - int4
  - w4a16
  - awq
  - gptq
  - llm-compressor
  - compressed-tensors
  - vllm
  - r
  - code
  - quantized
---

# Qwen3.8-27B-R-W4A16

**[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), quantized to INT4 (W4A16) with AWQ + GPTQ, calibrated on R package source code** (data.table, tidymodels, targets, shiny) plus general chat data from [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k). It is built to serve with vLLM.

| | |
|---|---|
| **Base model** | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), BF16, about 56 GB. Post-training quantization only; no fine-tuning or extra training. |
| **Quantization** | W4A16: INT4 weights (symmetric, group size 128), BF16 activations. AWQ followed by GPTQ with [llm-compressor](https://github.com/vllm-project/llm-compressor) 0.15.0. Stored as `pack-quantized` in the compressed-tensors format. |
| **Calibration data** | 512 samples, 541,448 tokens. 75 % (384 samples) R source code: 96 each from [data.table](https://github.com/Rdatatable/data.table), [tidymodels](https://github.com/tidymodels) (9 repositories), [targets](https://github.com/ropensci/targets) and [shiny](https://github.com/rstudio/shiny). 25 % (128 samples) general chat from [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k). Details in [Calibration data](#calibration-data). |
| **Not quantized** | `embed_tokens`, `lm_head`, MTP head, `linear_attn.in_proj_a/b`, vision tower (all BF16, as in the base model) |
| **Size** | 19.5 GB on disk; 17.5 GiB of GPU memory in vLLM with `--language-model-only` |
| **Tested with** | vLLM 0.33.0 on A100-SXM4-40GB (text only) |

**How it differs from [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4):** the quantization recipe is the same (AWQ + GPTQ, W4A16, group size 128). Only the calibration data differs: Red Hat calibrated on general data (open-perfectblend) with no R code. On held-out R code, this model's next-token predictions stay closer to the original BF16 model: 1.9× lower KL divergence over the whole text and 2.5× lower on the answer part. Whether that gives better R code in practice has not been tested yet (see [Evaluation](#evaluation)).

## What was quantized

- **INT4:** all 400 `Linear` layers of the language model's 64 decoder layers (16 full-attention layers and 48 Gated DeltaNet linear-attention layers).
- **Left out of quantization (unchanged BF16, as in the base model):** `embed_tokens`, `lm_head`, the multi-token-prediction (MTP) head, `linear_attn.in_proj_a` / `in_proj_b` in every linear-attention layer, and the vision tower.

The vision tower was not quantized and is not part of this work. Its original BF16 weights (about 0.9 GB) are still in the checkpoint, as in the base model, but they are skipped when serving with `--language-model-only`, and image input was never tested.

The MTP weights (`model_mtp.safetensors`) are byte-identical to the MTP weights in RedHatAI/Qwen3.8-27B-INT4, so speculative decoding behaves the same way.

## How it was made

Two passes with [llm-compressor](https://github.com/vllm-project/llm-compressor) 0.15.0, as recorded in `recipe.yaml`:

1. **AWQ:** finds per-channel scales that protect the weights that matter most for the calibration data, and folds them into the preceding layers. There are 3 mappings per decoder layer (192 in total): input norm → attention projections, post-attention norm → `gate_proj`/`up_proj`, and `up_proj` → `down_proj`. Settings: `duo_scaling: both`, `n_grid: 20`, offloaded to CPU.
2. **GPTQ:** rounds the scaled weights to 4 bits, correcting rounding error layer by layer. Settings: W4A16, group size 128, symmetric, `actorder: static`, `dampening_frac: 0.01`.

## Calibration data

512 chat-formatted samples, 541,448 tokens, at most 2,048 tokens each (none truncated), with seed 20260818:

| Source | Samples |
|---|---|
| data.table | 96 |
| tidymodels: tidymodels, parsnip, recipes, workflows, tune, rsample, yardstick, dials, workflowsets | 96 |
| targets | 96 |
| shiny | 96 |
| General chat: [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), split `train_sft`, first user/assistant turn | 128 |

R samples were cut from the packages' source code (`.R`, `.Rmd` and `.qmd` files) and run through the model's chat template.

## Serving with vLLM

Tested with vLLM 0.33.0 on an A100-SXM4-40GB:

```bash
vllm serve REPO_ID \
  --served-model-name qwen3.8-27b-r \
  --host 127.0.0.1 --port 8000 \
  --language-model-only \
  --kv-cache-dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

Notes on the flags:

- `--host 127.0.0.1`: vLLM has no authentication by default. If you bind to `0.0.0.0`, add `--api-key` and restrict the port with a firewall.
- `--language-model-only` skips the vision tower. The weights then take 17.5 GiB of GPU memory, and the rest of the card holds the KV cache.
- `--kv-cache-dtype bfloat16`: an FP8 KV cache was not usable on the A100 (SM80) with vLLM 0.33.0.
- `--max-model-len 131072`: the native 262,144 does not leave room for one full-length request in the KV pool on a 40 GB card.
- The first start compiles kernels and takes 3–6 minutes. Later starts take about a minute and get a larger KV pool.

Loading this checkpoint with transformers unpacks the weights to full size (about 56 GB). That works for evaluation with CPU offloading, but use vLLM for inference.


## Files

- `model_backbone.safetensors`: the INT4 language model, plus the unquantized BF16 embeddings, `lm_head` and original vision tower.
- `model_mtp.safetensors`: the BF16 MTP head.
- `recipe.yaml`: the llm-compressor recipe used.
- `quantization_run.json`: run settings, timing, memory and library versions.

## License

Apache 2.0, the same license as the base model [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). If you use this model, please also cite the base model as described on its model card.
