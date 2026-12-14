---
license: apache-2.0
base_model:
- barozp/Qwen3.8-27B-Opus-Distill-v2
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
quantized_by: barozp
tags:
- fp8
- safetensors
- qwen3.8
- opus-distill
- reasoning
- vision
- mtp
---

# Qwen3.8-27B-Opus-Distill-v2-FP8

Block-wise FP8 (e4m3, 128×128 blocks, dynamic activation scaling) quantization of **[barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)** for CUDA serving stacks (sglang, transformers), made with the recipe of [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8). The repo is 31.26 GB against 55.58 GB for the BF16 source; on a paired `lm-evaluation-harness` run the FP8 build is 0.0012 to 0.0060 below BF16 on MMLU, HellaSwag and ARC-Challenge, inside one standard error.

Sibling formats:
- BF16 safetensors (transformers): [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)
- GGUF, BF16 to IQ1_M, with vision `mmproj` (llama.cpp): [barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF)
- MLX 4-bit, vision included (mlx-vlm): [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit)
- MLX 8-bit, vision included (mlx-vlm): [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit)
- MTPLX 3-bit with MTP head (speculative decoding on Apple Silicon): [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit)
- MTPLX 4-bit with MTP head (speculative decoding on Apple Silicon): [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit)

## Why this release exists

- An FP8 build of v2 for GPUs where the BF16 weights do not fit or FP8 matmul is wanted; the repo is 31.26 GB instead of 55.58 GB.
- Same exclusion list as Qwen's official FP8 release, read from that repo's `quantization_config` at build time.
- Measured against its own BF16 source under one protocol (below), and the FP8 numbers were reproduced by a user ([cmarsili](https://huggingface.co/cmarsili), [discussion #2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8/discussions/2)).

## Quality

Paired run: the BF16 source and this FP8 build through the same harness and settings. `lm-evaluation-harness` 0.4.12, HF backend (`--model hf`, no serving layer), transformers 5.15.0, torch 2.11.0+cu128, dtype `bfloat16`, chat template off, 0-shot, `--limit 500`, `--batch_size 16`, `--seed 1234`. NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 97 GB), August 2026. The FP8 checkpoint ran with native FP8 matmul (needs `pip install "kernels==0.16.0"`).

| Task | Metric | BF16 source | This repo (FP8) | Delta (FP8 − BF16) |
|---|---|---:|---:|---:|
| MMLU | acc | 0.8474 | 0.8462 | −0.0012 |
| HellaSwag | acc_norm | 0.7520 | 0.7480 | −0.0040 |
| ARC-Challenge | acc_norm | 0.6240 | 0.6180 | −0.0060 |

Every delta is inside one standard error (about ±0.02 at 500 samples). The BF16 rerun is within 0.002 of the source card's values (0.8476 / 0.7500 / 0.6220). Wikitext perplexity is not in the pairing: its rolling-loglikelihood evaluation runs out of memory on this architecture's pure-torch fallback even on 97 GB.

Reproduce (once per checkpoint):

```bash
python3 -m lm_eval \
    --model hf \
    --model_args pretrained=<CHECKPOINT>,dtype=bfloat16,trust_remote_code=True \
    --tasks mmlu,hellaswag,arc_challenge \
    --num_fewshot 0 --batch_size 16 --limit 500 --seed 1234 \
    --output_path <OUT_DIR>
```

Source model results (BF16, base vs fine-tune): see the [v2 card](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2).

## Against alternatives at the same size

No other FP8 build of `barozp/Qwen3.8-27B-Opus-Distill-v2` was found on the Hub on 14 December 2026. Qwen's [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) is the base model without the fine-tune; it was used only as the recipe and as a loading-parity check, not compared on quality.

## How it was made

| Part | Format |
|---|---|
| Attention q/k/v/o on full-attention layers, FFN, Gated DeltaNet `in_proj` / `out_proj` | FP8 e4m3, 128×128 weight blocks, dynamic activation scaling |
| Vision tower, MTP head, norms and gates, `embed_tokens`, `lm_head`, Gated DeltaNet `A_log`, `conv1d`, `dt_bias` and internal `norm` | source precision (BF16), as in Qwen's FP8 release |

- **Source:** [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) (revision not recorded)
- **Method:** weight-only block quantization from each block's own value range; no calibration data (dynamic activation scheme). Exclusion list read live from `Qwen/Qwen3.8-27B-FP8`'s `quantization_config`.
- **Checks at build time:** no NaN/Inf; vision and MTP tensors byte-identical to the BF16 source.
- **Tooling and environment:** own script (versions not recorded), August 2026.

## Quick start

sglang on Ada or Hopper GPUs (sm_89 / sm_90):

```bash
python3 -m sglang.launch_server \
    --model-path barozp/Qwen3.8-27B-Opus-Distill-v2-FP8 \
    --trust-remote-code
```

On Blackwell consumer-class GPUs (sm_120, for example RTX PRO 6000, RTX 5090) flashinfer's arch check currently fails; add three flags:

```bash
python3 -m sglang.launch_server \
    --model-path barozp/Qwen3.8-27B-Opus-Distill-v2-FP8 \
    --trust-remote-code \
    --attention-backend triton \
    --disable-cuda-graph \
    --sampling-backend pytorch
```

MTP speculative decoding (NEXTN), added to either command:

```bash
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4
```

transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained(
    "barozp/Qwen3.8-27B-Opus-Distill-v2-FP8", dtype=torch.bfloat16, device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("barozp/Qwen3.8-27B-Opus-Distill-v2-FP8")
```

Below compute capability 8.9, transformers dequantizes to BF16 at load time (with a warning): it works, without the FP8 memory or speed benefit.

## Where it runs

From our test records (tests run in August 2026; records reviewed on 14 December 2026).

| Runtime | Loads this repo | Notes |
|---|---|---|
| transformers 5.15.0 + `kernels` 0.16.0 | yes | native FP8 on RTX PRO 6000 Blackwell (sm_120); the quality numbers above |
| transformers on A100 | yes | dequantized to BF16 at load; output coherent, token counts matched BF16 on the reasoning-loop prompt |
| sglang nightly (cu129) | yes | RTX PRO 6000 Blackwell (sm_120) with the three flags above: all 1,599 tensors loaded, server healthy in five consecutive runs, a chat completion returned text; NEXTN draft head (`Qwen3_5ForCausalLMMTP`, FP8) loaded and the warmup request passed through draft/verify |
| sglang on Ada / Hopper | not tested | |
| vLLM 0.27.1 | not tested by us | a user reported it loading on RTX PRO 6000 Blackwell Max-Q (sm_120) with MTP speculative decoding and CUDA graphs, no extra flags ([discussion #2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8/discussions/2)); their multiple-choice scores through vLLM were 3 to 13 points below the BF16 values, while their HF-backend rerun matched the table above; the cause of the vLLM gap was not isolated |

## Changelog

- **2026-08-21, config fix ([revision 67ce584](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8/commit/67ce58490a5deaa13c91b10c95f993a0b9217d36)).** If sglang fails with `ValueError: Weight output_partition_size = 48 is not divisible by weight quantization block_n = 128`, download `config.json` again. `modules_to_not_convert` must use bare module paths (`...linear_attn.in_proj_ba`): sglang resolves fused Gated DeltaNet layers through shard names (`in_proj_b`, `in_proj_a`), so entries ending in `.weight` never matched and a BF16 projection was treated as FP8. The weights were correct and did not change.
- **2026-08-22:** card rewritten with sglang serving results and the paired benchmark.

## Limitations

- **Known issues:** on sm_120, sglang needs the three workaround flags, and a non-greedy request with MTP speculative decoding cannot run (the EAGLE verify sampler requires flashinfer); greedy requests pass. This is an environment limit, not specific to this checkpoint; Qwen's own FP8 release behaved the same in the same pipeline.
- **Not measured:** wikitext perplexity and GPQA-Diamond for the FP8 build; speed and memory use; MTP draft acceptance; image input; vLLM by us; quality with thinking on; languages other than English; long context; tool calling.

## About the source model

- **Base:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — dense 27B vision-language model, 64 layers (16 × (3 × Gated DeltaNet + FFN, then 1 × gated attention + FFN)), native multi-token-prediction (MTP) head, 262,144-token native context, Apache 2.0
- **Post-training:** LoRA fine-tune by barozp on 11,130 Claude Opus reasoning traces (95% of an 11,716-row dataset, 586 held out for validation) (r=64, 1 epoch, merged; validation loss 0.4334); vision tower and MTP head unchanged. Details on the [source card](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2).

## Source chain

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) → [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) (LoRA fine-tune, merged) → **this repo** (block-wise FP8)

Related repos:
- [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) — BF16 safetensors (transformers)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF) — GGUF, BF16 to IQ1_M, with vision `mmproj` (llama.cpp)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit) — MLX 4-bit, vision included (mlx-vlm)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit) — MLX 8-bit, vision included (mlx-vlm)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit) — MTPLX 3-bit with MTP head (speculative decoding on Apple Silicon)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit) — MTPLX 4-bit with MTP head (speculative decoding on Apple Silicon)
- [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) — Qwen's official FP8 of the base model; recipe source
- [Qwen3.8-27B-Opus-Distill collection](https://huggingface.co/collections/barozp/qwen38-27b-opus-distill-6a7c1c8f0579a3e565643d77)

## Credits and license

- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache 2.0
- FP8 recipe: [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), Apache 2.0
- Training data: [barozp/opus-reasoning-distill-v2](https://huggingface.co/datasets/barozp/opus-reasoning-distill-v2), built from [lordx64/reasoning-distill-claude-opus-4-7-max](https://huggingface.co/datasets/lordx64/reasoning-distill-claude-opus-4-7-max) (Apache 2.0 for the packaging; its card says the content is subject to Anthropic's usage policies) and [Roman1111111/claude-opus-4.6-10000x](https://huggingface.co/datasets/Roman1111111/claude-opus-4.6-10000x) (MIT). Both contain outputs of Anthropic's Claude Opus models.
- Independent reproduction of the FP8 numbers: [cmarsili](https://huggingface.co/cmarsili); sglang bug report: [huang127dd](https://huggingface.co/huang127dd)
- License: Apache 2.0, inherited from [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
