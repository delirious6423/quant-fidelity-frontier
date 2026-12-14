---
license: apache-2.0
base_model:
- logic65/Qwen3.8-Whittle-MoE-27B-A17.8B
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-generation
quantized_by: barozp
tags:
- mlx
- mlx-lm
- 4-bit
- qwen3.8
- whittle
- moe
---

# Qwen3.8-Whittle-MoE-27B-MLX-4bit

MLX 4-bit conversion (affine, group 64; 4.504 bits per weight) of **[logic65/Qwen3.8-Whittle-MoE-27B-A17.8B](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B)** v2.1 — a mixture-of-experts model carved from Qwen3.8-27B by logic65 (27B total, 17.8B active; this checkpoint is text only) — for Apple Silicon with mlx-lm. The weights are 15.16 GB; quality against the BF16 source was not measured.

> **Source repository no longer available (HTTP 401 as of 14 Dec 2026).** This repo was converted from its v2.1 on 24 August 2026; the authors' [GGUF repo](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF) now carries v2.2.1. See "Limitations".

## Why this release exists

- An MLX build of Whittle MoE v2.1, converted from its BF16 safetensors (not from a GGUF quant).
- No MTP head: the source ships without one (`mtp_layers: 0`), so this build decodes without speculative decoding and MTPLX does not apply.
- No other MLX build of this model was found (see below).

## Quality

This conversion was not compared with the BF16 source (no KL divergence or perplexity) and has no benchmark of its own. Conversion-time smoke test on Colab (MLX CUDA backend): "What is 17 * 23? Answer with only the number." returned 391 (pass); "List the first five prime numbers." returned 2, 3, 5, 7, 11. The source authors' own measurements are under "About the source model".

## Against alternatives at the same size

No other MLX build of `logic65/Qwen3.8-Whittle-MoE-27B-A17.8B` was found on the Hub on 14 December 2026. GGUF builds exist, for example ([logic65/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF), [mradermacher/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF](https://huggingface.co/mradermacher/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF), [scima/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF-all-quants](https://huggingface.co/scima/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF-all-quants)); they were not compared with this repo.

## How it was made

| Part | Format |
|---|---|
| Linear layers (routed experts, shared expert, attention and Gated DeltaNet projections) | 4-bit affine, group 64 |
| Router `mlp.gate` and `mlp.shared_expert_gate` (all 64 layers) | 8-bit, group 64 (mlx-lm default for MoE routers) |

- **Source:** [logic65/Qwen3.8-Whittle-MoE-27B-A17.8B](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B) v2.1 @ `08741134dbc3` (root folder only; the repo's v1, v2 and adapter folders were not used)
- **Command:** `python -m mlx_lm.convert --hf-path <source> --mlx-path <out> --quantize --q-bits 4 --q-group-size 64`
- **Tooling:** `mlx` 0.32.1 (cuda12), `mlx-lm` 0.31.3, `huggingface_hub` 1.27.0; the output config uses `model_type: qwen3_5_moe`
- **Environment:** Google Colab G4 (RTX PRO 6000 Blackwell, 96 GB), MLX CUDA backend, 24 August 2026
- **Output:** 2,807 tensors in 3 safetensors shards; the full log is in this repo as `conversion_log.txt`

## Quick start

```bash
pip install -U mlx-lm

# text
python -m mlx_lm.generate \
  --model barozp/Qwen3.8-Whittle-MoE-27B-MLX-4bit \
  --prompt "Explain the Monty Hall problem briefly." \
  --max-tokens 512

# OpenAI-compatible local server
python -m mlx_lm.server --model barozp/Qwen3.8-Whittle-MoE-27B-MLX-4bit
```

## Where it runs

From our test records (tests run in August 2026; records reviewed on 14 December 2026).

| Runtime | Loads this repo | Notes |
|---|---|---|
| mlx-lm 0.31.3, MLX CUDA backend (Colab RTX PRO 6000) | yes | smoke test above; peak memory 16.77 GB, generation about 43 tok/s on CUDA |
| mlx-lm on Apple Silicon | not tested | |
| LM Studio, oMLX | not tested | |
| MTPLX | no | no MTP head in the source |

## Limitations

- **Known issues:** source repository no longer available (HTTP 401 as of 14 Dec 2026): [logic65/Qwen3.8-Whittle-MoE-27B-A17.8B](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B); its GGUF sibling still links to it. Upstream has since moved to v2.2.1 (a retrained `shared_expert_gate`); this repo is v2.1 and was not updated. The source revision used here (`08741134dbc3`) differs from the revision the authors' GGUF card names for v2.1 (`3ae1efa7`); which weights `08741134dbc3` holds could not be checked because the source repo is not reachable.
- **Not measured:** quality against the BF16 source; any benchmark of this file; speed and memory on a Mac; loop rate and structured-output behavior after quantization; languages other than English; long context; tool calling.

## About the source model

- **Base:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — dense 27B, 64 layers, 262,144-token native context, Apache 2.0
- **Post-training (by logic65):** each layer's dense FFN (width 17,408) was split into 64 routed expert slivers of width 192 plus one shared expert of width 5,120; a small router picks 16 of 64 slivers per token (17.8B active of 27B). As reported by the authors: freshly carved it scored 4/39 on their knowledge battery and 27/39 after training only the 64 routers; v2.1 added anti-loop training (245 complete teacher answers with top-32 logprobs) and a balancing epoch, with single-turn loop rate 8% (from 69%), structured-output failures 22% (from about 75%) and knowledge battery 28/39. Method and failure log: `WHITTLE_FINDINGS.md` in the source repo.
- **Architecture:** `qwen3_5_moe`, text-only checkpoint (no vision tower, no MTP head). The authors' GGUF repo offers the parent model's vision tower as an experimental `mmproj`, not measured by them; it is not part of this repo.

## Source chain

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (dense) → [logic65/Qwen3.8-Whittle-MoE-27B-A17.8B](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B) v2.1 (post-hoc MoE carve, router training, anti-loop training) → **this repo** (MLX 4-bit)

Related repos:
- [logic65/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF) — the authors' GGUF builds (now v2.2.1)

## Credits and license

- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache 2.0
- Whittle MoE: [logic65/Qwen3.8-Whittle-MoE-27B-A17.8B](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B) by logic65, Apache 2.0 (from the license on this repo's original card and on the authors' GGUF repo; the source repo itself could not be read on 14 December 2026)
- Conversion: [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT), [MLX](https://github.com/ml-explore/mlx) (MIT)
- License: Apache 2.0, inherited from [logic65/Qwen3.8-Whittle-MoE-27B-A17.8B](https://huggingface.co/logic65/Qwen3.8-Whittle-MoE-27B-A17.8B) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
