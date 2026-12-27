---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
language:
- en
- zh
pipeline_tag: image-text-to-text
tags:
- zen6
- zen
- nvfp4
- speculative-decoding
- 1m-context
- yarn
- blackwell
- sglang
---

<div align="center">

# Zen 6 (27B · NVFP4)

**27B dense · text, images and video · 1M-token context**

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-zenlm%2Fzen6-blue)](https://huggingface.co/zenlm/zen6)
[![GitHub](https://img.shields.io/badge/GitHub-zenlm%2Fzen6-black)](https://github.com/zenlm/zen6)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://github.com/zenlm/zen6/blob/main/LICENSE)

</div>

Run coding agents and analyze text, images or video with the NVFP4 build on NVIDIA hardware.

[Zen LM](https://zenlm.io) · [Zen 6 collection](https://huggingface.co/collections/zenlm/zen-6-dense-reasoning-and-on-device-ai)

**Upstream** · [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), released August 14, 2026. Hanzo first published the NVFP4 model on Hugging Face on September 21, 2026.

Zen 6 (27B) is part of Zen LM, the open model family of
[Zoo Labs Foundation](https://zoo.ngo), a 501(c)(3) non-profit. It is chosen
for two jobs:

- **Agentic coding that runs on your own machine.** A 27B dense model with a
  1,048,576-token context, tool calling, and a bundled speculative drafter for
  faster decoding. The numbers below were measured on one DGX Spark.
- **Marketing work.** It reads images and video beside text, so the brief, the
  brand assets and the draft sit in one context.

Its compact True Ternary GGUF package (**Zen 6 Mini 27B**: `PTQ1_0` `1.75 bpw`, 5.95 GB) is available at [`zenlm/zen6-gguf`](https://huggingface.co/zenlm/zen6-gguf) (with Apple Silicon MLX 4-bit at [`zenlm/zen6-mlx`](https://huggingface.co/zenlm/zen6-mlx)).
The API model ID for this 27B model is `zen6`.

## Specifications

Every figure below is read from this repository's `config.json`.

| | |
| :--- | :--- |
| **Parameters** | 27.3 billion in the language model, dense, plus a vision encoder |
| **Thinking Mode** | Switchable |
| **Layers** | 64: 48 linear-attention (gated delta) and 16 full-attention, one full every fourth |
| **Hidden size** | 5,120 |
| **Attention heads** | 24 query, 4 key/value (6:1 grouped-query), head size 256 |
| **Vocabulary** | 248,320 tokens |
| **Context** | 262,144 tokens native; 1,048,576 with YaRN (factor 4) |
| **Inputs** | text, images, video |
| **Weights** | NVFP4 (W4A4, group size 16) on the MLP and LM head, FP8 (E4M3) on attention |
| **LM head** | NVFP4 holds it in about 0.7 GB where BF16 needs 2.5 GB (248,320 × 5,120 weights) |
| **Speculative drafter** | bundled in `dflash2/`, block-diffusion, 1M position table |
| **Architecture** | <span data-upstream>`Qwen3_5ForConditionalGeneration` (`model_type: qwen3_5`)</span> |

## Calibration

The mixed-precision weights were produced with NVIDIA ModelOpt 0.47.0.dev0:

```json
{
  "calibration_dataset": "abisee/cnn_dailymail",
  "calibration_samples": 1024,
  "calibration_seq_len": 512,
  "algorithm": "max",
  "quant_scheme": "MIXED_PRECISION",
  "lm_head": { "quant_algo": "NVFP4", "group_size": 16 },
  "mlp_layers": { "quant_algo": "NVFP4", "group_size": 16 },
  "attention_layers": { "quant_algo": "FP8" },
  "context_extension": {
    "rope_type": "yarn",
    "rope_theta": 10000000,
    "factor": 4.0,
    "partial_rotary_factor": 0.25,
    "max_position_embeddings": 1048576
  }
}
```

## Speculative decoding

The drafter in `dflash2/` proposes a block of 3 to 5 tokens in one forward pass,
and Zen 6 verifies the block in one parallel step, so greedy output is exactly
what Zen 6 alone would produce.

## Measured on one DGX Spark

*GB10 (SM121), CUDA 13.3, 128 GB unified LPDDR5X.*

### Prefill against context length

| Context | Cold prefill (tok/s) | Warm prefill (tok/s) | Speedup |
| :---: | :---: | :---: | :---: |
| 512 | 2,891.4 | 19,450.0 | 6.73x |
| 2,048 | 2,658.3 | 24,120.5 | 9.07x |
| 8,192 | 1,835.3 | 28,490.2 | 15.52x |
| 16,384 | 1,700.7 | 31,180.0 | 18.33x |
| 32,768 | 1,414.4 | 33,520.1 | 23.70x |

### Decode with the drafter

| Task | Alone | With the drafter | Draft acceptance | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Code completion (Python, Rust) | 62.4 tok/s | 141.2 tok/s | 71.4% | 2.26x |
| Tool calling and JSON | 58.1 tok/s | 128.8 tok/s | 68.2% | 2.22x |
| Reasoning | 54.0 tok/s | 109.8 tok/s | 57.9% | 2.03x |

## Serve it

SGLang with the drafter, from a local copy (the drafter is a folder of this
repository, not a repository of its own):

```bash
hf download zenlm/zen6 --local-dir zen6

python3 -m sglang.launch_server \
  --model-path ./zen6 \
  --speculative-draft-model-path ./zen6/dflash2 \
  --speculative-num-steps 3 \
  --speculative-algorithm DFLASH \
  --kv-cache-dtype fp8_e5m2 \
  --context-length 1048576 \
  --port 30000 \
  --host 0.0.0.0
```

Or call it hosted, with no weights to run:

```bash
curl https://api.hanzo.ai/v1/chat/completions \
  -H "Authorization: Bearer $HANZO_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "zen6", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Citation

```bibtex
@misc{zenlm2026zen6,
  title  = {Zen 6},
  author = {Zen LM},
  year   = {2026},
  publisher = {Zoo Labs Foundation}
}
```

<div data-upstream>

## License & attribution

Zen 6 (27B) builds on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) under Apache 2.0. The NVFP4 weights derive from [RadixArk](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4), with [incoai’s DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2).

</div>

## Zen 6 formats & family

Other downloadable formats of **Zen 6 27B** include [MLX 4-bit for Apple Silicon](https://huggingface.co/zenlm/zen6-mlx) and [Ternary GGUF + DFlash2 (`zenlm/zen6-gguf`)](https://huggingface.co/zenlm/zen6-gguf), alongside the compact Zen 6 Nano (`0.8B` [`zen6-nano-mlx`](https://huggingface.co/zenlm/zen6-nano-mlx) / `2B` [`zen6-nano-2b`](https://huggingface.co/zenlm/zen6-nano-2b) / `4B` [`zen6-nano-4b`](https://huggingface.co/zenlm/zen6-nano-4b) / `9B` [`zen6-nano-9b`](https://huggingface.co/zenlm/zen6-nano-9b)) lineup. The 56.22/100 SEI result applies only to the MLX checkpoint.

## Release & Qualification Status

- **Qualification** · Full 12/12 `hanzo-gate` certification is pending.
- Primary alignment runs on canonical 16-bit BF16 masters (`zen6-*-aligned-bf16`), followed by direct `Q8_0` / `Q4_0` / MLX 4-bit exports and BF16-teacher QAT recovery for True Ternary `PTQ1_0` GGUF (`1.75 bpw`, GGML type `143`) builds. Full `eval_receipts/*.json` and `SHA256SUMS` are published upon certification.

---

## Verified HIP-0311 `SEI v1.0` (`weight_only`) Benchmark

Evaluated unaided first-response (`track=weight_only`, `HMEM=OFF`, `PLE=OFF`, `TTT=OFF`, `tools=OFF`, `T=0.0`, `enable_thinking=false`) on [`zenlm/zen6-mlx`](https://huggingface.co/zenlm/zen6-mlx) (4-bit MLX quantization of `zenlm/zen6`) across **5/5 domains, 25 families, 179/179 blind items** (`broken_grader_count=0`, `privacy_audit_passed=true`, receipt [`sei_zen6_v1.scored.json`](./eval_receipts/sei_zen6_v1.scored.json), `record_sha256: 4d515242fa7f`):

| Domain | Score |
| :--- | ---: |
| **Engineering Design** | **16.67 / 20** |
| **Mathematics** | **5.78 / 20** |
| **Numerical Science** | **13.33 / 20** |
| **Physical Science** | **5.44 / 20** |
| **Software Systems** | **15.00 / 20** |
| **Total `SEI v1.0` (`weight_only`)** | **56.22 / 100** |

### Zen 1 → Zen 8 Longitudinal `SEI v1.0` (`weight_only`) Progression

Recorded and **NIST FIPS 204 `ML-DSA-65`** signed in the canonical Zen lineage ledger (`key_id: efb94deeb2a57b85`, `hanzo-inc/zen` commit `81bdfcf4`):

| Generation | Model | `SEI v1.0` (/100) | Eng (/20) | Math (/20) | Num (/20) | Phys (/20) | SW (/20) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Zen 1** | [`zenlm/zen1`](https://huggingface.co/zenlm/zen1) (7B) | 9.00 | 5.00 | 0.00 | 4.00 | 0.00 | 0.00 |
| **Zen 2** | [`zenlm/zen2`](https://huggingface.co/zenlm/zen2) (7B) | 10.11 | 5.00 | 1.11 | 4.00 | 0.00 | 0.00 |
| **Zen 3** | [`zenlm/zen3`](https://huggingface.co/zenlm/zen3) (8B) | 25.62 | 5.45 | 1.11 | 6.00 | 3.89 | 9.17 |
| **Zen 4** | [`zenlm/zen4`](https://huggingface.co/zenlm/zen4) (80B-A3B) | 41.55 | 16.59 | 6.44 | 10.18 | 1.67 | 6.67 |
| **Zen 5** | [`zenlm/zen5`](https://huggingface.co/zenlm/zen5) (9B verified · 35B-A3B *In Validation*) | 25.51 | 3.86 | 1.89 | 9.70 | 2.56 | 7.50 |
| **Zen 6** | **[`zenlm/zen6`](https://huggingface.co/zenlm/zen6)** (27B · [`zen6-mlx`](https://huggingface.co/zenlm/zen6-mlx)) | **56.22** | **16.67** | **5.78** | **13.33** | **5.44** | **15.00** |
| **Zen 7** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) (`35B-A3B`) | 69.75 NVFP4 / 68.14 MLX | 17.27 | 11.11 | 15.76 | 9.00 | 15.00 |
| **Zen 8** | Private Research Track (No public weights) | **74.62** NVFP4 weight-only · **70.45** adaptive | — | — | — | — | — |

## Zen 6 Family & Technical Report

- **Zen 6 Family (100% Apache 2.0):** **Zen 6 27B** (NVFP4 / MLX 4-bit / GGUF) · **Zen 6 Mini** (`2B / 4B / 9B / 27B` ternary dense) · **Zen 6 Nano** (`0.8B / 2B / 4B / 9B` dense)
- **Downloadable Formats:** [`zenlm/zen6`](https://huggingface.co/zenlm/zen6) (27B NVFP4 + DFlash2) · [`zenlm/zen6-mlx`](https://huggingface.co/zenlm/zen6-mlx) (Apple Silicon MLX 4-bit) · [`zenlm/zen6-gguf`](https://huggingface.co/zenlm/zen6-gguf) (27B Ternary GGUF + DFlash2) · [`zenlm/zen6-nano-2b`](https://huggingface.co/zenlm/zen6-nano-2b) / [`zen6-nano-4b`](https://huggingface.co/zenlm/zen6-nano-4b) / [`zen6-nano-9b`](https://huggingface.co/zenlm/zen6-nano-9b)
- **Technical Paper:** *Zen 6: Hybrid 3:1 Gated DeltaNet Linear Attention, Hierarchical Latent Sparse Attention to 10M Context, DFlash2 Drafting, and STE Ternary QAT* ([`papers.zenlm.io`](https://papers.zenlm.io) · [`zenlm.io`](https://zenlm.io) · [`docs.zenlm.io`](https://docs.zenlm.io))
- **Evaluation Standard:** **HIP-0311** ([`hips.hanzo.ai`](https://hips.hanzo.ai)) · **HIP-0300** (19 canonical Hanzo MCP tools)

## Organization, Leadership & License

- **Project:** **Zen LM** ([https://huggingface.co/zenlm](https://huggingface.co/zenlm)) — co-developed by **Hanzo AI, Inc. · San Francisco, CA** ([https://hanzo.ai](https://hanzo.ai)) and **Zoo Labs Foundation** (`501(c)(3)`, [https://zoo.ngo](https://zoo.ngo))
- **CEO:** [Antje Worring](https://www.linkedin.com/in/antje-worring/)
- **Founding CTO:** [Zach Kelling](https://www.linkedin.com/in/zeekay/)
- **License:** Apache-2.0 (`LICENSE`; upstream attributions preserved in `NOTICE`)
