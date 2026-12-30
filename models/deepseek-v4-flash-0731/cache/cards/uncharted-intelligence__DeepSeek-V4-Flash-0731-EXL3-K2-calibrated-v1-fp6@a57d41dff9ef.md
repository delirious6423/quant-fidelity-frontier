---
license: mit
library_name: transformers
base_model: deepseek-ai/DeepSeek-V4-Flash-0731
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - deepseek-v4
  - exl3
  - fp6
  - quantized
  - dgx-spark
---

# DeepSeek V4 Flash 0731 EXL3 K2 calibrated v1 + FP6 overlay

This repository packages two things for serving [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) on NVIDIA DGX Spark:

1. **The EXL3 K2 checkpoint** (repo root): DeepSeek-V4-Flash-0731 with the routed experts quantized to EXL3 2 bpw (MCG codebook) by T.J. Purtell, first published as `wrldsuksgo2mars/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1` at revision `68eaca43e99bfbfd697a5559c7796b983deb38f8`. The weights here are byte-for-byte the same files. That repository is no longer available anonymously, so this is a re-upload under its MIT license.
2. **A prebuilt FP6 dense overlay** (`fp6/`), built by Uncharted Intelligence.

For a separate Rust and CUDA implementation, see [our DeepSeek V4 Flash inference benchmarks on NVIDIA DGX Spark](https://www.unchartedintelligence.ai/blog/deepseek-v4-flash-on-dgx-spark).

## What the FP6 overlay does

DeepSeek V4 Flash keeps its dense linear weights in FP8 (E4M3, block-scaled). The overlay re-encodes a selection of them in a 6-bit format, `e2m3rel32` (E2M3 codes with a per-32-element shift relative to the FP8 block scale), so decode reads fewer bytes for those layers:

- Selected: attention `wq_a`, `wkv`, `wq_b`, `wo_b` and the indexer's `wq_b` in all 43 target layers, plus the shared expert's `w1`, `w2`, `w3`.
- Not selected: `wo_a`, the output head, the dSpark drafter, the compressor and the routed experts (those stay EXL3 K2).
- Size: 322 tensors, 4,414,504,960 weights, about 3.45 GB.
- `fp6/wfmt.json` is the manifest the runtime reads: the format of each tensor, the SHA-256 of `fp6/wfmt-e2m3rel32.safetensors`, and the source shapes and hashes.

The overlay is **lossy**: FP8 → FP6 rounds the selected weights, so outputs change compared to the plain checkpoint. The base checkpoint files are untouched and can be served without the overlay. The overlay is deterministic and can be rebuilt from the checkpoint on CPU (about 16 GB of RAM).

## Files

| Path | What |
|---|---|
| `model-0000{1..10}-of-00010.safetensors`, `model.safetensors.index.json` | EXL3 K2 checkpoint shards and index |
| `quantize_config.json` | EXL3 quantization config |
| `config.json`, `generation_config.json` | DeepSeek V4 Flash config |
| `tokenizer.json`, `tokenizer_config.json` | Tokenizer (unchanged from the base model) |
| `fp6/wfmt-e2m3rel32.safetensors`, `fp6/wfmt.json` | FP6 dense overlay and its manifest |
| `LICENSE` | MIT, DeepSeek |

## Tested setup

- Hardware: NVIDIA DGX Spark (GB10, sm_121a), one Spark (TP1) and two Sparks over RoCE (TP2).
- Runtime: vLLM with DeepSeek V4, EXL3 (MCG codebook) and dSpark speculative decoding support, plus our FP6 overlay loader.
- Settings: 5 dSpark draft tokens, FP8 KV cache (`fp8_ds_mla`). We served with a 131,072-token context window; that is a serving setting, not a model limit (the config allows 1,048,576).

## Usage

Download a pinned revision:

```sh
hf download uncharted-intelligence/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1-fp6 \
  --revision <commit-sha> --local-dir DeepSeek-V4-Flash-0731-EXL3-K2-fp6
```

Serve it with a vLLM build that supports DeepSeek V4, EXL3 (MCG codebook) and dSpark speculative decoding, then send one request to its OpenAI-compatible API:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "Hello"}]}'
```

Use the tokenizer and prompt formatting described in the [original model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731).

## Limitations

- The runtime must support DeepSeek V4 and EXL3 with the MCG codebook. Stock Transformers cannot run the EXL3 shards.
- The FP6 overlay is only read by a runtime that knows the `wfmt.json` format. Other runtimes ignore `fp6/` and serve the plain checkpoint.
- Both the EXL3 K2 experts (2 bpw) and the FP6 overlay are lossy relative to the base model.
- Tested only on DGX Spark (GB10).

---

## Original quantization notes (T.J. Purtell)

The following is the original model card of the EXL3 K2 checkpoint, kept as published.

This is a self-contained EXL3 K2 (2 bpw, MCG codebook) quantization of [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731). The routed expert `gate_proj`, `up_proj`, and `down_proj` weights, including the model's three integrated dSpark blocks, are quantized. Attention, routing, shared-expert, embedding, output-head, and other coordinator weights retain their source representation.

### Calibration

The quantization used 1,426 prompts totaling 1,081,027 tokens. Its deployment-oriented mix contains 360,274 code review/rewrite/ablation tokens, 259,969 multilingual general-knowledge tokens, 220,421 worked math tokens, 130,328 reasoning/termination tokens, and 110,035 structured tool-call tokens. English and Chinese are emphasized while retaining a multilingual tail; code covers Python, C++, CUDA, C, Rust, and a broader systems/application-language mix. Worked math draws from NuminaMath-CoT and Chinese CMATH material, while structured output uses packed xLAM-style schemas, queries, and expected calls.

Quantization was performed layer by layer with quantized-prefix replay, so each later block was calibrated against activations produced through the already-quantized prefix. Natural top-6 router selections supplied expert activations. Experts below the 1,024-row target received deterministic, non-repeating candidates from router ranks 7–12; only any remaining deficit became an explicitly counted isotropic Hessian residual. Hessians were accumulated as FP32 activation Gram matrices, transformed and symmetrized in FP64, and consumed by the EXL3 trellis quantizer with `sigma_reg = 0.025`.

The three dSpark blocks were replayed as complete source-sequence items with all five proposal rows issued jointly. Independent projection work was dynamically scheduled across two Blackwell RTX GPUs and four DGX Sparks; this changes where the offline work ran, not the published checkpoint layout.

### Validation

All 46 routed blocks passed the numerical publication gate. On a source-disjoint 88-prompt / 67,437-token held-out split, the weakest target block had 0.91196 cosine similarity and 0.41132 relative L2 error against the native experts. The three dSpark blocks passed their separate RMS-isotropic proxy gate, and strict-TP4 reconstruction across the complete model had at least 0.99999988 cosine similarity and at most 0.000296 relative L2 error.

In a matched DS4RT run with adaptive dSpark, v1 accepted 3,645 of 6,230 proposed draft tokens (58.51%) and produced 99.66 weighted decode tok/s. The v0 control accepted 3,570 of 6,175 (57.81%) at 98.34 tok/s. Tool Eval Bench 2.3.2's expanded 69-scenario suite scored v1 at 86/100 with decode assistance disabled and enabled; the matched v0 control scored 88/100 in both modes. No request or backend errors occurred in the scored runs.

### Model

The checkpoint follows the source DeepSeek V4 Flash architecture: 43 target blocks, 4,096 hidden size, 256 routed experts with top-6 routing, one shared expert, three integrated dSpark speculative blocks, and a configured maximum position length of 1,048,576 tokens.

The quantization pipeline is built on [GPTQModel](https://github.com/tpurtell/GPTQModel) and [ExLlamaV3](https://github.com/turboderp-org/exllamav3).

## Credits and license

- Base model: [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) by DeepSeek, MIT. The included `LICENSE` (Copyright (c) 2023 DeepSeek) applies to the model weights.
- EXL3 K2 quantization and calibration: T.J. Purtell, MIT, built on GPTQModel and ExLlamaV3 (turboderp).
- FP6 dense overlay: Uncharted Intelligence.
