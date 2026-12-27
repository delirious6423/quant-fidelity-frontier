---
license: apache-2.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-27B
- incoai/Qwen3.8-27B-DFlash2
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- redline
- quantized
- rocm
- rdna4
---

# Qwen3.8-27B for redline

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), quantized and repacked for [redline](https://github.com/meefik/redline), an inference engine for one card: the AMD Radeon AI PRO R9700 (32 GB). These `.red` files run only with redline; they do not load in Transformers, vLLM or llama.cpp. This is not an official release of the model's authors.

Context: up to 262,144 tokens.

## What was changed

The text model's large matrices are trellis-coded with GPTQ calibration: 151 of the 256 width-searched units in 4 bits, the rest in 3, and the output head and embedding in 4. 3.61 bits a weight overall.

The weights are modified from the originals: quantized, and some tensors rotated, concatenated or padded for the engine's kernels. The tokenizer is packed into `core.red`. The vision tower is coded in 8 bits.

The drafter for speculative decoding is [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (Apache-2.0), repacked.

## Files

| File | Size | What it holds |
|---|---|---|
| `core.red` | 12.1 GB | the model |
| `drafter.red` | 1.0 GB | drafter (optional) |
| `vision.red` | 0.62 GB | vision tower (optional, for pictures) |
| `ref.red` | 0.59 GB | reference for `redline score` |

## Run

Needs Linux, an R9700 and ROCm; see the [redline README](https://github.com/meefik/redline#what-you-need). From the redline folder:

```bash
make -j$(nproc) engine
hf download <user>/Qwen3.8-27B-redline --local-dir models/qwen3_8-27b
build/redline serve
```

The server speaks the OpenAI API at `http://127.0.0.1:8000/v1`; the model's name is `qwen3_8-27b`. To check that your build and files reproduce the numbers below:

```bash
build/redline score --models models qwen3_8-27b
```

## Quality

Against the original bf16 model on 66 fixed documents (code, Markdown, prose):

| Measure | Value |
|---|---|
| KL divergence, over the original's top 512 tokens and the rest as one (lower is better) | 0.0176 |
| Same most likely next token | 95.2 % |
| Perplexity against the original's (1.000 is equal) | 1.0065 |
| Bits per weight | 3.61 |

`ref.red` holds those documents and the original model's top-512 log-probabilities on them. These figures measure closeness to the original, not task ability. Safety behaviour was not re-evaluated after quantization.

## Speed

One R9700 at 300 W, 16,000-token context, tokens per second, prose / code:

| | |
|---|---|
| Prefill | 3,409 / 3,403 |
| Decode | 43.9 / 43.9 |
| Decode with drafting | 59.0 / 156.0 |
| Decode with drafting, 8 conversations (total) | 244.0 / 288.6 |

## Licence

Apache-2.0 ([LICENSE](LICENSE)), as the original model and the drafter.
