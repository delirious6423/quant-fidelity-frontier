---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model:
- LiquidAI/LFM2.5-24B-A2B
- unsloth/LFM2.5-24B-A2B-GGUF
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- gguf
- moe
- on-device
- ios
- iphone
- expert-streaming
- vortiax-flow
---

# LFM2.5 24B-A2B · Vortiax Flow GGUF

🌐 **English** · [Español](README.es.md) · [中文](README.zh.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Português](README.pt.md) · [Italiano](README.it.md)

**LFM2.5 24B-A2B generating ~58 tokens per second on an iPhone, fully offline**, even though the model does not fit in the memory iOS gives an app.

This is [Unsloth's UD-IQ2_XXS quantization](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF) of [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B), repackaged for **Vortiax Flow**. Vortiax Flow is a llama.cpp fork that streams the MoE experts from the phone's SSD.

The weights have the same values as Unsloth's file and nothing has been re-quantized. The tensors are reordered, and 3 small learned predictors are added.

| | |
|---|---|
| File | `LFM2.5-24B-A2B-UD-IQ2_XXS-VortiaxFlow.gguf` |
| Size | 7.50 GB (7,498,530,816 bytes) |
| SHA-256 | `be7abed84c229c148733c6b0436a262e1747e9fec10940887344b1454c35c3ad` |
| Quantization | Unsloth Dynamic UD-IQ2_XXS (unchanged) |
| Total / active parameters | ~24B / ~2B |
| Architecture | 40 layers (30 short convolution and 10 attention); layers 0-1 dense, the rest MoE with 64 experts and 4 active (no shared expert) |
| Engine | [Vortiax Flow](https://github.com/FJ-Martinez/vortiax-flow) (llama.cpp fork with SSD expert streaming) |

## Speed

iPhone 18 Pro Max (12 GB, A20 Pro), measured on the phone on 2026-12-10 with the engine's default settings for this model. Greedy decoding; generation is measured over tokens 10-149 of the answer.

| Prompt | Prefill | Time to first token | Generation after it |
|---|---|---|---|
| 46 tokens | 135 tok/s | 0.34 s | **58.1 tok/s** |
| 658 tokens | 446 tok/s | 1.47 s | 58.4 tok/s |
| 2,462 tokens (v0.2) | **1,120 tok/s** | ~2.2 s | 57.2 tok/s |

- **Prefill** is processed in batches, so longer prompts get faster per token. Since engine v0.2, prompts of 1,024 tokens or more use whole-layer prefill: each layer reads all of its experts once per batch with large reads, instead of the experts each group of 512 tokens touches. The long-prompt row was measured with v0.2 on 2026-12-15 (best of two runs); with v0.1 it was 623 tok/s (2,058 tokens). The shorter prompts are not affected.
- **Memory.** The phone keeps ~0.5 GB of resident weights in GPU memory and a cache of ~5.1 GB of experts (50 of the 64 experts per layer). The rest stays on the SSD and is read on demand.
- **Exact output.** The engine's optimizations are checked to give the same text, token for token, as the plain streaming path.

## What is different from the original GGUF

1. **Reordered layout.** The resident tensors come first and the routed experts last, with the same bytes. The phone maps the resident part and reads only the experts each token needs, into a per-layer cache in GPU-shared memory.
   - The router weights are F32 in the original but exactly representable in bf16, so they are stored as bf16 with identical values.
2. **Learned expert predictors inside the GGUF.** They guess which experts will be needed before the GPU asks for them, so they can be read from the SSD in advance. They are stored as raw bytes in `I8` tensors, and only Vortiax Flow reads them.

| Tensor | What it predicts | Size |
|---|---|---|
| `vx.pred.n1` | the experts of the next layer, from the current layer | 9.3 MiB |
| `vx.pred.n2` | the experts two layers ahead | 9.0 MiB |
| `vx.pred.n3` | the experts three layers ahead | 8.7 MiB |

- They were trained on 100 conversations traced on this model, with the model's chat template and chat sampling.
- The next-layer predictor hits 86.7 % of the top 4 on average, against 82.2 % for reusing the router.

## Predictor files

The predictors are also published on their own in `predictors/`, so they can be studied, reused or retrained without parsing the GGUF.

| File | Format | Notes |
|---|---|---|
| `lfm25-24b_n1.vpr` | VPR1, f16 | the exact bytes of `vx.pred.n1` |
| `lfm25-24b_n2.vpr` | VPR1, f16 | the exact bytes of `vx.pred.n2` |
| `lfm25-24b_n3.vpr` | VPR1, f16 | the exact bytes of `vx.pred.n3` |
| `*.f16.safetensors` | F16 | the same values as standard safetensors |

The predictors are trained and stored in f16, so there is no separate higher-precision version. The engine converts them to q8_0 when it loads them.

**Formats** (`int32` little-endian).
- **VPR1:** `"VPR1"`, n_layers, n_in, n_out. Then, for each destination layer, an `int32` flag; when it is 1, an `[n_out, n_in]` f16 matrix follows. Safetensors name: `pred.<kind>.<layer>`.

Here n_in = 2048 (the hidden size) and n_out = 64 (the experts per layer).

## Compatibility

- **Vortiax Flow (required).** The engine detects the `vx.pred.*` tensors and uses them automatically.
- **Stock llama.cpp:** not supported, because the extra tensors are not part of the `lfm2moe` architecture. For desktop or server use, take [Unsloth's original GGUF](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF).

The engine is open source: [github.com/FJ-Martinez/vortiax-flow](https://github.com/FJ-Martinez/vortiax-flow). How it works and more measurements: [vortiax.es](https://vortiax.es). By FJ Martínez: [LinkedIn](https://www.linkedin.com/in/fj-martinez), [@vortiax](https://x.com/vortiax) on X.

## Limitations

- **Quantization quality.** UD-IQ2_XXS is an aggressive low-bit quantization, so expect some quality loss compared with the full-precision model.
- **Speed varies.** It depends on prompt length, sampling settings and how warm the phone is. Long chats in a row run slower than a cold phone.

## Credits and license

- **Model:** [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) by Liquid AI, LFM Open License v1.0.
- **Quantization:** [Unsloth](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF), LFM Open License v1.0.
- **Inference:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), on which Vortiax Flow is built.

This repository is distributed under the **LFM Open License v1.0** (see `LICENSE`), like the original model.

**Modifications:**
- tensor data reordered, with unchanged values;
- F32 routers stored as bf16 with identical values;
- the tensors `vx.pred.n1`, `vx.pred.n2`, `vx.pred.n3` (learned expert predictors) added.

The predictor files in `predictors/` are our own work and are released under the same license as the model.

**LFM Open License v1.0.** This model is a Derivative Work of LFM2.5-24B-A2B and is distributed under the LFM Open License v1.0 (copy in `LICENSE`). The license allows commercial use only for organizations with annual revenue below US$10 million; above that threshold, a separate commercial license from Liquid AI is needed. The modified file is the GGUF: its tensor data is reordered and the tensors listed above are added. The added predictor tensors and the files in `predictors/` are distributed under the same license.
