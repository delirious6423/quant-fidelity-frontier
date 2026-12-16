---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model:
- google/gemma-4-26B-A4B-it
- unsloth/gemma-4-26B-A4B-it-GGUF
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

# Gemma 4 26B-A4B · Vortiax Flow GGUF

🌐 **English** · [Español](README.es.md) · [中文](README.zh.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Português](README.pt.md) · [Italiano](README.it.md)

**Gemma 4 26B-A4B generating ~35 tokens per second on an iPhone, fully offline**, even though the model does not fit in the memory iOS gives an app.

This is [Unsloth's UD-IQ2_XXS quantization](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) of [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it), repackaged for **Vortiax Flow**. Vortiax Flow is a llama.cpp fork that streams the MoE experts from the phone's SSD.

The weights have the same values as Unsloth's file and nothing has been re-quantized. The tensors are reordered, and a pruned copy of the output head and 4 small learned predictors are added.

| | |
|---|---|
| File | `gemma-4-26B-A4B-it-UD-IQ2_XXS-VortiaxFlow.gguf` |
| Size | 10.24 GB (10,238,722,048 bytes) |
| SHA-256 | `6fd1f94e7330edf3b37ea1e4f0ad8a8ebc6b13d4d1f51b53ccedce2bdf73d507` |
| Quantization | Unsloth Dynamic UD-IQ2_XXS (unchanged) |
| Total / active parameters | ~26B / ~4B |
| Architecture | 30 layers, all MoE: 128 experts with 8 active plus a dense MLP in every layer; 25 sliding-window attention layers (1,024 tokens) and 5 global ones |
| Engine | [Vortiax Flow](https://github.com/FJ-Martinez/vortiax-flow) (llama.cpp fork with SSD expert streaming) |

## Speed

iPhone 18 Pro Max (12 GB, A20 Pro), measured on the phone on 2026-12-10 with the engine's default settings for this model. Greedy decoding; generation is measured over tokens 10-149 of the answer.

| Prompt | Prefill | Time to first token | Generation after it |
|---|---|---|---|
| 74 tokens | 114 tok/s | 0.65 s | **34.9 tok/s** |
| 742 tokens | 270 tok/s | 2.75 s | 32.5 tok/s |
| 2,706 tokens (v0.2) | **747 tok/s** | ~3.6 s | 30.8 tok/s |

- **Prefill** is processed in batches, so longer prompts get faster per token. Since engine v0.2, prompts of 1,024 tokens or more use whole-layer prefill: each layer reads all of its experts once per batch with large reads, instead of the experts each group of 512 tokens touches. The long-prompt row was measured with v0.2 on 2026-12-15 (best of two runs); with v0.1 it was 303 tok/s (2,272 tokens). The shorter prompts are not affected.
- **Memory.** The phone keeps ~1.4 GB of resident weights in GPU memory and a cache of ~3.7 GB of experts (61 of the 128 experts per layer). The rest stays on the SSD and is read on demand.
- **Exact output.** The engine's optimizations are checked to give the same text, token for token, as the plain streaming path.

## What is different from the original GGUF

1. **Reordered layout.** The resident tensors come first and the routed experts last, with the same bytes. The phone maps the resident part and reads only the experts each token needs, into a per-layer cache in GPU-shared memory.
2. **Pruned output head** (`output.kept`). This is a copy of the head with 166,797 of the 262,144 tokens (Latin script, ASCII, symbols, punctuation, emoji, the 256 byte tokens and the special tokens). It saves memory and time on every token.
   - The full head is still in the file. Set `LLAMA_VOCAB_FULL_HEAD=1` to use it.
   - With the pruned head the model cannot write other scripts, such as Chinese, Japanese or Cyrillic.
3. **Learned expert predictors inside the GGUF.** They guess which experts will be needed before the GPU asks for them, so they can be read from the SSD in advance. They are stored as raw bytes in `I8` tensors, and only Vortiax Flow reads them.

| Tensor | What it predicts | Size |
|---|---|---|
| `vx.pred.n1` | the experts of the next layer, from the current layer | 19.9 MiB |
| `vx.pred.n2` | the experts two layers ahead | 19.3 MiB |
| `vx.pred.l0` | the experts of layers 0-2 of the next token, from the last layer of the current one | 2.1 MiB |
| `vx.pred.token` | the same layers of the next token, from the embedding of the sampled token | 4.1 MiB |

- They were trained on 100 conversations traced on this model, with the model's chat template and chat sampling.
- The next-layer predictor hits 87.0 % of the top 8 on average, against 70.0 % for reusing the router.
- For layers 0-2 of the next token, the top-8 hit rate is 76 / 65 / 66 % from the last layer, and 81 / 68 / 70 % once the sampled token is known.

## Predictor files

The predictors are also published on their own in `predictors/`, so they can be studied, reused or retrained without parsing the GGUF.

| File | Format | Notes |
|---|---|---|
| `gemma4-26b_n1.vpr` | VPR1, f16 | the exact bytes of `vx.pred.n1` |
| `gemma4-26b_n2.vpr` | VPR1, f16 | the exact bytes of `vx.pred.n2` |
| `gemma4-26b_l0.vpr` | VPR1, f16 | the exact bytes of `vx.pred.l0` |
| `gemma4-26b_token.vpt` | VPT1, f16 | the exact bytes of `vx.pred.token` |
| `*.f16.safetensors` | F16 | the same values as standard safetensors |

The predictors are trained and stored in f16, so there is no separate higher-precision version. The engine converts them to q8_0 when it loads them.

**Formats** (`int32` little-endian).
- **VPR1:** `"VPR1"`, n_layers, n_in, n_out. Then, for each destination layer, an `int32` flag; when it is 1, an `[n_out, n_in]` f16 matrix follows. Safetensors name: `pred.<kind>.<layer>`.
- **VPT1:** `"VPT1"`, n_targets, n_in, n_out. Then, for each target, the layer and two `[n_out, n_in]` f16 matrices: one for the hidden state and one for the token embedding. Safetensors names: `pred.token.<layer>.attn` and `.embd`.

Here n_in = 2816 (the hidden size) and n_out = 128 (the experts per layer).

## Compatibility

- **Vortiax Flow (required).** The engine detects the `vx.pred.*` tensors and uses them automatically.
- **Stock llama.cpp:** not supported, because the extra tensors are not part of the `gemma4` architecture. For desktop or server use, take [Unsloth's original GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF).

The engine is open source: [github.com/FJ-Martinez/vortiax-flow](https://github.com/FJ-Martinez/vortiax-flow). How it works and more measurements: [vortiax.es](https://vortiax.es). By FJ Martínez: [LinkedIn](https://www.linkedin.com/in/fj-martinez), [@vortiax](https://x.com/vortiax) on X.

## Limitations

- **Quantization quality.** UD-IQ2_XXS is an aggressive low-bit quantization, so expect some quality loss compared with the full-precision model.
- **Speed varies.** It depends on prompt length, sampling settings and how warm the phone is. Long chats in a row run slower than a cold phone.
- **Latin script only by default** (pruned head; see above).
- **Text only.** The original's image input is not part of this build.

## Credits and license

- **Model:** [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) by Google, Apache 2.0.
- **Quantization:** [Unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), Apache 2.0.
- **Inference:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), on which Vortiax Flow is built.

This repository is distributed under the **Apache License 2.0** (see `LICENSE`), like the original model.

**Modifications:**
- tensor data reordered, with unchanged values;
- a pruned copy of the output head (`output.kept`) added;
- the tensors `vx.pred.n1`, `vx.pred.n2`, `vx.pred.l0`, `vx.pred.token` (learned expert predictors) added.

The predictor files in `predictors/` are our own work and are released under the same license as the model.
