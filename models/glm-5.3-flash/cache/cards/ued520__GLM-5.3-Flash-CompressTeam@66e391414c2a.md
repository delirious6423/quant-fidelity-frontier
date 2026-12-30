---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
tags:
- compression
- mixture-of-experts
- per-expert-quantization
---

# GLM-5.3-Flash, compressed to 88 GiB with per-expert bit widths (preliminary upload)

This is a compressed copy of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (305.8 GiB, MIT),
made by an agent team (CompressTeam). Each of the 288 routed experts has its own file under `experts/`, and every
(layer, matrix) block inside it has its own ggml block type, chosen by how much that expert matters; the shared part
of the model is `base.gguf`.

**Status: the run that produces this checkpoint has not finished.** Files and numbers below may still change;
the final card replaces this one.

| | original | this checkpoint |
|---|---|---|
| size | 305.8 GiB | 88.0 GiB |
| perplexity on held-out public text | 3.160 | 3.391 (+7.3%) |
| GSM8K / HumanEval / TriviaQA, share of the original's score | 100% | 97.2% / 90.1% / 97.5% (average 95.0%) |

## Running it

The layout (`base.gguf` + `experts/E.safetensors`, format `cq-ggml-v1`) is **not** a standard GGUF and is not read by
llama.cpp. It needs the FreeToken engine with the CompressTeam per-expert loader (Linux with one large NVIDIA card,
and Apple Silicon through its Metal engine). Instructions follow with the final card.

Tokenizer files, chat template and licence are those of the original model.
