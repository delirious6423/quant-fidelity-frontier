---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- gemma4
- nvfp4
- gptq
- quantized
- coyote
---

# Gemma-4-26B-A4B-Coyote

> [!WARNING]
> **These weights are built for Coyote only.** Coyote is the private inference engine inside the Mimir desktop app.
> They are not meant to be used with llama.cpp, vLLM, Transformers, SGLang, TGI, Ollama, LM Studio or any other
> inference engine. Other engines will fail to load them or will give wrong output. No support is given for other
> engines. If you want Gemma 4 for another engine, use Google's original weights: [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).

This is [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (Gemma 4 26B-A4B, instruction-tuned) quantized to NVFP4 with
GPTQ, in the weight layout that Coyote reads. The model, its training and its capabilities are Google DeepMind's. Only
the weight format changed.

## What changed from the original

| | |
| --- | --- |
| Base model | `google/gemma-4-26B-A4B-it` |
| Architecture (from `config.json`) | `gemma4` (`Gemma4ForConditionalGeneration`), mixture of experts: 30 decoder layers, hidden size 2816, 128 experts with 8 active per token |
| Decoder linear layers | NVFP4: FP4 (E2M1) elements packed two per byte, one FP8 (E4M3) scale per group of 16 values, one FP32 global scale per tensor |
| Algorithm | GPTQ (calibrated, not round-to-nearest), scale search 4, no rotation |
| Output head (`lm_head`) | NVFP4 as well |
| Kept in BF16 | token embeddings (`embed_tokens`), norms, `q_norm`/`k_norm`, `layer_scalar`, the MoE router (`router.proj`, `router.scale`, `router.per_expert_scale`) and the vision encoder with its embedding projection. The expert weights themselves are NVFP4 |
| Size | 16.86 GB for the whole repo, of which `model.safetensors` is 16.83 GB |
| Files | `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`, `processor_config.json`, `hf_quant_config.json` |

The exact quantization settings are in `hf_quant_config.json` (`producer`: `coyote` 0.1.0). The tokenizer, chat template,
`generation_config.json` and `processor_config.json` come from the Gemma 4 release; the quantization does not change
them.

## Use

This build is downloaded and run by **Mimir**, which lists it in the model catalog of its Ravens assistant. Coyote loads
it with its NVFP4 weight-only path. Nothing else is needed from you: pick the model in Mimir and it fetches the files.

- **GPU memory:** about 21.0 GiB with Coyote at a 16k context (`--ctx 16384`, prefix cache pool on). With the pool
  off it reads about 19.0 GiB. These are measured figures (Coyote 1.6.0, one RTX 5090 with 32 GiB); a larger
  context costs more, and a card with less free memory gets a smaller pool.
- **GPU:** an NVIDIA RTX 50-series card. Coyote runs on the RTX 50 series only.
- **Inputs:** Images: yes. Audio: no (the catalog marks audio as not supported for this build).

## Quality

No benchmark figures are published for this build. NVFP4 is a lossy 4-bit format: expect small differences from the
original, and measure on your own task before relying on it.

## License and attribution

Gemma 4 is released by Google DeepMind under the Apache License 2.0 (see the
[Gemma 4 license page](https://ai.google.dev/gemma/docs/gemma_4_license) and the
[original model card](https://huggingface.co/google/gemma-4-26B-A4B-it)). This quantized derivative is released under the same
license. The weights were modified from the original as described above. Please also read and follow the original model
card's terms of use and its stated limitations.
