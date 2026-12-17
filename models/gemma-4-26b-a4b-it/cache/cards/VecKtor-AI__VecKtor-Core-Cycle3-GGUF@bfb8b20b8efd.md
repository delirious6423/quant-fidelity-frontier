---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
pipeline_tag: text-generation
---

# VecKtor-Core 28+ — Cycle 3 Community Preview

A GGUF adaptation of **Gemma 4 26B A4B IT** by Google DeepMind. The Community GGUF is intended for use **without the separate Cycle 3 LoRA**. “28+” is the project name, not a measured parameter count. This model distribution is separate from the Windows V8 engine and from VecKtor OS.


The GGUF is free to download under Apache 2.0 and requires no LoRA. The reference benchmarks were run with the VecKtor V8 BALANCED engine, which has not been publicly released.

## Local use

Use the verified model file `vecktor-core-28b-v3-cycle3.gguf` with a GGUF runtime that supports the native Gemma template. The tested setup was **V8 Vulkan BALANCED** on Windows 11 x64, Radeon RX 9060 XT 16 GB, Intel Core i9‑11900K and 64 GB RAM. For the comparable API behavior on that engine, explicitly set `chat_template_kwargs.enable_thinking=false` and do not load a LoRA adapter. The published test settings were temperature 0, top_p 1, seed 314159, maximum 1,024 generated tokens, and a 32,768-token configured context. Runtime compatibility with other engines or GPUs was not established.

| Evidence | Observed on the reference host |
|---|---|
| Controlled A/B, 100 prompts, no LoRA | **831/1,000**, 62 perfect answers, 0 incomplete responses, 0 technical errors |
| No-LoRA performance in the A/B | **43.01 tokens/s** end-to-end, first visible token around **265 ms**, about **13 GiB** dedicated VRAM |
| Separate Community RC1 browser pilot | **27,693 input tokens** without truncation; all three markers recalled; **110/130** on 13 new items |

The measurements describe one PC and test corpus, not a minimum hardware specification. There is no clean-Windows or network-disconnected validation claim. The model can misunderstand instructions and make unsupported statements. Code answers were assessed statically, not executed.

[Model card](MODEL_CARD.md) · [Credits](CREDITS.md) · [Modifications](MODIFICATIONS.md) · [Notices](NOTICE)

## Official links / Liens officiels

- [GitHub: VecKtor-Core](https://github.com/techno4242-cmyk/VecKtor-Core)
- [Official VecKtor website / Site officiel](https://vecktor-os.com/)
