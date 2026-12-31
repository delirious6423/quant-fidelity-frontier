---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM2.5-24B-A2B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- janas
- jns
- local-inference
- cpu-inference
- liquid
- lfm2
- mixture-of-experts
---

# LFM2.5-24B-A2B for Janas-LLM

> **Licence:** these files are under Liquid AI's **LFM Open License v1.0**, as the original model - not Apache 2.0. It allows use, changes and redistribution with a copy of the licence and a notice of the changes; **commercial use is granted only to those whose yearly revenue is under 10 million US dollars** (section 5). Read `LICENSE` before using the model.

> **Compatibility:** this model is not compatible with the current release of Janas and Brebus (2026-12-28) or with earlier ones: its architecture (`lfm2moe`) is read from the next release on. Until then it needs a build of the [`develop` branch](https://github.com/prabanta-dev/janas/tree/develop).

**Over a conversation of 300 tokens in the model's own format, Janas-LLM's most likely next token is llama.cpp's at 288 positions, from the same quantized weights; in blocks of 64 tokens at 245 of 256 on the CPU, 244 with the GPU's whole pass and 249 with the layers on the NPU.**

| Device (Intel Core Ultra 9 185H, Arc GPU, AI Boost NPU) | most likely token as llama.cpp |
|---|---:|
| CPU, token by token | 288 of 300 |
| CPU, blocks of 64 | 245 of 256 |
| GPU products, blocks of 64 | 247 of 256 |
| GPU, the whole pass, blocks of 64 | 244 of 256 |
| GPU, the whole pass, token by token | 291 of 300 |
| GPU as a card with memory of its own, token by token | 289 of 300 |
| NPU, 40 of 40 layers whole (FP16), blocks of 64 | 249 of 256 |
| GPU and NPU together, blocks of 64 | 248 of 256 |

Checked on 31 December 2026 with `llm_eval` against the logits of llama.cpp (4ce0974e7) on the same GGUF file, over a conversation LFM2.5-2.6B wrote. A check of the numbers, not of speed: no speed figures were measured for this model yet. At a few positions of this text (21, 23 and 24) the model's choice of experts sits at a tie: there the logits are up to 9.6 from llama.cpp's, and two computations of Janas-LLM itself (the CPU's with eight-bit and with sixteen-bit keys, the GPU's) are 6 to 13 from each other - as far from one another as from llama.cpp. The tokenizer gives llama.cpp's tokens on the conversation, on a text of nine scripts, emoji and runs of spaces and on one of combining marks, joiners and contractions (622 of 622). The conversations are written by the model's own chat template, which Janas-LLM's interpreter renders as Python's Jinja2 does (36 conversations of 36). The model always reasons before it answers - its template opens the reasoning itself - and calls tools in its own notation, a Python list of calls.

A mixture of 64 experts a layer, of which a token takes 4, past two dense layers; short convolutions in 30 of its 40 layers. Janas-LLM keeps the experts on disk and reads those a text needs.

These are the model's weights converted to **JNS**, the format of Janas-LLM, the inference engine in C of [Janas](https://github.com/prabanta-dev/janas), for ordinary computers, with or without a GPU. The files are read by Janas-LLM only.

## Files

| File | Size | SHA-256 | Converted from |
|---|---:|---|---|
| `lfm2.5-24b-a2b-q4km.jns` | 14.53 GB | `a2206380024886ee2ebab58e8eb4ba048e17c723d15e4ae665f427e8d1ba4935` | [LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) `LFM2.5-24B-A2B-Q4_K_M.gguf` (SHA-256 `d3334405b96228eb9908cdebb5c6194908f2da64282bda852afc3a3910c64e7d`, revision `d790f111`) |

## What was changed

These files are a modified work of the original model: the licence asks that modified files say so (section 4b). Nothing was retrained or pruned: the file is the GGUF file quantized by Liquid AI, rewritten by Janas-LLM's `gguf2jns` in the order Janas reads it, with the metadata carried over.

## Licence and attribution

Licensed under the **LFM Open License v1.0**, as the original model: see `LICENSE`, the licence file of the original repository, unchanged.

- Model and quantized GGUF: [LiquidAI/LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B), by Liquid AI, Inc.
- Converted to JNS by the Janas project with Janas-LLM ([prabanta-dev/janas](https://github.com/prabanta-dev/janas), GPL-3.0-or-later; the licence of the engine does not apply to these files).
