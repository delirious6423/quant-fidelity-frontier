---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags: [gguf, ingot]
---

# Ingot genesis, 27B (7.2 GB)

The starting model of Ingot's Qwen3.8-27B competition (Bittensor subnet 97): the model a first challenger has to beat.

It is Unsloth's `Qwen3.8-27B-UD-IQ1_M.gguf` from
[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) at revision `4af51b35`,
written under the competition's header with `scripts/conform_gguf.py --plain`:

- 755 of its 851 tensors are byte for byte Unsloth's.
- 96 small tensors (`ssm_alpha`, `ssm_beta`), which the competition keeps unquantized, are stored as BF16.
- The metadata is the competition's (architecture, tokenizer, chat template).

| | |
|---|---|
| File | `Ingot-genesis-27B-7GB.gguf`, 6,751,283,520 bytes |
| In memory | 6,740,289,536 bytes (the competition's limit is 7,200,000,000) |
| sha256 | `896a63957d15189b4f8cf84f28bfd90fd3d53f42b22f4af25ea5d9b6433128dc` |

It runs on the fork the competition's evaluation uses, [DendriteLabs/llama.cpp](https://github.com/DendriteLabs/llama.cpp).
Rules and tools: <https://theingot.ai/llms.txt>.

Credit for the quantization goes to Unsloth; the model is Qwen3.8-27B by Alibaba Cloud (Apache 2.0).
