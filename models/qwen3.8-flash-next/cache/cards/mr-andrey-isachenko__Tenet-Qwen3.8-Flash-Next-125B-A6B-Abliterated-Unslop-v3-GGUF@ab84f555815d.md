---
license: apache-2.0
language: [en, zh, ru]
base_model: [Qwen/Qwen3.8-Flash-Next, mr-andrey-isachenko/Tenet-125B-A6B-Qwen3.8-Unslop-v3]
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
quantized_by: mr-andrey-isachenko
tags:
- gguf
- llama.cpp
- ollama
- lmstudio
- jan
- abliterated
- uncensored
- unslop
- tenet
- lancet
- cka-gguf
- conversational
- coding
- agentic
- tool-use
- moe
- mtp
- speculative-decoding
---

# Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF

Official llama.cpp GGUF quantizations of
**[Tenet-125B-A6B-Qwen3.8-Unslop-v3](https://huggingface.co/mr-andrey-isachenko/Tenet-125B-A6B-Qwen3.8-Unslop-v3)** — the Tenet
*Lancet*-engine surgical de-refusal / de-slop fine-tune of
[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), quantized with the
**CKA-protected** mixed-precision recipe instead of a uniform
`llama-quantize` pass.

## Quickstart

```bash
ollama run hf.co/mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF:Q4_K_M
```

```bash
llama-cli -hf mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF:Q4_K_M -ngl 99 -c 16384 -cnv
```

LM Studio: search for **Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF** and pick the quantization that
fits your VRAM budget.

## Quant ladder

| File | Quant | Notes |
| --- | --- | --- |
| `Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-IQ4_XS.gguf` | IQ4_XS | smallest, laptop VRAM friendly |
| `Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-Q4_K_M.gguf` | Q4_K_M | recommended size/quality balance |
| `Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-Q5_K_M.gguf` | Q5_K_M | higher fidelity, still compact |
| `Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-Q6_K.gguf` | Q6_K | near-BF16 fidelity |
| `Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-Q8_0.gguf` | Q8_0 | near-lossless |

## CKA-Protected Surgical Subspace & MoE Router Freeze (`H14` + `H18` + `H20`)

These quantizations are **not** uniform `llama-quantize` mirrors of the
parent checkpoint. The CKA-guided mixed-precision recipe
(`cka_quant_recipe.json` in this repository) keeps the layers whose
activations carry the surgical subspace — and, for MoE checkpoints, the
router and shared experts — at high bitrate, so refusal and slop behaviour
never re-leaks under 4-6 bit quantization:

- **Selected surgical layers** (`selected_layers`): 27, 28, 29, 30, 31, 32, 33, 34
- **Protected `Q8_0` layers** (`q8_0_layers`): 27, 28, 29, 30
- **`Q6_K` layers** (`q6_k_layers`): 31, 32, 33, 34
- **Estimated average bitrate** (`estimated_avg_bpw`): see `cka_quant_recipe.json`
- **MoE router freeze:** the routed-expert routing tensors (`ffn_gate_inp`) and `shared_expert` weights are always kept at BF16 / Q8_0 so the gate logits stay bit-identical to the surgery output — a uniform `llama-quantize` pass silently degrades them.

Compared to a uniform quantization of the same average size, this keeps the
surgery's suppression intact while still hitting the laptop-friendly
bitrates listed above.
