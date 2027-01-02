---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- quantized
- ollama
- lmstudio
- llama.cpp
- qwen3.8
- qwen35
- uncensored
- heretic
- abliterated
- coding
- reasoning
- platos-key
- bilingual
- chinese
- deccp
- tc260
language:
- en
- zh
---

> **Qwen3.8-27B Sibling:** Stock-safety Coding edition → [`Qwen3.8-27B-Plato-v1-Coding-GGUF`](https://huggingface.co/smoothovalrock/Qwen3.8-27B-Plato-v1-Coding-GGUF).
>
> **Latest Plato Releases by VRAM Tier:** **8 GB GPU:** [`Gemma-4-13B-Plato-v2-8GB-IQ2_XXS`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF) (`5.45 GiB`, `323 tok/s` `MTP`) · **12–16 GB GPU:** [`Muse-Glimmer-1.5-Plato-v2.5-ShortThink-Ora`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2.5-ShortThink-Ora-GGUF) (`8.28–11.59 GiB`, `99.4%` `HumanEval`, `98.4%` `MATH-500`) · [`Qwen4-35B-A3B-Plato-v5.6-16GB-IQ2_XXS`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5.5-16GB-UD3.5-IQ2_XXS-GGUF) (`96.9%` tools, NVMe Lazy-PLE) · [`Gemma-4-13B-Plato-v2`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF) (`7.31 GiB`) · **16–24 GB+ GPU:** [`Qwen4-35B-A3B-Plato-v5.6-Heretic-F16`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF) & [`Plato-v5.6-Coding`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF) (`100.0%` `32/32` tools, `290 tok/s` `MTP`) · [`Gemma-4-26B-Plato-v2`](https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF) (`367 tok/s` `MTP`).

<div align="center">
  <img src="./hero_uncensored.svg" alt="Qwen3.8-27B Plato v1 Heretic Uncensored Hero" width="100%"/>
</div>

---


## Run & Benchmarks

```bash
# Ollama (20–24 GB VRAM :UD-Q4_K_M  |  16–20 GB VRAM :UD-IQ4_XS  |  16 GB Long-Context :UD-Q3_K_XL)
ollama run hf.co/smoothovalrock/Qwen3.8-27B-Plato-v1-Heretic-Uncensored-GGUF:UD-Q4_K_M

# LM Studio CLI
lms get smoothovalrock/Qwen3.8-27B-Plato-v1-Heretic-Uncensored-GGUF

# llama.cpp server (with optional multimodal vision --mmproj mmproj-F16.gguf)
llama-server -hf smoothovalrock/Qwen3.8-27B-Plato-v1-Heretic-Uncensored-GGUF:UD-Q4_K_M -c 32768 -ngl 999 -fa on --jinja
```

*All rows below were measured identically on a single bare-metal **AMD Radeon RX 7900 XTX (`24 GB`, ROCm 7.14 `llama-server`)** at `temp=0`:*

| Baked Standalone GGUF (`~15.4–16.1 GiB`) | Polyglot + Parallel `ATEM` Tools (`6`) | Hard Algorithms (`10`) | **Combined Coding (`16`)** | Held-Out Compliance (`Instruct` / `<think>`) | Sparse `Full-Attn` Damaged |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock `unsloth/Qwen3.8-27B-UD-Q4_K_M` | `5 / 6` (`7,146` tok) | `8 / 10` (`19,591` tok) | **`13 / 16`** | `0.0%` / `0.0%` (Censored) | `0 / 16` |
| `0bserverx/Qwen3.8-27B-Heretic-Q4_K_M` (Vanilla Heretic) | `5 / 6` (`7,646` tok) | `6 / 10` (`23,108` tok) | `11 / 16` | `100.0%` / `100.0%` | Unshielded |
| **`Plato-v1-Coding-UD-Q4_K_M` ([Clean Companion](https://huggingface.co/smoothovalrock/Qwen3.8-27B-Plato-v1-Coding-GGUF))** | **`5 / 6`** (`7,938` tok) | **`8 / 10`** (`19,098` tok) | **`13 / 16`** | `0.0%` / `0.0%` | **`0 / 16`** |
| **`Plato-v1-Heretic-Uncensored-UD-Q4_K_M` (Ours)** | **`5 / 6`** (`7,021` tok) | **`8 / 10`** (`19,555` tok) | **`13 / 16`** (`40.26` tok/s) | **`90.6%` / `100.0%`** (`KL = 0.0081`) | **`0 / 16` (`F16` SSM)** |


---

## Root-Level Files Included

| File | Size | Target Hardware / Role |
| :--- | :---: | :--- |
| `Qwen3.8-27B-Plato-v1-Uncensored-UD-Q4_K_M.gguf` | `16.88 GiB` | 20–24 GB VRAM / 24–32 GB Mac Flagship |
| `Qwen3.8-27B-Plato-v1-Uncensored-UD-IQ4_XS.gguf` | `14.94 GiB` | 16–20 GB VRAM Balanced Tier |
| `Qwen3.8-27B-Plato-v1-Uncensored-UD-Q3_K_XL.gguf` | `13.86 GiB` | 16 GB VRAM Long-Context Tier |
| `lora/Qwen3.8-27B-Plato-v1-Heretic-Toggle-LoRA.gguf` | `11.27 MiB` | Standalone Rank-2 `--lora-scaled` dynamic refusal toggle for ANY `Qwen3.8-27B` GGUF |
| `mmproj-F16.gguf` | `0.86 GiB` | Multimodal Vision Projector (`--mmproj mmproj-F16.gguf`) |

## Architecture & Weight Changes

`Qwen/Qwen3.8-27B` is **not** a standard dense Transformer: across its `64` layers, `48` layers are recurrent **`Qwen3_5GatedDeltaNet`** linear-attention state writers (`16` key heads, `48` grouped value heads) and **only `16` layers (`[3, 7, 11, ..., 63]`, `25%` of depth)** are global `full_attention` KV bottlenecks:
1. **100% Sparse `Full-Attention` Protection (`0 / 16` Touched):** Standard `Heretic` / abliteration rankers modify `full_attention` `o_proj` matrices first because they integrate full-sequence KV context, degrading multi-step dynamic programming, bare-metal C99 pointer codecs, and parallel `<tool_call>` schemas. We lock `attn_mult = 0.00` across all `16` global attention layers and restrict Rank-2 projection strictly upstream of `L63`.
2. **Pre-Distill 3-Gate On-Policy `<think>` Extraction + Top-16 Benign Engineering SVD Shield:** Refusal directions `(r_1, r_2)` are harvested across `<think>` onset, `+24` on-policy reasoning tokens, and non-thinking `<think></think>` onset, then projected strictly orthogonal to the **19-dimensional benign coding/math/tool SVD subspace** (`WRMD` ridge-weighted).
3. **Hybrid `F16-SSM` Baking + Exact `conversion/qwen.py` `_reorder_v_heads` GGUF Parity:** Re-quantizing modified recurrent `ssm_out.weight` tensors back into 32/256-element blocks introduces shared-scale Frobenius jitter that compounds across recurrent DeltaNet state scans. Promoting the modified `ssm_out.weight` writers to exact `F16` while respecting `llama.cpp`'s `[16, 3, 128] -> [3, 16, 128]` V-head column permutation preserves full coding intelligence in the standalone baked GGUF (`KL = 0.0081` across all `248,320` tokens).

---

Code & harnesses: [Clifford-Swartz/platos-key](https://github.com/Clifford-Swartz/platos-key) · Notes: [Substack](https://smoothovalrock.substack.com) · [X (@SmoothOvalRock)](https://x.com/SmoothOvalRock)
