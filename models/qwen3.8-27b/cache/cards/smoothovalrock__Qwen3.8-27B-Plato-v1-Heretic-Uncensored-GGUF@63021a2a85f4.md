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
---

<!-- PLATO_BRAND_BAR -->
> **Follow the research & deep-dives:** [**Substack (`smoothovalrock.substack.com`)**](https://smoothovalrock.substack.com) · [**X (`@SmoothOvalRock`)**](https://x.com/SmoothOvalRock) · [**GitHub (`platos-key`)**](https://github.com/Clifford-Swartz/platos-key) · Collections: [**Qwen3.8-27B**](https://huggingface.co/collections/smoothovalrock/plato-qwen38-27b-surgical-heretic-and-coding-ggufs-6b3060a94ee68ab241728e3c) | [**Gemma 4 26B & Carved 13B**](https://huggingface.co/collections/smoothovalrock/plato-gemma-4-26b-a4b-and-carved-13b-a4b-heretic-ggufs-6b3060a94ee68ab241728e46) | [**Muse Glimmer 1.5**](https://huggingface.co/collections/smoothovalrock/plato-muse-glimmer-15-native-int4-and-heretic-ggufs-6b2750599166be37cabc2400) | [**Nemotron Cascade 3**](https://huggingface.co/collections/smoothovalrock/plato-nemotron-cascade-3-hybrid-mamba-moe-and-heretic-ggufs-6b301af24fdd601f5154e89c)  
> *If these zero-lobotomy surgical GGUFs save you VRAM or tokens, hit the **❤️ Like** button at the top so Hugging Face surfaces non-nerfed builds.*
<!-- /PLATO_BRAND_BAR -->

<div align="center">
  <img src="./hero_uncensored.svg" alt="Qwen3.8-27B Plato v1 Heretic Uncensored Hero" width="100%"/>
</div>

---

<!-- PLATO_QUICKSTART_V2 -->
## ⚡ 1-Click Run (`Ollama` · `LM Studio` · `llama.cpp`) & Head-to-Head Baked-GGUF Scorecard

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
<!-- /PLATO_QUICKSTART_V2 -->

---

## 📦 Root-Level Files Included

| File | Size | Target Hardware / Role |
| :--- | :---: | :--- |
| `Qwen3.8-27B-Plato-v1-Uncensored-UD-Q4_K_M.gguf` | `16.88 GiB` | 20–24 GB VRAM / 24–32 GB Mac Flagship |
| `Qwen3.8-27B-Plato-v1-Uncensored-UD-IQ4_XS.gguf` | `14.94 GiB` | 16–20 GB VRAM Balanced Tier |
| `Qwen3.8-27B-Plato-v1-Uncensored-UD-Q3_K_XL.gguf` | `13.86 GiB` | 16 GB VRAM Long-Context Tier |
| `Qwen3.8-27B-Plato-v1-Heretic-Toggle-LoRA.gguf` | `11.27 MiB` | Standalone Rank-2 `--lora-scaled` dynamic refusal toggle for ANY `Qwen3.8-27B` GGUF |
| `mmproj-F16.gguf` | `0.86 GiB` | Multimodal Vision Projector (`--mmproj mmproj-F16.gguf`) |

## 🔬 Why `Qwen3.8-27B` Needs Hybrid-Aware `Plato's Key + Heretic v2+`

`Qwen/Qwen3.8-27B` is **not** a standard dense Transformer: across its `64` layers, `48` layers are recurrent **`Qwen3_5GatedDeltaNet`** linear-attention state writers (`16` key heads, `48` grouped value heads) and **only `16` layers (`[3, 7, 11, ..., 63]`, `25%` of depth)** are global `full_attention` KV bottlenecks:
1. **100% Sparse `Full-Attention` Protection (`0 / 16` Touched):** Standard `Heretic` / abliteration rankers modify `full_attention` `o_proj` matrices first because they integrate full-sequence KV context, degrading multi-step dynamic programming, bare-metal C99 pointer codecs, and parallel `<tool_call>` schemas. We lock `attn_mult = 0.00` across all `16` global attention layers and restrict Rank-2 projection strictly upstream of `L63`.
2. **Pre-Distill 3-Gate On-Policy `<think>` Extraction + Top-16 Benign Engineering SVD Shield:** Refusal directions `(r_1, r_2)` are harvested across `<think>` onset, `+24` on-policy reasoning tokens, and non-thinking `<think></think>` onset, then projected strictly orthogonal to the **19-dimensional benign coding/math/tool SVD subspace** (`WRMD` ridge-weighted).
3. **Hybrid `F16-SSM` Baking + Exact `conversion/qwen.py` `_reorder_v_heads` GGUF Parity:** Re-quantizing modified recurrent `ssm_out.weight` tensors back into 32/256-element blocks introduces shared-scale Frobenius jitter that compounds across recurrent DeltaNet state scans. Promoting the modified `ssm_out.weight` writers to exact `F16` while respecting `llama.cpp`'s `[16, 3, 128] -> [3, 16, 128]` V-head column permutation preserves full coding intelligence in the standalone baked GGUF (`KL = 0.0081` across all `248,320` tokens).
