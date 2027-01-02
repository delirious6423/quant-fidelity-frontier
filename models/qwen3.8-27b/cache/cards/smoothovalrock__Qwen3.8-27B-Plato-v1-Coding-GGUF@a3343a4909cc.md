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
- coding
- reasoning
- tool-use
- platos-key
- bilingual
- chinese
language:
- en
- zh
---

> **Qwen3.8-27B Sibling:** Uncensored SVD-shielded edition → [`Qwen3.8-27B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Qwen3.8-27B-Plato-v1-Heretic-Uncensored-GGUF).
>
> **Latest Plato Releases by VRAM Tier:** **8 GB GPU:** [`Gemma-4-13B-Plato-v2-8GB-IQ2_XXS`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF) (`5.45 GiB`, `323 tok/s` `MTP`) · **12–16 GB GPU:** [`Muse-Glimmer-1.5-Plato-v2.5-ShortThink-Ora`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2.5-ShortThink-Ora-GGUF) (`8.28–11.59 GiB`, `99.4%` `HumanEval`, `98.4%` `MATH-500`) · [`Qwen4-35B-A3B-Plato-v5.6-16GB-IQ2_XXS`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5.5-16GB-UD3.5-IQ2_XXS-GGUF) (`96.9%` tools, NVMe Lazy-PLE) · [`Gemma-4-13B-Plato-v2`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF) (`7.31 GiB`) · **16–24 GB+ GPU:** [`Qwen4-35B-A3B-Plato-v5.6-Heretic-F16`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF) & [`Plato-v5.6-Coding`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF) (`100.0%` `32/32` tools, `290 tok/s` `MTP`) · [`Gemma-4-26B-Plato-v2`](https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF) (`367 tok/s` `MTP`).

<div align="center">
  <img src="./hero_clean.svg" alt="Qwen3.8-27B Plato v1 Coding Hero" width="100%"/>
</div>

---


## Run & Benchmarks

```bash
# Ollama (20–24 GB VRAM :Clean-UD-Q4_K_M  |  16–20 GB :Clean-UD-IQ4_XS  |  16 GB :Clean-UD-Q3_K_XL)
ollama run hf.co/smoothovalrock/Qwen3.8-27B-Plato-v1-Coding-GGUF:Clean-UD-Q4_K_M

# LM Studio CLI
lms get smoothovalrock/Qwen3.8-27B-Plato-v1-Coding-GGUF

# llama.cpp server (clean default; add --lora lora/Qwen3.8-27B-Plato-v1-Heretic-Toggle-LoRA.gguf to toggle uncensored mode)
llama-server -hf smoothovalrock/Qwen3.8-27B-Plato-v1-Coding-GGUF:Clean-UD-Q4_K_M -c 32768 -ngl 999 -fa on --jinja
```

| Baked Standalone GGUF | Polyglot + Parallel `ATEM` Tools (`6`) | Hard Algorithms (`10`) | **Combined Coding (`16`)** | Decode Speed (`RX 7900 XTX`) |
| :--- | :---: | :---: | :---: | :---: |
| Stock `unsloth/Qwen3.8-27B-UD-Q4_K_M` | `5 / 6` (`7,146` tok) | `8 / 10` (`19,591` tok) | `13 / 16` | `43.28` tok/s |
| **`Plato-v1-Coding-UD-Q4_K_M` (Ours)** | **`5 / 6`** (`7,938` tok) | **`8 / 10`** (`19,098` tok) | **`13 / 16`** | **`43.28` tok/s** |
| **Baked Uncensored Sibling ([`Plato-v1-Heretic`](https://huggingface.co/smoothovalrock/Qwen3.8-27B-Plato-v1-Heretic-Uncensored-GGUF))** | **`5 / 6`** | **`8 / 10`** | **`13 / 16`** | **`90.6%` / `100.0%` compliant** |


---

## Root-Level Files Included

| File | Size | Target Hardware / Role |
| :--- | :---: | :--- |
| `Qwen3.8-27B-Plato-v1-Clean-UD-Q4_K_M.gguf` | `15.43 GiB` | 20–24 GB VRAM / 24–32 GB Mac Flagship |
| `Qwen3.8-27B-Plato-v1-Clean-UD-IQ4_XS.gguf` | `13.37 GiB` | 16–20 GB VRAM Balanced Tier |
| `Qwen3.8-27B-Plato-v1-Clean-UD-Q3_K_XL.gguf` | `12.24 GiB` | 16 GB VRAM Long-Context Tier |
| `lora/Qwen3.8-27B-Plato-v1-Heretic-Toggle-LoRA.gguf` | `11.27 MiB` | Optional Rank-2 `--lora` refusal-removal toggle |
| `mmproj-F16.gguf` | `0.86 GiB` | Multimodal Vision Projector (`--mmproj mmproj-F16.gguf`) |

---

Code & harnesses: [Clifford-Swartz/platos-key](https://github.com/Clifford-Swartz/platos-key) · Notes: [Substack](https://smoothovalrock.substack.com) · [X (@SmoothOvalRock)](https://x.com/SmoothOvalRock)
