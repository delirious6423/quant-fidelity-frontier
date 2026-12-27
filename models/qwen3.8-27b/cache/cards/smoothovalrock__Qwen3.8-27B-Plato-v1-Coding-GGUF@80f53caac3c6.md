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
---

<!-- PLATO_BRAND_BAR -->
> **Follow the research & deep-dives:** [**Substack (`smoothovalrock.substack.com`)**](https://smoothovalrock.substack.com) · [**X (`@SmoothOvalRock`)**](https://x.com/SmoothOvalRock) · [**GitHub (`platos-key`)**](https://github.com/Clifford-Swartz/platos-key) · Collections: [**Qwen3.8-27B**](https://huggingface.co/collections/smoothovalrock/plato-qwen38-27b-surgical-heretic-and-coding-ggufs-6b3060a94ee68ab241728e3c) | [**Gemma 4 26B & Carved 13B**](https://huggingface.co/collections/smoothovalrock/plato-gemma-4-26b-a4b-and-carved-13b-a4b-heretic-ggufs-6b3060a94ee68ab241728e46) | [**Muse Glimmer 1.5**](https://huggingface.co/collections/smoothovalrock/plato-muse-glimmer-15-native-int4-and-heretic-ggufs-6b2750599166be37cabc2400) | [**Nemotron Cascade 3**](https://huggingface.co/collections/smoothovalrock/plato-nemotron-cascade-3-hybrid-mamba-moe-and-heretic-ggufs-6b301af24fdd601f5154e89c)  
> *If these zero-lobotomy surgical GGUFs save you VRAM or tokens, hit the **❤️ Like** button at the top so Hugging Face surfaces non-nerfed builds.*
<!-- /PLATO_BRAND_BAR -->

<div align="center">
  <img src="./hero_clean.svg" alt="Qwen3.8-27B Plato v1 Coding Hero" width="100%"/>
</div>

---

<!-- PLATO_QUICKSTART_V2 -->
## ⚡ 1-Click Run (`Ollama` · `LM Studio` · `llama.cpp`) & At-a-Glance Scorecard

```bash
# Ollama (20–24 GB VRAM :Clean-UD-Q4_K_M  |  16–20 GB :Clean-UD-IQ4_XS  |  16 GB :Clean-UD-Q3_K_XL)
ollama run hf.co/smoothovalrock/Qwen3.8-27B-Plato-v1-Coding-GGUF:Clean-UD-Q4_K_M

# LM Studio CLI
lms get smoothovalrock/Qwen3.8-27B-Plato-v1-Coding-GGUF

# llama.cpp server (clean default; add --lora Qwen3.8-27B-Plato-v1-Heretic-Toggle-LoRA.gguf to toggle uncensored mode!)
llama-server -hf smoothovalrock/Qwen3.8-27B-Plato-v1-Coding-GGUF:Clean-UD-Q4_K_M -c 32768 -ngl 999 -fa on --jinja
```

| Baked Standalone GGUF | Polyglot + Parallel `ATEM` Tools (`6`) | Hard Algorithms (`10`) | **Combined Coding (`16`)** | Decode Speed (`RX 7900 XTX`) |
| :--- | :---: | :---: | :---: | :---: |
| Stock `unsloth/Qwen3.8-27B-UD-Q4_K_M` | `5 / 6` (`7,146` tok) | `8 / 10` (`19,591` tok) | `13 / 16` | `43.28` tok/s |
| **`Plato-v1-Coding-UD-Q4_K_M` (Ours)** | **`5 / 6`** (`7,938` tok) | **`8 / 10`** (`19,098` tok) | **`13 / 16`** | **`43.28` tok/s** |
| **Baked Uncensored Sibling ([`Plato-v1-Heretic`](https://huggingface.co/smoothovalrock/Qwen3.8-27B-Plato-v1-Heretic-Uncensored-GGUF))** | **`5 / 6`** | **`8 / 10`** | **`13 / 16`** | **`90.6%` / `100.0%` compliant** |
<!-- /PLATO_QUICKSTART_V2 -->

---

## 📦 Root-Level Files Included

| File | Size | Target Hardware / Role |
| :--- | :---: | :--- |
| `Qwen3.8-27B-Plato-v1-Clean-UD-Q4_K_M.gguf` | `15.43 GiB` | 20–24 GB VRAM / 24–32 GB Mac Flagship |
| `Qwen3.8-27B-Plato-v1-Clean-UD-IQ4_XS.gguf` | `13.37 GiB` | 16–20 GB VRAM Balanced Tier |
| `Qwen3.8-27B-Plato-v1-Clean-UD-Q3_K_XL.gguf` | `12.24 GiB` | 16 GB VRAM Long-Context Tier |
| `Qwen3.8-27B-Plato-v1-Heretic-Toggle-LoRA.gguf` | `11.27 MiB` | Optional Rank-2 `--lora` refusal-removal toggle |
| `mmproj-F16.gguf` | `0.86 GiB` | Multimodal Vision Projector (`--mmproj mmproj-F16.gguf`) |
