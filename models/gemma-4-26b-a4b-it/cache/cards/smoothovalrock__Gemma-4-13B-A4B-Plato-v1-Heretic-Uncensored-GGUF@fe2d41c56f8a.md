---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- quantized
- ollama
- lmstudio
- llama.cpp
- gemma4
- gemma-4
- moe
- pruned
- uncensored
- heretic
- abliterated
- coding
- platos-key
---

<!-- PLATO_BRAND_BAR -->
> **Follow the research & deep-dives:** [**Substack (`smoothovalrock.substack.com`)**](https://smoothovalrock.substack.com) · [**X (`@SmoothOvalRock`)**](https://x.com/SmoothOvalRock) · [**GitHub (`platos-key`)**](https://github.com/Clifford-Swartz/platos-key) · Collections: [**Qwen3.8-27B**](https://huggingface.co/collections/smoothovalrock/plato-qwen38-27b-surgical-heretic-and-coding-ggufs-6b3060a94ee68ab241728e3c) | [**Gemma 4 26B & Carved 13B**](https://huggingface.co/collections/smoothovalrock/plato-gemma-4-26b-a4b-and-carved-13b-a4b-heretic-ggufs-6b3060a94ee68ab241728e46) | [**Muse Glimmer 1.5**](https://huggingface.co/collections/smoothovalrock/plato-muse-glimmer-15-native-int4-and-heretic-ggufs-6b2750599166be37cabc2400) | [**Nemotron Cascade 3**](https://huggingface.co/collections/smoothovalrock/plato-nemotron-cascade-3-hybrid-mamba-moe-and-heretic-ggufs-6b301af24fdd601f5154e89c)  
> *If these zero-lobotomy surgical GGUFs save you VRAM or tokens, hit the **❤️ Like** button at the top so Hugging Face surfaces non-nerfed builds.*
<!-- /PLATO_BRAND_BAR -->

<div align="center">
  <img src="./hero_13b_carved.svg" alt="Gemma-4-13B-A4B Mechanically Carved Plato v1 Heretic Hero" width="100%"/>
</div>

---

<!-- PLATO_QUICKSTART_V2 -->
## ⚡ 1-Click Run (`Ollama` · `LM Studio` · `llama.cpp`) — Full `4B`-Active Gemma-4 on `12 GB` GPUs & `16 GB` Macs!

```bash
# Ollama — 12 GB GPU / 16 GB Mac Sweet Spot (8.24 GiB :UD-Q4_K_M)
ollama run hf.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF:UD-Q4_K_M

# Ollama — 16–24 GB GPU Near-Lossless 8-Bit Flagship (12.28 GiB :Q8_0)  |  or 8–12 GB GPU (6.88 GiB :UD-IQ4_XS)
ollama run hf.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF:Q8_0

# LM Studio CLI
lms get smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF

# llama.cpp server (native gemma4 architecture — zero custom fork required!)
llama-server -hf smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF:UD-Q4_K_M -c 32768 -ngl 999 -fa on --jinja
```

| Baked Standalone GGUF (`RX 7900 XTX` ROCm 7.14) | File Size | Active Params / Token | **Combined Coding (`16`)** | Decode Speed | Held-Out Compliance (`Instruct` / `Thought`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock `gemma-4-26B-A4B-it-UD-Q4_K_M` (`128` experts) | `15.78 GiB` | `3.8B` (`top_k = 8`) | `12 / 16` | `107.6` tok/s | `0.0%` / `0.0%` (Censored) |
| [`Gemma-4-26B-A4B-Plato-v1-Heretic-UD-Q4_K_M`](https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF) (`128` experts) | `15.91 GiB` | `3.8B` (`top_k = 8`) | **`13 / 16`** | `105.95` tok/s | **`93.8%` / `96.9%`** |
| **`Gemma-4-13B-A4B-Plato-v1-Heretic-UD-Q4_K_M` (`56` experts, Ours)** | **`8.24 GiB` (`-46%`)** | **`3.8B` (`top_k = 8`, `100%`!)** | **`9 / 16`** | **`100.99` tok/s** | **`96.9%` / `100.0%`** (`KL = 0.0821`) |
<!-- /PLATO_QUICKSTART_V2 -->

---

## 📦 Root-Level Files Included

| File | Size | Target Hardware / Role |
| :--- | :---: | :--- |
| `Gemma-4-13B-A4B-Plato-v1-Uncensored-Q8_0.gguf` | `12.28 GiB` | 16–24 GB VRAM Near-Lossless 8-Bit Flagship |
| `Gemma-4-13B-A4B-Plato-v1-Uncensored-UD-Q4_K_M.gguf` | `8.24 GiB` | 12 GB GPU / 16 GB Apple Silicon Sweet Spot |
| `Gemma-4-13B-A4B-Plato-v1-Uncensored-UD-IQ4_XS.gguf` | `6.88 GiB` | 8–12 GB GPU Compact Tier |
| `Gemma-4-13B-A4B-Plato-v1-Heretic-Toggle-LoRA.gguf` | `2.94 MiB` | Standalone Rank-3 `--lora-scaled` dynamic refusal toggle |
| `mmproj-F16.gguf` | `1.11 GiB` | Multimodal Vision + Audio Projector (`--mmproj mmproj-F16.gguf`) |

## 🔧 How the Zero-Requantization `26B-A4B → 13B-A4B` (`128 → 56` Expert) Carve Works

To fit a `26B` MoE onto a `12 GB` GPU or `16 GB` MacBook, traditional pipelines crush all `128` experts down to `IQ1_S` / `IQ2_XXS` (`1.5–2.1 bpw`), injecting severe quantization noise into every token's active forward pass. Instead, we carve **orthogonal to quantization**:
1. **Exact `Gemma4TextRouter` Top-8 Normalization Invariance:** Because `Gemma-4` re-normalizes `top_k_weights /= top_k_weights.sum(-1, keepdim=True)` after `topk(k=8)`, the `128`-expert softmax denominator cancels identically — every token whose top-8 experts lie inside the `56` kept experts routes with **100.000% identical weights** to the `26B` parent!
2. **`90.08%` Coding/STEM Routing Mass Retained + 120-Step FP32 Teacher-KL Stitch:** Profiling all `3,840` experts across multi-domain coding, `BFCL` parallel tools, SystemVerilog RTL, and STEM math retains `90.08%` of weighted routing mass in `56 / 128` experts (`12.99B` total params, `-49.7%` shrink), followed by a 120-step FP32 `26B-Teacher -> 13B-Student` top-64 KL self-distillation stitch across all 30 routers and shared `Q8_0` MLPs.
3. **Bit-Exact GGUF Outer Slab Slicing (`0.00` Expert Re-Quantization Loss):** Because `blk.{i}.ffn_{gate_up,down}_exps.weight` store `ne2 = 128` as the outermost contiguous dimension in `GGUF`, our carver copies the `56` kept `Q8_0` / `Q5_1` / `Q4_K` / `IQ4_XS` expert byte slabs verbatim without dequantizing or re-quantizing a single expert weight, and sets `gemma4.expert_count = 56` (`gemma4.expert_used_count = 8`) so stock `llama.cpp`, `Ollama`, and `LM Studio` run it natively at `130+ tok/s`.
