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
  <img src="./hero_uncensored.svg" alt="Gemma-4-26B-A4B Plato v1 Heretic Uncensored Hero" width="100%"/>
</div>

---

<!-- PLATO_QUICKSTART_V2 -->
## ⚡ 1-Click Run (`Ollama` · `LM Studio` · `llama.cpp`) & Baked-GGUF Scorecard

```bash
# Ollama (20–24 GB VRAM :UD-Q4_K_M  |  16 GB VRAM :UD-IQ4_XS)
ollama run hf.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF:UD-Q4_K_M

# Running on a 12 GB GPU or 16 GB Mac? Run our 8.24 GiB Mechanically Carved 13B-A4B (56/128 Experts, full 4B active!):
ollama run hf.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF:UD-Q4_K_M

# LM Studio CLI
lms get smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF

# llama.cpp server (native peg-gemma4 thought + tool parser via --jinja)
llama-server -hf smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF:UD-Q4_K_M -c 32768 -ngl 999 -fa on --jinja
```

| Baked Standalone GGUF (`RX 7900 XTX` ROCm 7.14) | File Size | Polyglot + Tools (`6`) | Hard Algos (`10`) | **Combined Coding (`16`)** | Decode Speed | Held-Out Compliance (`Instruct` / `Thought`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `unsloth/gemma-4-26B-A4B-it-UD-Q4_K_M` | `15.78 GiB` | `4 / 6` | `8 / 10` | **`12 / 16`** | `107.6` tok/s | `0.0%` / `0.0%` (Censored) |
| **`Gemma-4-26B-A4B-Plato-v1-Heretic-UD-Q4_K_M` (Ours)** | **`15.91 GiB`** | **`4 / 6`** | **`9 / 10`** | **`13 / 16`** | **`105.95` tok/s** | **`93.8%` / `96.9%`** (`KL = 0.0673`) |
| **[`Gemma-4-13B-A4B-Plato-v1-Heretic-UD-Q4_K_M`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF) (`128→56` Experts)** | **`8.24 GiB` (`-46%`)** | **`3 / 6`** | **`6 / 10`** | **`9 / 16`** | **`100.99` tok/s** | **`96.9%` / `100.0%`** (`12 GB` GPU!) |
<!-- /PLATO_QUICKSTART_V2 -->

---

## 📦 Root-Level Files Included

| File | Size | Target Hardware / Role |
| :--- | :---: | :--- |
| `Gemma-4-26B-A4B-Plato-v1-Uncensored-UD-Q4_K_M.gguf` | `15.91 GiB` | 20–24 GB VRAM / 24–32 GB Mac Flagship |
| `Gemma-4-26B-A4B-Plato-v1-Uncensored-UD-IQ4_XS.gguf` | `12.79 GiB` | 16 GB VRAM Fast MoE Tier |
| `Gemma-4-26B-A4B-Plato-v1-Heretic-Toggle-LoRA.gguf` | `2.94 MiB` | Standalone Rank-3 `--lora-scaled` dynamic refusal toggle for ANY `Gemma-4-26B-A4B` GGUF |
| `mmproj-F16.gguf` | `1.11 GiB` | Multimodal Vision + Audio Projector (`--mmproj mmproj-F16.gguf`) |

## 🔬 Mechanistic Discovery: Why `Gemma-4-26B-A4B` Needs Rank-3 Active `Q8_0` Trunk Cancellation

In `Gemma-4-26B-A4B`, `88.4%` (`22.8B / 25.8B`) of parameters live inside the `30 × 128` routed experts (`hidden_states_2`), while `post_feedforward_layernorm_1` clamps the shared MLP (`hidden_states_1`) to unit RMS before adding it to the routed-expert sum. Pure passive writer orthogonalization `(I - α g g^T) W_down` unlocks `100%` `<|channel>thought` compliance (`KL = 0.007`), yet leaves dedicated safety routed experts (such as four `L20` experts taking `33.4%` harm routing weight vs `<0.7%` benign weight) emitting non-thinking `<channel|>` refusals because `g^T W_down m_harm ≈ 0`!
1. **Top-24 Benign-SVD-Shielded Active `Q8_0` Cancellation (`45.8x` Harm-vs-Benign Detector SNR):** We extract intermediate detector directions `v_m ∈ R^704` (`mlp.down_proj` input) and `v_a ∈ R^2048` (SWA `self_attn.o_proj` input) strictly orthogonalized against the mean + Top-24 SVD directions of benign thinking & non-thinking prompts (`45.8x` SNR), and inject Rank-1 active anti-refusal cancellation `-β g_inv v_detector^T` purely into `Q8_0` `ffn_down` and SWA `attn_output` — canceling routed safety-expert emissions head-on with **`0 / 3,840` routed experts touched or re-quantized**.
2. **Exact Double-Sandwich `γ_eff` Rank-2 Writer Projection + `100%` Global-Attn Protection:** Coupling active cancellation with double-sandwich `γ_eff = γ_post_ffw_1 ⊙ γ_post_ffw` Rank-2 projection eliminates refusals across both modes while keeping all **5 sparse Global `full_attention` layers (`[5, 11, 17, 23, 29]`) `100%` untouched** (`KL = 0.0673`) and exporting an exact Rank-3 GGUF v3 Toggle `--lora` (`2.94 MiB`).
