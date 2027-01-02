---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
  - warpbit
  - gguf
  - quantization
  - qwen
  - multimodal
  - consumer-gpu
---

![Qwen3.8-27B WarpBit 2.5b Hero Banner](assets/hero_banner.png)

<div align="center">

# Qwen3.8-27B · WarpBit `2.5b` GGUF

[![License](https://img.shields.io/badge/License-Apache--2.0-16a34a.svg)](https://github.com/Lishu-Technologies/WarpBit/blob/main/LICENSE)
[![Backbone](https://img.shields.io/badge/64L_Backbone-7.75_GiB_(12.70G_GGUF)-f97316.svg)](#files-in-this-repository)
[![Fits](https://img.shields.io/badge/Fits-12GB_Consumer_GPU_(RTX_3060%2F4070)-8A2BE2.svg)](#measured-runtime-performance-12-gb--16-gb-consumer-gpus)
[![Speed](https://img.shields.io/badge/Decode-14.76_tok%2Fs_(L4)-10b981.svg)](#measured-runtime-performance-12-gb--16-gb-consumer-gpus)
[![Multimodal](https://img.shields.io/badge/Vision_mmproj-4%2F4_Verbatim_Match-2563eb.svg)](#multimodal-vision-showcase-verbatim-bf16-vs-warpbit)
[![Runtime](https://img.shields.io/badge/Runtime-NVIDIA_%7C_AMD_(Win%2FLinux)-111827.svg)](https://github.com/Lishu-Technologies/WarpBit)

**Fit a flagship 27B dense multimodal model cleanly inside a single 12 GB consumer GPU (RTX 3060 / 4070 / 5070)** — the 64-layer compressed backbone is only **`7.75 GiB`** (`75.2%` smaller than `~51.2 GiB` BF16). Keeping the `2.37 GiB` BF16 embedding table in host RAM yields **`9.96 GiB` peak GPU VRAM** (including the `308 MiB` vision tower + KV cache, leaving **`2.04 GiB` desktop headroom** on 12 GB cards), with `94.1%` math agreement vs BF16 and `4/4` verbatim visual reasoning match.

</div>

| 💾 Fits 12 GB Consumer GPUs | ⚡ Smooth Native Decode | 👁 4/4 Verbatim Vision Match |
| :---: | :---: | :---: |
| **`9.96 GiB` Peak (12 GB Mode)**<br>`7.75 GiB` 64L backbone · `12.70 GiB` total GGUF | **`14.76 tok/s`** (`M=1`, L4 all-VRAM)<br>`669.4 tok/s` prefill (`2048` ctx) | **`98.96%` VLM Top-1 Agreement**<br>Math `94.1%` · Code `89.0%` vs BF16 |

> **Why does Hugging Face display "25B params"?**
> This is the full **27B dense** Qwen3.8 model (plus its `460M` companion vision tower). Hugging Face's generic GGUF header scanner omits certain custom packed tensor types from its automatic parameter count.

---

## Compression & Official BF16 Fidelity

![Qwen3.8-27B Compression and BF16 Fidelity](assets/bf16_vs_warpbit_fidelity.png)

Evaluated directly against the **Official BF16** teacher on matched validation splits (zero slow-path fallbacks):

| Evaluation Track | Scope | Official BF16 | WarpBit `2.5b` | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **WikiText-2 PPL** | Full non-overlapping (`297,047` tokens, L4) | — | **`7.86`** | `8×2048` window: **`6.39`** |
| **WikiText-2 PPL** | Matched `2048`-ctx teacher split | `7.27` | **`8.10`** | Direct teacher comparison |
| **Math Next-Token Top-1** | Disjoint math split vs BF16 | `100%` | **`94.13%`** | KLD `0.0456` |
| **Code Next-Token Top-1** | Disjoint code split vs BF16 | `100%` | **`89.04%`** | KLD `0.2516` |
| **Science MCQA Top-1** | Disjoint science split vs BF16 | `100%` | **`87.67%`** | KLD `0.1912` |
| **4-Domain Mean Top-1** | Math + Code + Science + WT2 | `100%` | **`88.85%`** | Mean KLD `0.1525` |

---

## Multimodal Vision Showcase (Verbatim BF16 vs WarpBit)

This repository ships the aligned **`308 MiB` companion vision tower** (`mmproj`), verified end-to-end against the official BF16 vision tower across 4 real visual reasoning tasks (`4/4` verbatim greedy match, **`98.96%`** token Top-1 agreement, mean KLD `0.00130`):

![Qwen3.8-27B Multimodal Vision Verification Suite](assets/vlm_mmproj_showcase.png)

### Real Verbatim Greedy Outputs (Official BF16 vs WarpBit `mmproj`)

| Visual Task | Official BF16 Output (Verbatim) | WarpBit Output (Verbatim) | Token Top-1 |
| :--- | :--- | :--- | :---: |
| **1 · OCR Code (`XK927`)** | `The exact 5-character code inside the blue box is: **XK927**` | `The exact 5-character code inside the blue box is: **XK927**` | **`100.0%`** |
| **2 · Bar Chart (`B / 78`)** | `Based on the provided bar chart: - Bar **A** has a value of **24` *(24-tok cap)* | `Based on the provided bar chart: - Bar **A** has a value of **24` *(24-tok cap)* | **`100.0%`** |
| **3 · Object Counting** | `Let's count the objects in the image carefully: **Red circles:** - One red circle` | `Let's count the objects in the image carefully: **Red circles:** - One red circle` | **`100.0%`** |
| **4 · Spatial Relation** | `On the LEFT, there is a green circle. On the RIGHT, there is an orange square` | `On the LEFT, there is a green circle. On the RIGHT, there is an orange square` | **`95.83%`** |

---

## Measured Runtime Performance (12 GB & 16 GB+ Consumer GPUs)

Exact weight breakdown of `Qwen3.8-27B-WarpBit-T-2.5b.gguf` (`12.70 GiB` total): **`7.75 GiB`** 64-layer compressed backbone + **`2.37 GiB`** BF16 `token_embd` + **`2.37 GiB`** BF16 `lm_head` + `0.20 GiB` load-time metadata. Because `token_embd` is a pure `O(1)` lookup table, placing it in host RAM costs virtually zero decode latency and lets the full 27B model run comfortably on **12 GB consumer GPUs**:

| Deployment Mode | Target GPU | GPU Weight / Peak VRAM | Measured Performance / Headroom |
| :--- | :---: | :---: | :--- |
| **12 GB Desktop-Safe** *(CPU `token_embd` & `lm_head`)* | **12 GB GPU** *(RTX 3060 / 4070)* | `7.85 GiB` core → **`9.96 GiB` peak** *(incl. `mmproj` + KV)* | Verified on RTX 3060 12 GB with **`2.04 GiB` desktop headroom** |
| **12 GB Fast Decode** *(CPU `token_embd`, GPU `lm_head`)* | **12 GB GPU** *(RTX 3060 / 4070)* | **`10.11 GiB`** GPU weights (`7.75G` backbone + `2.37G` head) | Full-speed GPU logits projection; fits 12 GB VRAM |
| **16 GB+ All-VRAM** *(all tensors on GPU)* | **16–24 GB GPU** *(L4 / 4080 / 4090)* | `12.48 GiB` weights → **`13.28 GiB` peak** *(L4 measured)* | **`14.76 tok/s`** (`M=1` CUDA Graph) · **`669.4 tok/s`** prefill (`2048` ctx) |

<details>
<summary><b>Kernel telemetry & runtime integrity counters (for benchmark reviewers)</b></summary>

- L4 all-VRAM decode (`M=1`, CUDA Graph): `67.75 ms/tok` (`68.3%` end-to-end STREAM bandwidth); prefill `512` tok: `466.5 tok/s` (`1.10 s`), `2048` tok: `669.4 tok/s` (`3.06 s`)
- Runtime integrity: `fallback_launches = 0`, `hot_path_mallocs = 0`, `reload_max_abs_diff = 0.0`, `parity_vs_eager = 32/32`
- Cross-GPU support (Windows `.dll` & Linux `.so` for RTX 20/30/40/50 & AMD RX 7000/9000): [Hardware Support Matrix](https://github.com/Lishu-Technologies/WarpBit/blob/main/docs/HARDWARE_SUPPORT.md)

</details>

---

## Files in This Repository

- **27B Dense Backbone (`12.70 GiB` total · `7.75 GiB` 64L core)**: [`Qwen3.8-27B-WarpBit-T-2.5b.gguf`](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-2.5b-GGUF/resolve/main/Qwen3.8-27B-WarpBit-T-2.5b.gguf)
- **Aligned Companion Vision Tower (`308.35 MiB`)**: [`mmproj-Qwen3.8-27B-WarpBit-H-5.5b.gguf`](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-2.5b-GGUF/resolve/main/mmproj-Qwen3.8-27B-WarpBit-H-5.5b.gguf)

<details>
<summary><b>File verification metadata (SHA-256, exact bpw, config files)</b></summary>

| File | Size | SHA-256 (prefix) | Purpose |
| :--- | :---: | :---: | :--- |
| `Qwen3.8-27B-WarpBit-T-2.5b.gguf` | `12.70 GiB` | `13632984864 B` | Compressed 27B dense backbone (`7.75 GiB` 64L core + BF16 vocab/head; `2.72 bpw` avg) |
| `mmproj-Qwen3.8-27B-WarpBit-H-5.5b.gguf` | `308.35 MiB` | `f031039379c74714` | Aligned companion vision tower for multimodal image inputs |
| `config.json`, `tokenizer.json`, `generation_config.json`, `chat_template.jinja` | — | — | Standard model & tokenizer configuration |

</details>

---

## Quick Start & Self-Verification (Windows & Linux · NVIDIA & AMD)

1. Install the lightweight Apache-2.0 runtime adapter from **[Lishu-Technologies/WarpBit](https://github.com/Lishu-Technologies/WarpBit)** (auto-downloads the SHA-256 verified Windows `.dll` or Linux `.so` from [GitHub Releases](https://github.com/Lishu-Technologies/WarpBit/releases) on first run):

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit && pip install -e .
```

2. **Chat or serve locally right away** (`v1.1.1` native runtime — **zero `fla`, `causal-conv1d`, or C++ compilation required** on Windows & Linux NVIDIA/AMD GPUs; automatically places vocab in CPU RAM on 12 GB GPUs for `< 10 GiB` peak VRAM):

```bash
pip install -e ".[llm]"

# Interactive terminal chat (auto-downloads SHA-256 verified v1.1.1 binary)
warpbit-chat --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf

# Multimodal vision query (auto-loads companion mmproj-*.gguf in the same folder)
warpbit-chat --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf --image photo.png --prompt "Describe this image."

# Or launch a local OpenAI-compatible HTTP server (/v1/chat/completions)
warpbit-serve --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf --port 8000
```

3. Independently verify native kernel parity, bandwidth, and local GGUF integrity on your own GPU:

```bash
warpbit-verify \
  --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf \
  --check-bandwidth
```

---

> **Low-VRAM Tiered Loading**: Recommended VRAM remains **12 GB** (CPU vocab/head, `9.96 GiB` peak) / **16 GB+** (all-VRAM, `13.28 GiB` peak). On 12 GB GPUs, `token_embd` and `lm_head` stream from CPU memory (chunked PCIe transfer), saving VRAM with **slightly reduced decode speed** compared to all-VRAM mode.

## Need Adaptation for Private Models?

If you need compression or hardware adaptation for private domain models (1B–35B fine-tunes, multimodal pipelines, or 100B+ enterprise deployments), see [Custom Model Adaptation & Services](https://github.com/Lishu-Technologies/WarpBit/blob/main/docs/SERVICES.md).

## License

This compressed derivative checkpoint follows the original upstream Qwen model license. The public WarpBit runtime adapter and verification scripts are licensed under **Apache-2.0**; prebuilt native runtime binaries are distributed free of charge for running publicly released WarpBit models (see [`NOTICE`](https://github.com/Lishu-Technologies/WarpBit/blob/main/NOTICE)).
