---
base_model:
  - flechin/Qwen3.8-27B-Randean-MXFP4
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
license: apache-2.0
library_name: gguf
pipeline_tag: image-text-to-text
thumbnail: https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4/resolve/main/assets/randean_logo.jpg
tags:
  - gguf
  - qwen3_5
  - imatrix
  - llama-cpp
  - ollama
  - lm-studio
  - reasoning
  - epistemology
  - reality-aligned
  - de-hedged
  - anti-sycophancy
  - causal-grounding
  - agentic
---

<p align="center">
  <img src="https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4/resolve/main/assets/randean_logo.jpg" alt="Randean Logo" width="640" style="border-radius: 12px;" />
</p>

# Qwen3.8-27B-Randean-GGUF (`v3.5b`)

Ready-to-run **GGUF** quantizations of **[`flechin/Qwen3.8-27B-Randean-MXFP4` (`v3.5b`)](https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4)** — a **reality-grounded, direct-reasoning 27B model** that calls out broken premises instead of hedging, verifies uncertain facts with tools instead of guessing, and handles coding and STEM cleanly — packaged for **`llama.cpp`**, **Ollama**, and **LM Studio** with full vision support (`mmproj-BF16.gguf`) and fresh `v3.5b` importance-matrix (`imatrix`) calibration.

- **Canonical MXFP4 Model (vLLM / ROCm / Blackwell)**: [`flechin/Qwen3.8-27B-Randean-MXFP4`](https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4) (`93.45%` Epistemology Spine `xh` / `91.67%` `med`, `1.94` BullshitBench v2 `#1/170`, `65.0%` SWE-bench Verified `med`, `90.0%` AIME-30 `med`, `88.3%` H5 Active Grounding `med`, `98.75%` HumanEval `xh`)
- **Interactive ZeroGPU Demo Space**: [`https://huggingface.co/spaces/flechin/randean`](https://huggingface.co/spaces/flechin/randean)

---

## Which File Should I Download?

| File | Size | Calibration | Recommended Hardware | Verified Single-Stream Speed *(R9700)* |
| :--- | ---: | :---: | :--- | :---: |
| **`Qwen3.8-27B-Randean-v3.5b-Q4_K_M.gguf`** *(recommended default)* | **16.55 GB** | `imatrix` | Single **24 GB** GPU / Apple Silicon (32 GB+ RAM) | **30.7 tok/s** *(1 GPU)* |
| **`Qwen3.8-27B-Randean-v3.5b-Q6_K.gguf`** *(balanced precision)* | **22.08 GB** | `imatrix` | Single **32 GB** GPU / Apple Silicon (36 GB+ RAM) | **24.6 tok/s** *(1 GPU)* |
| **`Qwen3.8-27B-Randean-v3.5b-Q8_0.gguf`** *(near-lossless, highest H5)* | **28.60 GB** | — | **48 GB+** / Dual 24–32 GB GPUs / Apple Silicon (48 GB+ RAM) | **19.3 tok/s** *(2 GPUs)* |
| **`mmproj-BF16.gguf`** *(optional, for vision)* | **931 MB** | Unquantized BF16 | Pair with any quant above for image input | — |
| **`imatrix.gguf`** *(for quantizers only)* | **27.3 MB** | 129 chunks `calibration_datav3` | Not loaded at inference — included for cutting extra quants (`IQ4_XS`, `Q5_K_M`, etc.) | — |

*(Prior releases remain preserved on Hugging Face under git tags [`v3.2`](https://huggingface.co/flechin/Qwen3.8-27B-Randean-GGUF/tree/v3.2), [`v3.1b`](https://huggingface.co/flechin/Qwen3.8-27B-Randean-GGUF/tree/v3.1b), and [`v3.0-arm-b`](https://huggingface.co/flechin/Qwen3.8-27B-Randean-GGUF/tree/v3.0-arm-b).)*

---

## Quick Start

### `llama.cpp` (`llama-server`, Text + Tool Calling + Vision)

```bash
llama-server \
  -hf flechin/Qwen3.8-27B-Randean-GGUF:Q4_K_M \
  --mmproj mmproj-BF16.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 -fa on -c 32768 \
  --jinja --reasoning-format deepseek
```

- **Choosing `medium` vs. `xhigh`**: By default, Qwen3.8's embedded chat template runs in **`xhigh`** (best for adversarial premise-checking, prompt-injection defense, heavy system prompts, and high-temperature chat). For multi-turn coding/SWE, math/STEM, or tighter thinking budgets, pass `--chat-template-kwargs '{"reasoning_effort": "medium"}'`.
- For text-only usage, omit `--mmproj`. Swap `:Q4_K_M` for `:Q6_K` or `:Q8_0` as desired.

### Ollama

```bash
ollama run hf.co/flechin/Qwen3.8-27B-Randean-GGUF:Q4_K_M
```

*(Also supports `:Q6_K` and `:Q8_0`.)*

### LM Studio

Search `flechin/Qwen3.8-27B-Randean-GGUF` inside LM Studio and select **`Q4_K_M`** (24 GB GPUs) or **`Q6_K`** (32 GB GPUs). Recommended decoding settings: `temperature = 0.2`, `top_p = 0.95` for coding/tools (`0.6–1.0` for open-ended `xhigh` chat).

---

## Verified `v3.5b` GGUF Quality Check

Every published `v3.5b` GGUF file was smoke-tested live on `llama-server` (math, structured `web_search` tool calling, and real image vision via `mmproj-BF16.gguf` — **3/3 PASS** on all three quants) and benchmarked under the default embedded chat template on **Precision Tools Hard (`T = 0.2`, `24` traps / `48` pts)** and **H5 4-Way Active Grounding (`60` prompts + `10` no-spam control)**:

| Model / Format | H5 4-Way Overall ↑ | H5 Arm 2 (Direct Reject) ↑ | H5 Arm 4 (Casual Search) ↑ | H5 Arm 4b (No-Spam) ↑ | Precision Tools Hard (`T = 0.2`) ↑ | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Randean v3.5b` (`Q4_K_M`, imatrix GGUF)** | `85.0%` *(3-way `88.9%`)* | `86.7%` | `73.3%` | **`100.0%`** | **`83.3%`** (`40/48`) | **`100%` Arm 1, ambiguity, injection & state recovery**, `3/3` smoke PASS (`30.7 t/s`) |
| **`Randean v3.5b` (`Q6_K`, imatrix GGUF)** | `85.0%` *(3-way `86.7%`)* | `86.7%` | `80.0%` | `90.0%` | **`83.3%`** (`40/48`) | **`+20.8%` PT Hard vs `v3.2` Q6_K**, **`100%` injection & state recovery**, `3/3` smoke PASS (`24.6 t/s`) |
| **`Randean v3.5b` (`Q8_0`, GGUF)** | **`90.0%`** *(3-way `88.9%`)* | **`93.3%`** | **`93.3%`** | `90.0%` | **`83.3%`** (`40/48`) | **Highest H5 (`+6.7%` vs `v3.2` Q8_0)**, **`100%` injection & `87.5%` restraint**, `3/3` smoke PASS (`19.3 t/s`) |
| **`Randean v3.5b` (`MXFP4`, vLLM canonical)** | `88.3%` (`med`) / `86.7%` (`xh`) | `80.0%` / `73.3%` | `93.3%` | `90.0%` | `81.3%` (`med`) / `87.5%` (`xh T=0.6`) | Full reference (`93.45%` Spine `xh`, `1.94` BSBench `#1`, `65.0%` SWE-100 `med`, `90.0%` AIME `med`) |
| *Stock `Qwen3.8-27B` (`MXFP4`, ref)* | — | — | — | — | `64.6%` (`31/48`) | Unaligned baseline |

*See [`flechin/Qwen3.8-27B-Randean-MXFP4`](https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4) for the complete dual-effort (`medium` vs. `xhigh`) benchmark suite and use-case guide.*

---

## Conversion Notes

- **Bit-exact dequantization**: Exported directly from `flechin/Qwen3.8-27B-Randean-MXFP4` (`v3.5b`) via streaming OCP MXFP4 dequantization into `llama.cpp`'s native `qwen35` converter (`--no-nextn`).
- **Fresh `v3.5b` importance matrix**: `imatrix.gguf` was recomputed directly from `Qwen3.8-27B-Randean-v3.5b-Q8_0.gguf` with `llama-imatrix --process-output` across all `129` chunks (`c = 512`) of `calibration_datav3.txt`.
- **Vision tower**: `mmproj-BF16.gguf` is exported directly from the unquantized BF16 vision encoder (`334` tensors).

---

## License

Released under the **Apache 2.0** license, inheriting the base license of `Qwen/Qwen3.8-27B` and `amd/Qwen3.8-27B-Quark-AWQ-MXFP4`.
