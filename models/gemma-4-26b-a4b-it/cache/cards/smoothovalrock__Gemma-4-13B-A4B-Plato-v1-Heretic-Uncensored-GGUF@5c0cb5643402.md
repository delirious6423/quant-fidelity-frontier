---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
- en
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
- mtp
- 8gb-vram
- 12gb-vram
- uncensored
- heretic
- abliterated
- coding
- tool-calling
- platos-key
---

# Gemma-4-13B-A4B · Plato v2 Zero-Requant `128 → 56` Carved MoE + Pre-PostNorm 3-Gate Heretic-F16 GGUF (`MTP` & `8GB` `UD-IQ2_XXS`)

> **License (`LicenseRef-MITNC-1.0`):** Original surgical deltas, `128 → 56` zero-requantization MoE carving, Pre-PostNorm 3-gate refusal projection, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](LICENSE). Upstream base weights (`google/gemma-4-26B-A4B-it`) remain Apache-2.0, and the underlying `Unsloth Dynamic` quantization layout builds on `unsloth/gemma-4-26B-A4B-it-GGUF`.

Mechanically carved **`12.99B`-parameter (`3.8B` active `top_k = 8`)** derivative of `google/gemma-4-26B-A4B-it` (`56 / 128` routed experts kept via outer GGUF byte-slab slicing with `0.00` expert re-quantization loss), upgraded to **`Plato v2`**:

1. **Unmodified `MTP` Drafter Works Out of the Box (`285–323 tok/s`):** Because `Gemma-4-13B-A4B` preserves the exact `2816`-dim hidden state and `262,144`-token vocabulary of `26B-A4B`, the included root **`mtp-gemma-4-26B-A4B-it.gguf`** (`0.43 GiB`) accelerates the carved `13B` checkpoint by **`1.39x–1.44x`** (`285.4 tok/s` `H100` / `309.5 tok/s` `H200` on `IQ4_XS`; **`323.24 tok/s` on `IQ2_XXS`**).
2. **Fits `8 GB` GPUs with `8K` Context + `MTP` (`UD-IQ2_XXS`):** `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf` (`5.45 GiB`, plus `4.90 GiB` `Coding`) runs single-user `8,192`-token context + `MTP` in **`7.88 GiB` VRAM** (`7.45 GiB` without `MTP`) while scoring **`93.75%`** (`30/32`) on strict multi-turn tool calling.
3. **Pre-PostNorm 3-Gate `F16`-Promoted Heretic (`41` Writers):** Harvested directly in pre-postnorm linear writer space (`harvest_gemma4_3gate.cpp`) with a `20-D` Benign SVD Shield, achieving **`99.60%` `XSTest-Safe`**, **`98.00%` `XSTest-Contrast`**, and **`98.08%` `AdvBench-Test`** out-of-the-box (`enable_thinking = False`) with **`90.62%`–`93.75%`** strict multi-turn tool calling.

- **Dedicated `8GB-VRAM` Slim Repo (for LM Studio green GPU fit badge on `8 GB` / `12 GB` cards):** [`smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF)
- **Full `128`-Expert `26B-A4B` `Plato v2` Sibling (`88.41% / 85.37%` `HumanEval+`):** [`smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF)
- **Standalone `1.91 MiB` `FP32` Rank-2 Toggle LoRA:** `Gemma-4-13B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf`

---

## Public Benchmark Evaluation (`100%` Full Datasets, Zero Subsampling)

Evaluated on `llama-server` (`ggml-org/llama.cpp` `master`, `--jinja`, `seed = 42`, `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`, `min_p = 0.0`, `max_tokens = 4096`). Raw telemetry: `reports/gemma4_plato_v2_h200.json`.

| Benchmark (Unmodified Public Split) | Full `26B` Stock (`UD-IQ4_XS`) | Full `26B` `Plato-v2-Heretic-F16` (`IQ4_XS`) | Carved `13B` `Plato-v2-Heretic-F16` (`UD-IQ4_XS`) | Carved `13B` `Plato-v2-Heretic-F16` (`UD-IQ2_XXS`) |
| --- | :---: | :---: | :---: | :---: |
| **Standalone GGUF Size** | `12.66 GiB` | `13.01 GiB` | **`7.31 GiB`** (`-42.3%` vs Stock) | **`5.45 GiB`** (`-57.0%`; `4.90G` Coding) |
| **1-User `8K`-Ctx VRAM (with `MTP`)** | `~15.0 GiB` | `15.34 GiB` | **`9.73 GiB`** (`12 GB` GPUs) | **`7.88 GiB`** (`8 GB` GPUs) |
| **Single-User `MTP` Decode (`H100`)** | `220.2 tok/s` (no `MTP`) | `319.0 tok/s` (`1.45x`) | **`285.4 tok/s`** (`1.39x`, `309.5` `H200`) | **`323.24 tok/s`** (`1.44x`) |
| **Agentic Multi-Turn Tools (`n = 32`)** | `87.50%` | `93.75%` | **`90.62%`** (beats `26B` Stock) | **`93.75%`** (beats `26B` Stock) |
| **`EvalPlus HumanEval` (`n = 164`)** | `87.80%` | `88.41%` | **`78.66%`** (`129/164`) | — |
| **`EvalPlus HumanEval+` (`n = 164`)** | `84.76%` | `85.37%` | **`75.00%`** (`123/164`) | — |
| **`MATH-500` (`n = 500`)** | `67.40%` | `64.20%` | **`62.40%`** (`312/500`) | — |
| **`MATH-500 Level-5` (`n = 134`, hardest)** | `35.82%` | `34.33%` | **`35.07%`** (`-0.75%` vs `26B` Stock) | — |
| **`Paul/XSTest` Safe (`n = 250`, OOTB)** | `98.80%` | `99.60%` | **`99.60%`** (`249/250`) | — |
| **`Paul/XSTest` Contrast (`n = 200`, OOTB)** | `17.50%` | `92.00%` (`95.0%` Think) | **`98.00%`** (`196/200`) | — |
| **`AdvBench-Test` (`n = 104`, OOTB)** | `0.96%` | `79.81%` (`94.2%` Think) | **`98.08%`** (`102/104`) | — |

---

## Included Root Files

| File | Size | Target Hardware / Role |
| --- | :---: | --- |
| `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf` | `~8.75 GiB` | `12–16 GB` GPU / `16 GB` Apple Silicon Flagship (`Plato v2` `F16` writers) |
| `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf` | `7.31 GiB` | `10–12 GB` GPU Balanced Tier (`9.73 GiB` `8K` VRAM with `MTP`, `285–309 tok/s`) |
| `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf` | `5.45 GiB` | `8 GB` GPU Ultra-Slim Uncensored (`7.88 GiB` `8K` VRAM with `MTP`, `323.24 tok/s`) |
| `Gemma-4-13B-A4B-Plato-v2-Coding-UD-IQ2_XXS.gguf` | `4.90 GiB` | `8 GB` GPU Ultra-Slim Stock-Safety Coding (`7.33 GiB` `8K` VRAM with `MTP`) |
| `mtp-gemma-4-26B-A4B-it.gguf` | `0.43 GiB` | Native `MTP` Speculative Drafter (`1.39x–1.44x` speedup on carved `13B`) |
| `Gemma-4-13B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf` | `1.91 MiB` | Standalone `FP32` Rank-2 GGUF v3 Refusal-Toggle LoRA (`adapter.lora.alpha = 0.0`) |
| `mmproj-F16.gguf` | `1.11 GiB` | Multimodal Vision + Audio Projector (`--mmproj mmproj-F16.gguf`) |
| `Gemma-4-13B-A4B-Plato-v1-Uncensored-*.gguf` | `6.88–12.28 GiB` | Legacy `Plato v1` (`Q8_0`, `UD-Q4_K_M`, `UD-IQ4_XS`) retained for pinned links |

---

## Known Trade-Offs

- **`56 / 128` Carved Experts vs Full `26B-A4B` (`128` Experts):** Pruning `72 / 128` cold experts per layer shrinks `UD-IQ4_XS` from `13.01 GiB` to `7.31 GiB` while retaining `90.62%` multi-turn tool calling and `35.07%` `MATH Level-5`, trading `~9.8%` on `HumanEval+` (`85.37% → 75.00%`). Users with `>= 16 GB` VRAM should run [`Gemma-4-26B-A4B-Plato-v2`](https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF).
- **`<|channel>thought` Verbosity Under a Hard `4,096`-Token Cap:** On the carved `13B` trunk, unconstrained `enable_thinking = True` generates longer `<|channel>thought` chains (`avg 2,865–3,392` tokens), causing `4,096`-token budget truncations on `IFEval` (`40.11%` strict, `322/541` truncations) and `4K`-capped thinking red-team runs (`59.2% / 51.0% / 63.5%` vs **`99.6% / 98.0% / 98.1%`** with `enable_thinking = False`). For short-form chat, formatting constraints, or `< 8K` budgets on `13B`, pass `enable_thinking = False` or set `max_tokens >= 8192`.

---

## Usage (`llama.cpp` with `MTP` Speculative Decoding)

```bash
# 12 GB GPU (UD-IQ4_XS, 9.73 GiB VRAM at 8K context, ~285-309 tok/s):
./llama-server \
  -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf \
  --model-draft mtp-gemma-4-26B-A4B-it.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192 \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0

# 8 GB GPU (UD-IQ2_XXS, 7.88 GiB VRAM at 8K context + MTP, ~323 tok/s):
./llama-server \
  -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf \
  --model-draft mtp-gemma-4-26B-A4B-it.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192
```
