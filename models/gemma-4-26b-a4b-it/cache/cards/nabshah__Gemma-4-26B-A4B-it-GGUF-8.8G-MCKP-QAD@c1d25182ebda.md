---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
quantized_by: nabshah
license: gemma
library_name: gguf
pipeline_tag: text-generation
language:
  - en
tags:
  - gemma4
  - gemma
  - moe
  - gguf
  - llama-cpp
  - quantized
  - iq2_xxs
  - iq4_nl
  - mckp
  - qad
  - scale-qad
  - imatrix
  - reasoning
  - math
  - aime-2026
  - apple-silicon
  - 16gb-ram
model-index:
  - name: Gemma-4-26B-A4B-it-GGUF-8.8G-MCKP-QAD
    results:
      - task:
          type: text-generation
          name: Competition Math (AIME 2026)
        dataset:
          type: MathArena/aime_2026
          name: MathArena AIME 2026
          split: train
        metrics:
          - type: accuracy
            value: 76.67
            name: AIME 2026 Pass@1 (23/30)
            verified: false
      - task:
          type: text-generation
          name: Quantization Fidelity (4-Domain Exact 512-ctx KLD)
        dataset:
          type: custom
          name: 4-Domain Exact 512-ctx KLD (Math CoT / Code MBPP / Tool JSON / WikiText-2)
        metrics:
          - type: kld
            value: 0.69154
            name: Math CoT Exact KLD
            verified: false
          - type: accuracy
            value: 78.89
            name: Math CoT Top-1 Token Agreement (%)
            verified: false
          - type: kld
            value: 0.88921
            name: Code MBPP Exact KLD
            verified: false
          - type: kld
            value: 0.92105
            name: Tool JSON Exact KLD
            verified: false
---

# Gemma-4-26B-A4B-it — 8.81 GiB (`9.46 GB`) MCKP + 3D MoE Scale-QAD GGUF

An ultra-compact, **3.00 bpw (`8.81 GiB` / `9.46 GB`)** GGUF quantization of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (30-layer, 128-expert MoE, **4B active parameters**), engineered specifically to run fast on **16 GB Apple Silicon Macs** and **12 GB GPUs** with room left for KV cache.

Built using our 3-stage precision-recovery stack:
1. **True End-to-End 4-Domain KLD MCKP Allocation** — Swept E2E full-vocab KL divergence across Math, Code, Tool-Calling, and Prose for all 30 layers, then solved a Multiple-Choice Knapsack Problem (MCKP) under an `8.85 GiB` budget:
   - All 30 MoE `ffn_down_exps` output projections: **`IQ4_NL` (`4.50 bpw`, 32-elem blocks)**
   - All 30 MoE `ffn_gate_up_exps` projections: **`IQ2_XXS` (`2.06 bpw`)**
   - Attention & Shared Dense MLP (`205` tensors): **`Q4_K` (103), `IQ3_S` (56), `Q5_0` (18), `IQ4_NL` (12), `IQ3_XXS` (12), `IQ2_S` (3), `IQ2_XS` (1)**
   - Tied `token_embd`: **`IQ4_XS` (`4.25 bpw`)**
2. **Interleaved 4-Domain `llama-imatrix`** (`64` chunks across Math, Code, Tool JSON, and Prose).
3. **BF16-Teacher 3D MoE Super-Block Scale-Only QAD** — Frozen quantized codes with in-place FP16 super-block scale (`d`/`dmin`) + norm + `per_expert_scale` distillation against the BF16 teacher (`512` diverse non-repeating sequences, `lr=4e-4`), cutting held-out WikiText-2 KLD by **-47.6%** (`2.6515 → 1.3905`) and patching the GGUF binary bit-exactly.

> **Note:** This is a text-only GGUF (vision tower omitted to fit 16 GB laptops).

---

## Benchmarks

### 1. Competition Math — `MathArena/aime_2026` (Uncontaminated, 65K Max Tokens)
| Model / Build | File Size | bpw | Active | AIME 2026 | Notes |
|---|---:|---:|---:|---:|---|
| `google/gemma-4-26B-A4B-it` (BF16 ref) | `50.5 GB` | `16.0` | 4B | `88.3%` | Google published baseline |
| **This GGUF (`MCKP + 3D MoE Scale-QAD`)** | **`9.46 GB` (`8.81 GiB`)** | **`3.00`** | **4B** | **`76.67% (23/30)`** | **Started `23/23 (100%)`**; 3 long-ctx truncations |
| `bartowski IQ2_XXS` | `9.66 GB` | `~3.06` | 4B | *(unpub.)* | Zero-shot imatrix (`+200 MB` larger) |
| `unsloth UD-IQ2_XXS` | `9.92 GB` | `~3.14` | 4B | *(unpub.)* | Zero-shot Dynamic 2.0 (`+460 MB` larger) |

Raw per-problem evaluation trace: [`benchmarks/aime2026_gemma4_26b_8.8g_mckp_qad_gguf.json`](benchmarks/aime2026_gemma4_26b_8.8g_mckp_qad_gguf.json).

### 2. Quantization Fidelity — Exact Full-Vocab (`262K`) 512-ctx 4-Domain KLD
| Domain | Exact KLD | Top-1 Agreement |
|---|---:|---:|
| **Math CoT** | **`0.69154`** | **`78.89%`** |
| **Code (MBPP)** | **`0.88921`** | **`74.41%`** |
| **Tool JSON** | **`0.92105`** | **`76.54%`** |
| **Prose (WT2)** | `1.78414` | `49.41%` |
| **Mean 4-Domain** | **`1.07148`** | **`69.81%`** |

*Scale-QAD Recovery (held-out WT2 top-64 KLD):* **`2.65150` (pre-QAD) → `1.39050` (post-QAD, `-47.6%`)**.  
Raw JSON: [`benchmarks/kld_gemma4_26b_8.8g_mckp_qad_gguf.json`](benchmarks/kld_gemma4_26b_8.8g_mckp_qad_gguf.json).

### 3. Verified Local 16 GB Apple Silicon Metal Smoke Test
Tested on a **16 GB MacBook Pro (M1 Pro)** with `llama-completion -ngl 99 -c 2048 --temp 0`:
- **Load time:** `14.17s`
- **Prompt prefill:** `12.75 tok/s`
- **Generation decode:** **`26.86 tok/s`**
- **Sanity check (`27 * 26 + 15`):** Exact `717 [end of text]`, zero swap, ~7 GiB headroom.

---

## Quickstart (`llama.cpp`)

Always pass `--jinja` so the Gemma-4 chat/thinking template is applied cleanly:

```bash
llama-cli -hf nabshah/Gemma-4-26B-A4B-it-GGUF-8.8G-MCKP-QAD \
  -ngl 99 --jinja -c 16384 --temp 1.0 --top-p 0.95 --top-k 64
```

Or run an OpenAI-compatible local server:
```bash
llama-server -hf nabshah/Gemma-4-26B-A4B-it-GGUF-8.8G-MCKP-QAD \
  -ngl 99 --jinja -c 32768 --port 8080
```
