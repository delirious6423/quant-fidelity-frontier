---
base_model:
  - google/gemma-4-26B-A4B-it-qat-q4_0-unquantized
  - google/gemma-4-26B-A4B-it
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
language:
  - en
  - de
tags:
  - gemma4
  - gguf
  - llama.cpp
  - speculative-decoding
  - mtp
  - lossless
  - qat
  - multilingual
---

# Gemma-4-26B-A4B-it Lossless MTP Drafter (Balanced 65,536-Token Multilingual Vocabulary, Q4_0 GGUF)

Drop-in, mathematically lossless 4-layer Multi-Token Prediction (MTP) drafter (`277 MiB`) for `gemma-4-26B-A4B-it-qat`, built with a balanced `65,536`-row draft-to-target vocabulary map (`d2t`) that reduces German out-of-vocabulary (OOV) draft misses from **`15.23%` to `2.73%`** at **`+0 MiB` extra VRAM** and **`0%` quality loss**.

---

## 1. What Changes and Why (First Principles + Concrete Worked Example)

During speculative decoding with draft horizon $K$, the small drafter proposes $K$ candidate tokens and the target model verifies all $K + 1$ positions in a single batched forward pass. Exact rejection sampling guarantees **zero total variation distance (`TVD = 0`)**: the target weights never change, and the output distribution is mathematically identical to running the target model alone.

### Concrete Worked Example (`262,144` vs. `65,536` Output Rows)

`Gemma-4-26B` has a vocabulary of $V = 262{,}144$ tokens and hidden width $d = 2{,}816$. In `Q4_0` (`0.5625` bytes per weight), the drafter output head moves:
- **Full `262,144`-row head:** $262{,}144 \times 2{,}816 \times 0.5625 \approx 396\text{ MiB}$ per draft step (`3` steps at $K = 3$ move `1.19 GiB` for the head alone).
- **Compact `65,536`-row head:** $65{,}536 \times 2{,}816 \times 0.5625 \approx 99\text{ MiB}$ per draft step (`4x` less head traffic).

The problem with default `65,536`-row auto-slicing in `llama.cpp` (when no `d2t` map is embedded) is that it keeps only the lowest ascending Latin-1 token IDs (`token_id <= 94,298`). Whenever a German sentence emits a high-ID compound or umlaut subword above `94,298`, the drafter cannot represent that token at all (`15.23%` OOV rate on German prose), forcing an immediate rejection and breaking the acceptance chain.

**Fix:** Instead of enlarging the head back to `262,144` rows (which slows English and code by `3.65%` from extra `lm_head` bandwidth), this artifact embeds a balanced multi-domain `65,536`-row integer `d2t` index table covering English, German, source code, mathematics, JSON, and STEM tokens. The matrix dimensions stay strictly $65{,}536 \times 2{,}816$ (**`+0 MiB` VRAM, `0` extra FLOPs**), while German OOV drops from `15.23%` to `2.73%`.

---

## 2. Files, Checksums & Quick Start

| File | Size | SHA-256 | Role |
| :--- | ---: | :--- | :--- |
| `mtp-gemma-4-26B-dpace-v3-d2t-bal65k-Q4_0.gguf` | `277 MiB` | `6eb378821ed03361e541f1dc4b049f58fcc70d7f5a4758c1217e9640f7e28d94` | Standalone lossless `Q4_0` MTP drafter with embedded `d2t` (`context_length = 262,144`) |
| `g4_26b_dpace_v3_d2t_bal65k_sidecar.gguf` | `37 MiB` | `2bb3303021899926f9fd0d6cdbb686e305efc0167d3f4e1c306bbaf8b47625f2` | Optional lightweight `d2t` sidecar |

- **Target model:** `unsloth/gemma-4-26B-A4B-it-qat-GGUF` (`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`)
- **Recommended settings:** `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0`

```bash
llama-server \
  -m ./gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -md ./mtp-gemma-4-26B-dpace-v3-d2t-bal65k-Q4_0.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 3 \
  --spec-draft-p-min 0 \
  -ngl 99 -ngld 99 \
  -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -c 32768 --jinja --port 8080
```

---

## 3. Verification Results (Single NVIDIA RTX 3090 24 GB, `Q8_0` KV, `VmSwap = 0 kB`)

### 3.1 Held-Out Vocabulary & Lockstep Acceptance (`N = 2,048` Tokens)

| Metric | Ascending `65K` Baseline | **Balanced `65K` (This Artifact)** | Full `262K` Reference |
| :--- | ---: | ---: | ---: |
| German Prose OOV Rate | `15.23%` | **`2.73%`** | `0.00%` |
| German Prose `k=1` Top-1 Accuracy | `61.52%` | **`70.12%` (`+8.59 pp`)** | `71.68%` |
| German Prose $\mathbb{E}[\tau_4]$ | `2.284` | **`2.641` (`+15.65%`)** | `2.728` |
| Non-German Delta (Code / Math / JSON) | `0.00 pp` | **`-0.39 .. +0.39 pp` (flat)** | `0.00 pp` |

### 3.2 Counterbalanced 6-Pair AB/BA Gate (Balanced `65K` vs. Ascending `65K` & Full `262K`)

Balanced `65K` strictly Pareto-dominates both baselines (`6/6` pair wins, exact permutation $p = 0.0312$ on all German suites, zero English/code regression):

| Prompt Suite | Sampling Mode | Ascending `65K` | **Balanced `65K`** | Full `262K` | Speedup vs. Ascending `65K` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| German Prose (`DE_PURE`) | Greedy (`temp=0`) | `318.90 tok/s` | **`351.17 tok/s`** | `339.22 tok/s` | **`+10.12%` (`6/6`, `p=0.0312`)** |
| German/English Mixed (`DE_MIX`) | Greedy (`temp=0`) | `344.20 tok/s` | **`364.83 tok/s`** | `352.36 tok/s` | **`+5.99%` (`6/6`, `p=0.0312`)** |
| English & Code (`EN_CODE`) | Greedy (`temp=0`) | `504.08 tok/s` | **`503.61 tok/s`** | `483.79 tok/s` | `-0.09%` (flat; `+4.10%` vs. `262K`) |
| German Prose (`DE_PURE`) | Default (`T=1.0, k=64, p=0.95`) | `351.19 tok/s` | **`380.02 tok/s`** | n/a | **`+8.22%` (`6/6`, `p=0.0312`)** |
| German/English Mixed (`DE_MIX`) | Default (`T=1.0, k=64, p=0.95`) | `323.53 tok/s` | **`340.34 tok/s`** | n/a | **`+5.20%` (`6/6`, `p=0.0312`)** |
| English & Code (`EN_CODE`) | Default (`T=1.0, k=64, p=0.95`) | `460.86 tok/s` | **`461.18 tok/s`** | n/a | `+0.08%` (flat) |

### 3.3 Long-Context Acceptance & Throughput (`128` to `57.3K` Tokens, `K=3`, Greedy)

Draft acceptance remains flat across the full measured context range (`3.05 .. 3.28` tokens/round with zero decay at `57.3K`):

| Context Length | Plain Decode (`tok/s`) | **Balanced `65K` `K=3` (`tok/s`)** | Speedup vs. Plain | Measured $\mathbb{E}[\tau]$ |
| ---: | ---: | ---: | ---: | ---: |
| `128` | `326.28` | **`487.17`** | **`1.49x`** | `3.20` |
| `16.4K` | `277.77` | **`380.77`** | **`1.37x`** | `3.28` |
| `32.8K` | `256.52` | **`322.61`** | **`1.26x`** | `3.05` |
| `57.3K` | `227.60` | **`284.83`** | **`1.25x`** | `3.28` |

---

## 4. Epistemic Status, Scope & Honest Limits

- **Established:** Losslessness (`TVD = 0`, target weights unmodified, exact greedy SHA-256 parity across all `6/6` short-context and `128 .. 57.3K` long-context prompts); `+0 MiB` VRAM overhead relative to ascending `65K`; German OOV reduction (`15.23% -> 2.73%`) verified on held-out lockstep tokens.
- **Observed:** Counterbalanced 6-pair AB/BA speedups (`+10.12%` DE Greedy, `+8.22%` DE default sampling) and `128 .. 57.3K` live server speeds (`284.8 .. 503.6 tok/s`) on a single NVIDIA RTX 3090 (`24 GB`, `sm_86`, `VmSwap = 0 kB`) using our CUDA-optimized `llama.cpp` build (with direct `Q8_0` FlashAttention, GPU-side draft loop, and draft-only KV windowing).
- **What was run:** Lockstep vocabulary/OOV evaluation (`N = 2,048` tokens), counterbalanced 6-pair AB/BA across 3 prompt suites (Greedy + default sampling), and live `128 / 16.4K / 32.8K / 57.3K` server sweeps with greedy parity checks.
- **Not verified / Weakest links:**
  1. **Stock upstream `llama.cpp` absolute `tok/s`:** Upstream `llama.cpp` runs the exact same GGUF with identical lossless acceptance (`TVD = 0`), but at lower absolute throughput than our CUDA-optimized build.
  2. **Long-context boundary without draft-KV windowing:** Because this MTP architecture shares target KV layers, a runtime *without* draft-only KV windowing reads the full context KV cache $K$ times per round and crosses below plain decode above `~28K` tokens (at `K=6`). Use `K=3` and draft-KV windowing for contexts above `28K`.
  3. **Long-context coverage above 57.3K & non-European languages:** The GGUF header sets `gemma4-assistant.context_length = 262,144` (`256K`, matching the `gemma-4-26B-A4B-it` target and passing `rooflab drafter-audit --strict` with bit-identical tensors to the initial export); live sweeps between `57.3K` and `256K` were not separately timed for this drafter. Vocabulary coverage was balanced primarily for English, German, code, math, and JSON; CJK and Cyrillic OOV rates were not evaluated.

## License & Attribution

- Apache 2.0 in accordance with Google Gemma 4 release terms (`https://ai.google.dev/gemma/docs/gemma_4_license`).
- Audited and verified with [rooflab](https://github.com/scientist42-lab/rooflab).
