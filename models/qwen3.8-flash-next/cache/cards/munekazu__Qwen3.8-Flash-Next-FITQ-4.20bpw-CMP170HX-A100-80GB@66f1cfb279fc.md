---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- fitq
- tensorfold
- cmp-170hx
- a100
- mixed-precision
- moe
- vision
- dflash2
---

# Qwen3.8-Flash-Next FITQ 4.20 bpw — 2×262K Streams on a Single 80 GB GPU (Unlocked CMP 170HX / A100 80GB)

A **4.20 bpw** [FITQ](https://github.com/Morrowmake/fitq) v1.0.1 quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), sized to fit **two concurrent full-length 262,144-token streams** (`fp8` KV cache), [DFlash2](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake) speculative decoding, and vision on a **single 80 GB Ampere GPU** (tested on an unlocked NVIDIA CMP 170HX 80 GB / A100 80GB PCIe).

- **Need 2 concurrent 262K streams?** → Use **this 4.20 bpw repo**.
- **Want maximum single-stream 262K accuracy?** → See the sibling [**4.50 bpw repo**](https://huggingface.co/munekazu/Qwen3.8-Flash-Next-FITQ-4.50bpw-CMP170HX-A100-80GB).

## Highlights

- **Beats 3.90 bpw across major benchmarks** while still fitting **2 × 262K** (`fp8` KV) on a single 80 GB card:
  - English WikiText KL **−8.2%**, Japanese KL **−13.6%**, Chinese KL **−9.4%**, Korean KL **−5.8%**, Russian KL **−3.3%**, Python KL **−1.2%** vs. Morrowmake's 3.90 bpw.
  - Lower ΔPPL than 3.90 bpw on **7 / 7** natural languages tested.
- **Fast on 1× 80 GB GPU**: **5,004 tok/s** prefill (16K), **262.8 tok/s** code decode, **176.6 tok/s** prose decode (with DFlash2 drafter).
- **Strong live task scores**: HumanEval **160/164** (HumanEval+ **154/164**), GSM8K **294/300**, language-mixing test **4/41** (lower is better), 6/6 smoke tests pass (prose, thinking, tool calling, vision, JSON schema).
- Built-in MTP block omitted (`--mtp omit`) to avoid wasting disk/conversion budget when using the standalone DFlash2 drafter.

## Memory & File Footprint

| Metric | Value |
| --- | --- |
| `model.fitq` on disk | `120,264,918,464` bytes (120.26 GB / 112.01 GiB) |
| SHA-256 (`model.fitq`) | `355604c773a2e242e81cfb8cb2f9fd7c39c55e4477e8198a50d6c3da25b14889` |
| GPU model footprint (TensorFold) | **68.09 GiB** (incl. DFlash2 drafter + vision) |
| Available for KV after 1.0 GiB reserve | **9.1 GiB** |
| KV cache (`fp8`, 262,144 tokens × 2 streams) | **8.81 GiB** (4.40 GiB / stream) |
| Host n-gram table | ~48 GiB (`int8row`), stays on SSD via `TF_FLASHNEXT_PLE_HOLD=mapped` + patch 0011 |

## Accuracy & Benchmarks

### Live Serving Benchmarks (1× Unlocked CMP 170HX / A100 80GB)

| Metric | [EXL3 ~3.50 bpw (64 GB)](https://huggingface.co/munekazu/Qwen3.8-Flash-Next-exl3-CMP170HX-64GB) | FITQ 3.90 bpw (Morrowmake) | **FITQ 4.20 bpw (this repo)** | [FITQ 4.50 bpw](https://huggingface.co/munekazu/Qwen3.8-Flash-Next-FITQ-4.50bpw-CMP170HX-A100-80GB) |
| --- | ---: | ---: | ---: | ---: |
| Target VRAM / 262K 8-bit KV streams | 64 GB / 1 | 80 GB / 2 | **80 GB / 2** | 80 GB / 1 |
| Prefill 16K (tok/s) | 2,813 | 5,459 | **5,004** | 4,673 |
| Decode — code (tok/s) | 120 | 274 | **262.8** | 258.7 |
| Decode — prose (tok/s) | 96 | 194 | **176.6** | 178.4 |
| HumanEval / HumanEval+ (/164) | 155 / 150 | 158 / 155 | **160 / 154** | 160 / 156 |
| GSM8K (/300) | 293 | 293 | **294** | 294 |
| Multilingual mixing (/41, lower is better) | 6 / 41 | 5 / 41 | **4 / 41** | 4 / 41 |

### Distribution Fidelity vs. Exact BF16 (`fitq eval`, 2,048 tok/row, all tokens scored, `a8` activations)

| Dataset (rows) | EXL3 ~3.50 bpw KL* | 3.90 bpw KL | **4.20 bpw KL** | 4.50 bpw KL | EXL3 Top-1* | 3.90 Top-1 | **4.20 Top-1** | 4.50 Top-1 | BF16 → **4.20 PPL (Δ%)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| English WikiText (100) | 0.05060 | 0.03873 | **0.03557** | 0.02992 | 91.98% | 92.78% | **93.11%** | 93.57% | 4.534 → **4.549 (+0.32%)** |
| Japanese Wiki (145) | 0.04070 | 0.03936 | **0.03400** | 0.02879 | 91.40% | 91.43% | **92.16%** | 92.75% | 7.804 → **7.814 (+0.12%)** |
| Python Code (99) | 0.02150 | 0.01415 | **0.01398** | 0.01187 | 98.15% | 98.47% | **98.53%** | 98.61% | 1.251 → **1.252 (+0.13%)** |
| Chinese Wiki (100) | — | 0.05046 | **0.04574** | 0.03940 | — | 89.82% | **90.54%** | 91.10% | 9.867 → **9.913 (+0.47%)** |
| Korean Wiki (100) | — | 0.03692 | **0.03479** | 0.02931 | — | 92.26% | **92.50%** | 93.11% | 5.684 → **5.689 (+0.10%)** |
| Russian Wiki (100) | — | 0.02426 | **0.02347** | 0.01908 | — | 93.94% | **94.08%** | 94.68% | 4.443 → **4.452 (+0.20%)** |
| German Wiki (100) | — | 0.03400 | **0.03473** | 0.02869 | — | 94.01% | **93.99%** | 94.46% | 3.155 → **3.160 (+0.17%)** |
| French Wiki (100) | — | 0.02743 | **0.02751** | 0.02221 | — | 93.08% | **93.33%** | 93.96% | 5.002 → **5.016 (+0.29%)** |

*(3.90 bpw reference: [Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake). \*EXL3 ~3.50 bpw (64 GB) reference: [munekazu/Qwen3.8-Flash-Next-exl3-CMP170HX-64GB](https://huggingface.co/munekazu/Qwen3.8-Flash-Next-exl3-CMP170HX-64GB) (experts avg 3.43 bpw; attention/shared/head 6 bpw), scored against BF16 on the exact same `wiki`/`ja`/`py` token rows via ExLlamaV3 `model_diff`. Zero overlap between calibration and evaluation sets.)*

## Requirements

- **GPU:** Single 80 GB NVIDIA Ampere (`sm_80`) GPU — tested on an unlocked CMP 170HX 8GB (80 GB, 122 SMs, 180 W). Standard A100 80GB PCIe/SXM is untested, though it uses the same GA100 (`sm_80`) architecture.
- **Storage:** ~113 GiB on an NVMe SSD recommended (plus ~0.6 GiB for the DFlash2 drafter). The ~48 GiB n-gram table stays on disk and is read via `mmap`.
- **Host RAM:** 16–32 GB is sufficient with Patch 0011 (`TF_FLASHNEXT_PLE_HOLD=mapped`), since the ~48 GiB n-gram table is not loaded into RAM (process allocates ~1 GiB + `--prompt-cache-gib 4`). Tested on 64 GB; extra free RAM helps the OS page-cache hot n-gram rows.
- **Runtime:** Docker + NVIDIA Container Toolkit + [TensorFold](https://github.com/ashhart/TensorFold).

## Quick Start

### 1. Build the single-GPU TensorFold image

```sh
git clone https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold recipe
cd recipe
git checkout 2498adf
cp /path/to/this-repo/recipe/0011-local-mapped-ngram-stays-on-disk.patch patches/
cp scripts/prepare.sh scripts/prepare-tp1.sh
sed -i '/requires TP=2, not/d; s/for _gid in "\$_g0" "\$_g1"; do/for _gid in "$_g0"; do/' scripts/prepare-tp1.sh

MODEL_DIR=/path/to/this-repo MODEL_FILE=model.fitq \
MODEL_SHA256=355604c773a2e242e81cfb8cb2f9fd7c39c55e4477e8198a50d6c3da25b14889 \
MODEL_LABEL="Qwen3.8-Flash-Next (FITQ 4.20 bpw)" \
DRAFTER_FETCH=1 \
./scripts/prepare-tp1.sh
```

**Why Patch 0011?** On a single GPU, TensorFold copies or pre-reads the entire ~48 GiB n-gram table into RAM by default. Patch 0011 skips the full startup read under `TF_FLASHNEXT_PLE_HOLD=mapped` and marks the mapping `MADV_RANDOM`, so only needed n-gram rows are paged in from NVMe.

### 2. Serve 2 × 262K streams on port 8000

```sh
MODEL_DIR=/path/to/this-repo ./recipe/serve-1gpu.sh
```

Key flags in [`recipe/serve-1gpu.sh`](recipe/serve-1gpu.sh):

```sh
-e TENSORFOLD_MEMORY_RESERVE_GIB=1 -e TF_FLASHNEXT_PLE_HOLD=mapped
tensorfold-native serve /models/fn --device 0 \
  --context 262144 --parallel 2 --kv-cache fp8 \
  --drafter /models/draft --vision --prompt-cache-gib 4 \
  --max-tokens 32768 --thinking --reasoning-effort medium --thinking-budget 4000
```

## How It Was Quantized

- **Converter:** [fitq](https://github.com/Morrowmake/fitq) `v1.0.1` (`0652918`)
- **Settings:** `--quality max` (two-sided Hessians including shared `down_proj` `H_out`, L2-balanced per-expert sensitivity allocation with `routed_energy`, asymmetric 2× trellis search effort), `--bpw 4.20`, `--mtp omit`, `--coverage-rows 1024`
- **Calibration corpus:** Leak-verified 7-domain balanced corpus (FITQ's 6-domain default corpus: code / tools / math / multilingual / chat / structured + 600 disjoint English Wikipedia articles; 1,152 × 2,048 rows total, 0% 80-char shingle overlap with any eval set)

## License & Credits

- **Base model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) — Qwen Community License 1.0 (see [`LICENSE`](LICENSE)).
- **FITQ format & converter:** [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (Apache-2.0).
- **Serving engine & recipe:** [TensorFold](https://github.com/ashhart/TensorFold) & [Qwen3.8-Flash-Next-2x170HX-TensorFold](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold).
- **DFlash2 drafter:** [Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake).
