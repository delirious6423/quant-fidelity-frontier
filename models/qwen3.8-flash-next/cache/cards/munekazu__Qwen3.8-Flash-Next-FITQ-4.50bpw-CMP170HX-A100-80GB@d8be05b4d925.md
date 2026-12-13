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

# Qwen3.8-Flash-Next FITQ 4.50 bpw — Max-Accuracy 1×262K on a Single 80 GB GPU (Unlocked CMP 170HX / A100 80GB)

A **4.50 bpw** [FITQ](https://github.com/Morrowmake/fitq) v1.0.1 quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), maximizing fidelity while fitting a **full 262,144-token context stream** (`fp8` KV cache), [DFlash2](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake) speculative decoding, and vision on a **single 80 GB Ampere GPU** (tested on an unlocked NVIDIA CMP 170HX 80 GB / A100 80GB PCIe).

- **Want maximum single-stream 262K accuracy?** → Use **this 4.50 bpw repo**.
- **Need 2 concurrent 262K streams on one 80 GB GPU?** → See the sibling [**4.20 bpw repo**](https://huggingface.co/munekazu/Qwen3.8-Flash-Next-FITQ-4.20bpw-CMP170HX-A100-80GB).

## Highlights

- **Near-lossless distribution fidelity vs. BF16** across all 8 evaluation sets:
  - English WikiText KL **0.02992** (Top-1 **93.57%**, ΔPPL **+0.25%**), Japanese KL **0.02879** (ΔPPL **+0.09%**), Python KL **0.01187** (Top-1 **98.61%**, ΔPPL **+0.08%**).
  - Massive gains over 3.90 bpw: English **−22.8%**, Japanese **−26.9%**, Python **−16.1%**, Chinese **−21.9%**, Korean **−20.6%**, Russian **−21.3%**, German **−15.6%**, French **−19.0%** KL.
- **Top live task scores**: HumanEval **160/164** (**HumanEval+ 156/164**), GSM8K **294/300**, language-mixing test **4/41** (lower is better), 6/6 smoke tests pass (prose, thinking, tool calling, vision, JSON schema).
- **Fast on 1× 80 GB GPU**: **4,673 tok/s** prefill (16K), **258.7 tok/s** code decode, **178.4 tok/s** prose decode (with DFlash2 drafter).
- Built-in MTP block omitted (`--mtp omit`) to save disk/conversion budget when paired with the standalone DFlash2 drafter.

## Memory & File Footprint

| Metric | Value |
| --- | --- |
| `model.fitq` on disk | `124,916,358,528` bytes (124.92 GB / 116.34 GiB) |
| SHA-256 (`model.fitq`) | `0a45f90a248ddc2f52139721cdf610901060d14646fad481970506bf689f55ec` |
| GPU model footprint (TensorFold) | **72.34 GiB** (incl. DFlash2 drafter + vision) |
| Available for KV after 1.0 GiB reserve | **4.9 GiB** |
| KV cache (`fp8`, 262,144 tokens × 1 stream) | **4.40 GiB** *(or 2 streams × ~135K)* |
| Host n-gram table | ~48 GiB (`int8row`), stays on SSD via `TF_FLASHNEXT_PLE_HOLD=mapped` + patch 0011 |

## Accuracy & Benchmarks

### Live Serving Benchmarks (1× Unlocked CMP 170HX / A100 80GB)

| Metric | [EXL3 ~3.50 bpw (64 GB)](https://huggingface.co/munekazu/Qwen3.8-Flash-Next-exl3-CMP170HX-64GB) | FITQ 3.90 bpw (Morrowmake) | [FITQ 4.20 bpw](https://huggingface.co/munekazu/Qwen3.8-Flash-Next-FITQ-4.20bpw-CMP170HX-A100-80GB) | **FITQ 4.50 bpw (this repo)** |
| --- | ---: | ---: | ---: | ---: |
| Target VRAM / 262K 8-bit KV streams | 64 GB / 1 | 80 GB / 2 | 80 GB / 2 | **80 GB / 1** |
| Prefill 16K (tok/s) | 2,813 | 5,459 | 5,004 | **4,673** |
| Decode — code (tok/s) | 120 | 274 | 262.8 | **258.7** |
| Decode — prose (tok/s) | 96 | 194 | 176.6 | **178.4** |
| HumanEval / HumanEval+ (/164) | 155 / 150 | 158 / 155 | 160 / 154 | **160 / 156** |
| GSM8K (/300) | 293 | 293 | 294 | **294** |
| Multilingual mixing (/41, lower is better) | 6 / 41 | 5 / 41 | 4 / 41 | **4 / 41** |

### Distribution Fidelity vs. Exact BF16 (`fitq eval`, 2,048 tok/row, all tokens scored, `a8` activations)

| Dataset (rows) | EXL3 ~3.50 bpw KL* | 3.90 bpw KL | 4.20 bpw KL | **4.50 bpw KL** | EXL3 Top-1* | 3.90 Top-1 | 4.20 Top-1 | **4.50 Top-1** | BF16 → **4.50 PPL (Δ%)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| English WikiText (100) | 0.05060 | 0.03873 | 0.03557 | **0.02992** | 91.98% | 92.78% | 93.11% | **93.57%** | 4.534 → **4.546 (+0.25%)** |
| Japanese Wiki (145) | 0.04070 | 0.03936 | 0.03400 | **0.02879** | 91.40% | 91.43% | 92.16% | **92.75%** | 7.804 → **7.811 (+0.09%)** |
| Python Code (99) | 0.02150 | 0.01415 | 0.01398 | **0.01187** | 98.15% | 98.47% | 98.53% | **98.61%** | 1.251 → **1.252 (+0.08%)** |
| Chinese Wiki (100) | — | 0.05046 | 0.04574 | **0.03940** | — | 89.82% | 90.54% | **91.10%** | 9.867 → **9.910 (+0.44%)** |
| Korean Wiki (100) | — | 0.03692 | 0.03479 | **0.02931** | — | 92.26% | 92.50% | **93.11%** | 5.684 → **5.686 (+0.04%)** |
| Russian Wiki (100) | — | 0.02426 | 0.02347 | **0.01908** | — | 93.94% | 94.08% | **94.68%** | 4.443 → **4.446 (+0.07%)** |
| German Wiki (100) | — | 0.03400 | 0.03473 | **0.02869** | — | 94.01% | 93.99% | **94.46%** | 3.155 → **3.158 (+0.10%)** |
| French Wiki (100) | — | 0.02743 | 0.02751 | **0.02221** | — | 93.08% | 93.33% | **93.96%** | 5.002 → **5.011 (+0.18%)** |

*(3.90 bpw reference: [Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake). \*EXL3 ~3.50 bpw (64 GB) reference: [munekazu/Qwen3.8-Flash-Next-exl3-CMP170HX-64GB](https://huggingface.co/munekazu/Qwen3.8-Flash-Next-exl3-CMP170HX-64GB) (experts avg 3.43 bpw; attention/shared/head 6 bpw), scored against BF16 on the exact same `wiki`/`ja`/`py` token rows via ExLlamaV3 `model_diff`. Zero overlap between calibration and evaluation sets.)*

## Requirements

- **GPU:** Single 80 GB NVIDIA Ampere (`sm_80`) GPU — tested on an unlocked CMP 170HX 8GB (80 GB, 122 SMs, 180 W). Standard A100 80GB PCIe/SXM is untested, though it uses the same GA100 (`sm_80`) architecture.
- **Storage:** ~117 GiB on an NVMe SSD recommended (plus ~0.6 GiB for the DFlash2 drafter). The ~48 GiB n-gram table stays on disk and is read via `mmap`.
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
MODEL_SHA256=0a45f90a248ddc2f52139721cdf610901060d14646fad481970506bf689f55ec \
MODEL_LABEL="Qwen3.8-Flash-Next (FITQ 4.50 bpw)" \
DRAFTER_FETCH=1 \
./scripts/prepare-tp1.sh
```

**Why Patch 0011?** On a single GPU, TensorFold copies or pre-reads the entire ~48 GiB n-gram table into RAM by default. Patch 0011 skips the full startup read under `TF_FLASHNEXT_PLE_HOLD=mapped` and marks the mapping `MADV_RANDOM`, so only needed n-gram rows are paged in from NVMe.

### 2. Serve 1 × 262K stream on port 8000

```sh
MODEL_DIR=/path/to/this-repo ./recipe/serve-1gpu.sh
```

Key flags in [`recipe/serve-1gpu.sh`](recipe/serve-1gpu.sh):

```sh
-e TENSORFOLD_MEMORY_RESERVE_GIB=1 -e TF_FLASHNEXT_PLE_HOLD=mapped
tensorfold-native serve /models/fn --device 0 \
  --context 262144 --parallel 1 --kv-cache fp8 \
  --drafter /models/draft --vision --prompt-cache-gib 4 \
  --max-tokens 32768 --thinking --reasoning-effort medium --thinking-budget 4000
```

## How It Was Quantized

- **Converter:** [fitq](https://github.com/Morrowmake/fitq) `v1.0.1` (`0652918`)
- **Settings:** `--quality max` (two-sided Hessians including shared `down_proj` `H_out`, L2-balanced per-expert sensitivity allocation with `routed_energy`, asymmetric 2× trellis search effort), `--bpw 4.50`, `--mtp omit`, `--coverage-rows 1024`
- **Calibration corpus:** Leak-verified 7-domain balanced corpus (FITQ's 6-domain default corpus: code / tools / math / multilingual / chat / structured + 600 disjoint English Wikipedia articles; 1,152 × 2,048 rows total, 0% 80-char shingle overlap with any eval set)

## License & Credits

- **Base model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) — Qwen Community License 1.0 (see [`LICENSE`](LICENSE)).
- **FITQ format & converter:** [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (Apache-2.0).
- **Serving engine & recipe:** [TensorFold](https://github.com/ashhart/TensorFold) & [Qwen3.8-Flash-Next-2x170HX-TensorFold](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold).
- **DFlash2 drafter:** [Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake).
