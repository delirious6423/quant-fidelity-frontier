---
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
language: [en, ja]
base_model:
  - prism-ml/Ternary-Bonsai-2.5-27B-GGUF
  - Qwen/Qwen3.8-27B
tags:
  - gguf
  - llama-cpp
  - cuda
  - ternary
  - ptq1_0
  - sparse-attention
  - long-context
  - qsa
  - mtp
---

# Ternary-Bonsai-2.5-27B-KotoQSA-GGUF

**English** | [日本語](README.ja.md)

[![Release](https://img.shields.io/badge/Koto--QSA-v3-2563eb)](#architecture-and-training)
[![Format](https://img.shields.io/badge/GGUF-PTQ1__0-374151)](#included-files)
[![License](https://img.shields.io/badge/License-Apache--2.0-374151)](LICENSE)

**Koto-QSA v3 is a 100% from-scratch, model-agnostic sparse attention indexer** released with PrismML's ternary Ternary-Bonsai-2.5-27B. It uses zero external QSA checkpoint weights. Across Stages 1-5, the indexer learned from the base model's own attention distributions and synthetic retrieval examples generated separately from held-out evaluation data. The release includes the portable [Python library](koto_qsa/) and a [C++/CUDA patch for llama.cpp](patches/koto-qsa-engine.patch).

On one NVIDIA L40S, v3 scored **179/240 (74.58%)** on the exact 240-question 128K Recall-Grid shared by all L40S comparison arms (`grid_content_sha256` prefix `e9334402...`) and found **23/23** one-character decoy needles through a full 256K context window. The 256K needle prompts reached **216,407 tokens** with a peak of **17,371 MiB** of VRAM, so the full 256K workload fits on a single 24 GB GPU. A separately labeled Tesla T4 reference scored **182/240 (75.83%)** on the aligned Recall-Grid and decoded at **22.87 tok/s sparse versus 7.90 tok/s dense** at 64K.

## Architecture and training

Koto-QSA extends [Qwen Sparse Attention](https://arxiv.org/abs/2608.30320). The released indexer runs in the model's 16 full-attention layers. It scores four-token key blocks with four 128-dimensional query heads and one shared key head, then selects up to 2,048 blocks.

1. **Kototok AsymScript-BEG salience pooling** uses a learned key-dependent score (`k_sal`) and learned token-class and script-boundary biases (`k_koto`) to weight tokens within each block.
2. **FlashMoBA-inspired depthwise key convolution** (`k_conv`) adds a residual from neighboring tokens inside each block.
3. **DeepSeek-V3.2-inspired query-conditioned gating** (`q_gate`) weights the indexer's heads separately for each query.

The three extensions add approximately **0.6% to the vanilla QSA indexer's parameter count**, or **1.3 MB** of FP32 parameters across 16 layers. Kototok stores one byte per cache cell on the CPU and adds **zero GPU KV-cache VRAM**. At zero initialization, pooling reduces to a uniform mean, the convolution reduces to the identity, and the head gate preserves the original scale. With the same core initialization, the extended indexer is mathematically equivalent to vanilla QSA.

Stages 1-3 trained the indexer at 8K, 16K, and 32K. Stages 4 and 5 continued from the project's own weights. On the same 20-question 128K development probe, scores rose from **6/20 (v1)** to **13/20 (v2)** to **16/20 (v3)**. [Stage 5 training report](benchmarks/koto_qsa_stage5_v3_report.json)

### Four-layer paired Stage 1 ablation

The paired Stage 1 ablation compared Koto-QSA and vanilla QSA on layers 3, 19, 39, and 59 using identical random core initialization and identical training batches. Both runs started at validation KL **3.0031**. Koto-QSA reached **0.3990 versus 0.4339** at step 150 (**-8.0% KL**) and **0.3065 versus 0.3488** at step 300 (**-12.1% KL**). The paired top-64 attention-capture measurement was **0.6969 versus 0.6921**.

| Training point | Koto-QSA validation KL | Vanilla QSA validation KL | Koto-QSA delta |
|---|---:|---:|---:|
| Init | 3.0031 | 3.0031 | 0.0% |
| Step 150 | 0.3990 | 0.4339 | **-8.0%** |
| Step 300 | 0.3065 | 0.3488 | **-12.1%** |

![Paired four-layer Stage 1 validation KL ablation and same-corpus L40S perplexity changes](./assets/koto_qsa_ablation_and_ppl.png)

### Learned Kototok salience

The class and boundary biases started at zero. In v3, the Hiragana/BEG bias is negative in 15 of 16 layers, which downweights this class's particles and other grammatical glue, all else equal. The AsymBoundary bias is positive in several early layers (for example, `+0.0383` at layer 7). Special-token bias is positive in several late layers (`+0.0998` at layer 63). Digit/ID bias is positive in some deeper layers (`+0.0236` at layer 51), with mixed signs across layers. These are learned pooling biases. The final token weights also depend on the content-dependent `k_sal` term. [Stage 5 training report](benchmarks/koto_qsa_stage5_v3_report.json)

![Layer-wise Kototok class and boundary biases and the norms of learned extension weights](./assets/koto_qsa_kototok_salience.png)

### Engine patch safety guard

`patches/koto-qsa-engine.patch` includes the `kpool_is_blk_aligned()` safety guard in `llama-memory-hybrid-idx.h` and `llama-memory-hybrid-idx.cpp`, and uses it in `src/models/qwen35.cpp`. The direct block-sparse CUDA path is exact only when every live k-pool maps to a contiguous, aligned KV block. The guard prevents silent KV block-index misalignment after partial KV cache eviction through `seq_rm`; when the invariant does not hold, the engine does not enter the direct block kernel path.

## Benchmarks

The primary release measurements below used one **NVIDIA L40S** with CUDA and `Q8_0` key and value caches. For the v3 dense A/B, `LLAMA_QSA_DENSE=1` selects full attention on the same GGUF. Tesla T4 measurements are retained only as explicitly labeled references.

### Five-benchmark streaming perplexity

Each row used the same corpus for the L40S Koto-QSA and dense arms. PPL is reported with its standard error (SE). The `bonsai25-v1` and `higa2515-v2` columns are their L40S dense-relative deltas from the historical comparison runs. [v3 L40S perplexity, needles, and VRAM report](benchmarks/koto_qsa_v3_l40s_ppl_needles_vram.json)

| Corpus and context | Koto-QSA v3 PPL ± SE | L40S Dense PPL ± SE | v3 delta vs Dense | `bonsai25-v1` delta | `higa2515-v2` delta |
|---|---:|---:|---:|---:|---:|
| English PG-19, 8K | 19.1058 ± 0.45754 | 19.1453 ± 0.45940 | **-0.206%** | -0.220% | -0.221% |
| English PG-19, 64K | 18.6988 ± 0.32478 | 19.6709 ± 0.34711 | **-4.942%** | +1.155% | +1.273% |
| Japanese Wikipedia, 8K | 11.7079 ± 0.26447 | 11.7372 ± 0.26557 | **-0.250%** | -0.066% | -0.096% |
| Japanese Wikipedia, 32K | 11.9162 ± 0.26143 | 11.8684 ± 0.26051 | **+0.403%** | +0.741% | +0.797% |
| Python standard library, 32K | 1.9233 ± 0.02429 | 1.9197 ± 0.02421 | **+0.188%** | +0.126% | +0.120% |

### Exact 240-question 128K Recall-Grid

All L40S arms used the same GPU model, the same seed `20261202`, the same filler from 50 PG-19 validation books (`emozilla/pg19`), and the exact same serialized grid: `grid_content_sha256` = `e9334402e6a6c8bc02123ea38e24e2e2bf20bb8d445aeb06fb8e220a1e871e3c`, `filler_sha256` = `b32f3d235ead2a24cb2d91d98256b4d8ba01efb38ea94eaae8000103b1abccbb`. All 240 items aligned by document ID, question ID, and expected answer. [v3 L40S Recall-Grid summary](benchmarks/koto_qsa_v3_l40s_recall_grid_128k_summary.json)

| Arm | GPU | Exact match | Accuracy | Generation cutoffs |
|---|---|---:|---:|---:|
| **Koto-QSA v3 (100% from scratch)** | **NVIDIA L40S** | **179/240** | **74.58%** | 20 |
| Dense | NVIDIA L40S | 225/240 | 93.75% | 3 |
| `higa2515-v2` | NVIDIA L40S | 202/240 | 84.17% | 11 |
| `bonsai25-v1` | NVIDIA L40S | 201/240 | 83.75% | 10 |
| Koto-QSA v3, reference only | Tesla T4 | 182/240 | 75.83% | 19 |

The T4 row is a reference measurement from the earlier aligned run, not part of the same-serialized-grid L40S comparison.

| Task | Koto-QSA v3 (L40S) | Dense (L40S) | `higa2515-v2` (L40S) | `bonsai25-v1` (L40S) |
|---|---:|---:|---:|---:|
| Code | **29/30** | 30/30 | 26/30 | 27/30 |
| Join | 26/30 | 30/30 | 28/30 | 28/30 |
| Ingredients | 24/30 | 30/30 | 27/30 | 27/30 |
| Revision | 23/30 | 27/30 | 23/30 | 24/30 |
| Binding | 23/30 | 27/30 | 25/30 | 24/30 |
| GUID | 19/30 | 29/30 | 26/30 | 26/30 |
| Pointer | 18/30 | 27/30 | 26/30 | 24/30 |
| Quantities | 17/30 | 25/30 | 21/30 | 21/30 |

Koto-QSA v3's strongest category was code, where it scored **29/30**. It tied `higa2515-v2` on revision but remained behind both sparse references on GUID, pointer, and quantities. Generation cutoffs also remained more frequent than in the sparse reference arms, so the total gap includes both retrieval and answer-generation behavior.

The exact two-sided McNemar test uses all 240 paired outcomes for each comparison. The p-values are unadjusted. Because these L40S runs used the same GPU model and serialized grid, the pairs are directly aligned at the item level.

| Reference arm | v3 correct, reference wrong | Reference correct, v3 wrong | Exact two-sided p |
|---|---:|---:|---:|
| Dense (225/240) | 7 | 53 | **7.671918 × 10⁻¹⁰** |
| `higa2515-v2` (202/240) | 11 | 34 | **8.240824 × 10⁻⁴** |
| `bonsai25-v1` (201/240) | 12 | 34 | **1.641491 × 10⁻³** |

![Same-GPU L40S 128K Recall-Grid accuracy by task type and document depth](./assets/koto_qsa_recall_grid_128k.png)

### 64-check forgetting suite

Koto-QSA v3 passed **64/64 checks (100.0%)** on the L40S with zero misses. This exceeds the recorded Dense reference (**62/64**), `bonsai25-v1` (**63/64**), and `higa2515-v2` (**63/64**). [v3 L40S forgetting and capability report](benchmarks/koto_qsa_v3_l40s_forgetting_cap.json)

| Check | 64K | 128K |
|---|---:|---:|
| NoLiMa | 8/8 | 8/8 |
| Updates, early state | 8/8 | 8/8 |
| Updates, final state | 8/8 | 8/8 |
| Japanese QA | 8/8 | Not tested |
| Japanese multi-turn | 8/8 | Not tested |

### 62-task general capability parity

The rows show aggregate passes on GSM8K, Python execution, and tool calls on the L40S. The MTP row matches the Dense total exactly, while the non-MTP row is one pass higher. [v3 L40S forgetting and capability report](benchmarks/koto_qsa_v3_l40s_forgetting_cap.json)

| Arm | GSM8K | Python execution | Tool calls | Total |
|---|---:|---:|---:|---:|
| **Koto-QSA v3** | 26/30 | 19/20 | 12/12 | **57/62** |
| **Koto-QSA v3 + MTP** | 25/30 | 19/20 | 12/12 | **56/62** |
| Dense reference | 25/30 | 19/20 | 12/12 | 56/62 |

### One-character decoy needles through 256K

Koto-QSA v3 found **23/23 needles (100.0%)** on the L40S with three decoys per trial, each one character away from the target. In the 256K window, prompt lengths ranged from 216,404 to **216,407 tokens**. [v3 L40S perplexity, needles, and VRAM report](benchmarks/koto_qsa_v3_l40s_ppl_needles_vram.json)

| Language | Context window | Exact match |
|---|---:|---:|
| English | 64K | 8/8 |
| Japanese | 64K | 5/5 |
| English | 128K | 5/5 |
| English | 256K | 5/5 |
| **Total** | 64K-256K | **23/23** |

| L40S context | Peak VRAM |
|---|---:|
| 128K | **12,073 MiB** |
| 256K | **17,371 MiB** |

The measured 256K peak fits within a single 24 GB GPU. The separate 128K forgetting-suite peak was 11,707 MiB.

### Tesla T4 reference: decode speed and aligned Recall-Grid

The following speed row is a **Tesla T4 reference only**, not an L40S measurement. It is a same-GGUF `llama-bench` A/B at depth 65,536. Sparse decoding was **2.89× as fast** as dense decoding. [T4 needles, throughput, and VRAM report](benchmarks/koto_qsa_v3_needles_bench.json)

| GPU | Context | Sparse decode | Dense decode | Sparse speedup |
|---|---:|---:|---:|---:|
| Tesla T4 | 64K | **22.87 tok/s** | **7.90 tok/s** | **2.89×** |

The earlier T4 run also scored **182/240 (75.83%)** on the aligned 240-question Recall-Grid. Its serialized grid-content hash differed from the L40S grid hash, so it is reported as a reference rather than folded into the same-grid L40S significance tests. [T4 Recall-Grid summary](benchmarks/koto_qsa_v3_recall_grid_128k_summary.json)

### Honest ablation note: Stage 6 64K v4

An additional 200-step Stage 6 64K run (`v4`) with un-gated `lambda_answer` and `mu_margin` preserved the long-context safety checks: **23/23** decoy needles through 256K, **64/64** forgetting checks, **58/62** general capability with MTP, and a stronger EN 64K perplexity delta of **-5.839%** versus Dense. However, it regressed the same-grid 128K Recall-Grid to **159/240** on a fresh L40S server and **161/240** in the shared-server rerun. Because retrieval accuracy is the release-critical metric, **v3 is retained as the release checkpoint**. [Stage 6 v4 ablation summary](benchmarks/koto_qsa_stage6_v4_ablation.json)

## Included files

| File | Purpose |
|---|---|
| [Ternary-Bonsai-2.5-27B-PTQ1_0-KotoQSA-scratch-v3-mtp.gguf](Ternary-Bonsai-2.5-27B-PTQ1_0-KotoQSA-scratch-v3-mtp.gguf) | 6.00 GiB. Ternary `PTQ1_0` model with Koto-QSA v3 and the upstream MTP draft head. |
| [bonsai25-koto-qsa-scratch-v3.safetensors](bonsai25-koto-qsa-scratch-v3.safetensors) | 201.3 MiB. Standalone FP32 indexer weights trained for Bonsai. |
| [koto_qsa/](koto_qsa/) | PyTorch indexer, training utilities, Transformers adapter, and GGUF grafter. |
| [patches/koto-qsa-engine.patch](patches/koto-qsa-engine.patch) | C++/CUDA inference support for the PrismML fork of llama.cpp, including the KV block-alignment safety guard. |
| [benchmarks/](benchmarks/) | Machine-readable evaluation summaries and Stage 5 training report. |
| [assets/](assets/) | Evaluation and training figures. |
| [SHA256SUMS](SHA256SUMS) | SHA-256 verification manifest. |
| [NOTICE.md](NOTICE.md) | Attribution and component licensing. |
| [LICENSE](LICENSE) | Apache License 2.0. |

## Quick start

### 1. Download and verify

Install the Hugging Face CLI (`python -m pip install -U huggingface_hub`). Copy the repository ID from the top of this model page, then download the release and verify its manifest.

```bash
read -r -p 'Hugging Face repository ID: ' repo_id
hf download "$repo_id" --local-dir ./koto-qsa-release
cd ./koto-qsa-release
sha256sum -c SHA256SUMS
```

### 2. Build the patched CUDA engine

From the release directory, use Git, CMake, Ninja, and the CUDA Toolkit. The patch targets PrismML's `prism` branch at the revision below.

```bash
git clone --branch prism https://github.com/PrismML-Eng/llama.cpp.git ./koto-engine
git -C ./koto-engine checkout --detach 910442b0ce1128ef85d7730cbcae835cce60cdd4
git -C ./koto-engine apply "$PWD/patches/koto-qsa-engine.patch"

cmake -S ./koto-engine -B ./koto-engine/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build ./koto-engine/build --target llama-server llama-bench
```

### 3. Start the server

This example uses a single CUDA GPU, a 64K context window, and `Q8_0` KV caches. Prefix the same command with `LLAMA_QSA_DENSE=1` for the dense A/B. To enable MTP, append `--spec-type draft-mtp --spec-draft-n-max 2`.

```bash
./koto-engine/build/bin/llama-server \
  -m ./Ternary-Bonsai-2.5-27B-PTQ1_0-KotoQSA-scratch-v3-mtp.gguf \
  -ngl 999 -fa on -ctk q8_0 -ctv q8_0 \
  -c 65536 -np 1 -b 512 -ub 512 --host 127.0.0.1 --port 8080
```

### 4. Adapt Koto-QSA to another model

For a Transformers causal LM with a supported decoder layout, use the source package from the release directory with NumPy, PyTorch, and Transformers installed. The adapter attaches fresh indexers for training. To use sparse attention in Transformers, integrate their block selection into the model's attention forward pass.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

from koto_qsa import attach_koto_qsa_indexers, build_lut_from_hf_tokenizer

model_id = "your-org/your-model"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

kototok_lut = build_lut_from_hf_tokenizer(tokenizer)
layer_indices = attach_koto_qsa_indexers(model)
```

For a compatible Bonsai or Qwen GGUF supported by the engine patch, train indexers for the target model, then use the grafter. The supplied v3 checkpoint is intended for the corresponding Ternary-Bonsai-2.5-27B base. The example assumes its upstream GGUF is available as `bonsai25-base-mtp.gguf`.

```bash
python -m koto_qsa.graft \
  ./bonsai25-base-mtp.gguf \
  ./bonsai25-koto-qsa-scratch-v3.safetensors \
  ./bonsai25-koto-qsa-v3.gguf \
  --top-k 2048 --block-size 4
```

## License and attribution

The Koto-QSA weights, Python library, and documentation are released under Apache-2.0. The llama.cpp patch is MIT-licensed. [NOTICE.md](NOTICE.md) · [LICENSE](LICENSE)
