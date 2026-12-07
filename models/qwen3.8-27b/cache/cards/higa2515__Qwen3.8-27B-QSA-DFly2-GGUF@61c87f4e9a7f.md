---
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
base_model:
  - higa2515/Qwen3.8-27B-QSA-DFly2
  - Qwen/Qwen3.8-27B
tags:
  - qwen35
  - qwen3.8
  - qsa
  - sparse-attention
  - speculative-decoding
  - dfly2
  - mtp
  - gguf
  - sidecar
  - long-context
  - llama-cpp
---

# Qwen3.8-27B-QSA-DFly2-GGUF

> **Research Preview** — Experimental `llama.cpp` sidecar GGUFs implementing **DFly2** ([arXiv:2611.34776](https://arxiv.org/abs/2611.34776)) on top of Qwen Sparse Attention (**QSA**, [arXiv:2608.30320](https://arxiv.org/abs/2608.30320)).
> **Important:** These are **sidecar weights only**—they require an unmerged dense `Qwen3.8-27B` GGUF (`>= 24 GB` VRAM for `Q4_K_M` + sidecars + 40k `q8_0` KV) and the patched `llama.cpp` from [`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar) (not compatible with stock `llama.cpp`, Ollama, or LM Studio yet).
> **Honest status:** On a single V100 32GB using universal `ggml` ops, DFly2 delivers **1.46×–1.52×** (`n_max=3`: `57.49 t/s` 8k avg, `48.60 t/s` 27.4k), while Qwen3.8's built-in **MTP** (`blk.64`) remains faster today (**1.68×–1.76×**, zero extra weights).

## Sidecar Files

| File | Size | Role | Recommendation |
|---|---:|---|---|
| `qsa-indexer-v2-q8_0.gguf` | 55.7 MB | QSA Top-K indexer sidecar (`Q8_0`, Patch `0013+`) | **Recommended** (-73% VRAM/BW) |
| `qsa-indexer-v2.gguf` | 210 MB | QSA Top-K indexer sidecar (`F32`) | Full-precision reference |
| `dfly2-p6c-Q4_K_M.gguf` | 1.26 GB | 5-layer DFly2 drafter (`Q4_K_M`, Step 3100) | Recommended (fastest) |
| `dfly2-p6c-Q8_0.gguf` | 2.28 GB | 5-layer DFly2 drafter (`Q8_0`, Step 3100) | Higher-precision reference |
| `dfly2-p6c-BF16.gguf` | 4.30 GB | 5-layer DFly2 drafter (`BF16`, Step 3100) | Unquantized reference |

Requires an unmerged dense `Qwen3.8-27B` GGUF (or a GGUF stripped via `scripts/qsa-strip-indexer.py` from [`higa2515/Qwen3.8-27B-QSA-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF)) and patched `llama.cpp` from [`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar) (patches `0001`–`0019` on `b13004`). Source BF16 weights live in [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2).

## Quickstart

```bash
pip install -U "huggingface_hub>=0.34"
hf download higa2515/Qwen3.8-27B-QSA-DFly2-GGUF \
  qsa-indexer-v2-q8_0.gguf dfly2-p6c-Q4_K_M.gguf SHA256SUMS --local-dir ./sidecars

# 1) QSA + DFly2 (zero draft KV, zero draft prefill; pass an unmerged dense Qwen3.8-27B GGUF to -m)
./build/bin/llama-server -m Qwen3.8-27B-Q4_K_M.gguf \
  --qsa-indexer ./sidecars/qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-dfly2 -md ./sidecars/dfly2-p6c-Q4_K_M.gguf -ngld 99 \
  --spec-draft-n-max 3 -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa 1

# 2) QSA + Built-in MTP (fastest today, no DFly2 weights needed)
./build/bin/llama-server -m Qwen3.8-27B-Q4_K_M.gguf \
  --qsa-indexer ./sidecars/qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa 1

# 3) Opt-in DMTP hybrid (MTP slot 1 + DFly2 slots 2..N; Patches 0017–0019)
LLAMA_DFLY2_DMTP=1 ./build/bin/llama-server -m Qwen3.8-27B-Q4_K_M.gguf \
  --qsa-indexer ./sidecars/qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-dfly2 -md ./sidecars/dfly2-p6c-Q4_K_M.gguf -ngld 99 \
  --spec-draft-n-max 3 -c 8192 -ngl 99 -np 1 -fa 1
```

See [`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar) for build steps, patch notes, and runtime toggles (`LLAMA_SPEC_BACKEND_GREEDY`, `LLAMA_QSA_UNION_VERIFY`, `LLAMA_QSA_UNION_K`, `LLAMA_SPEC_ADAPTIVE`, `LLAMA_SPEC_ADAPTIVE_MTP`, `LLAMA_DFLY2_DMTP`, `LLAMA_DFLY2_HEAD_Q4K`).

## Speculative Drafter Comparison

| Method | Own Draft KV | Target KV Sharing | QSA Top-K Sharing | Draft Prefill | Architecture & Extra Weights | V100 32GB (8k / 27.4k) |
|---|---|---|---|---|---|---|
| **DFly2** *(this repo)* | **None (0 MiB)** | **Yes** (5 layers, Hadamard `q8_0`) | **Yes** (`t_qsa_sel`) | **None (0 ms)** | 5L block-parallel + `IntraBlockCorrection` (`1.26 GB` `Q4_K_M`) | 57.49 / 48.60 t/s |
| **Built-in MTP** (`blk.64`) | 1L dense (`128 MiB` @ 32k / `512 MiB` @ 128k F16; `68` / `272 MiB` `q8_0`) | No* | No | Yes (1L) | 1L sequential AR (`0 MB` extra; built-in) | **63.68 / 58.63 t/s** |
| **DFlash / DFlash2** | 5L–8L (scales with context) | No* | No | Yes | Block diffusion / parallel + selector (`~0.6–1.2 GB`) | — |
| **DSpark** | Context-scaled (or `SWA=128` ring) | No* | No | Yes | Semi-AR parallel backbone + Markov/conf heads | — |
| **EAGLE-3** | 1L (scales with context) | No* | No | Yes (1L) | 1L sequential/tree AR (`~0.85 GB`) | — |
| **Standalone Draft** (0.8B–4B) | Full (24–36L, multi-GiB @ 128k) | No | No | Yes (full) | Separate AR LLM (`~0.5–2.5 GB`) | — |

\*MTP, DFlash/DFlash2, DSpark, and EAGLE-3 condition on **target hidden states** (DFlash/DFlash2 project target hidden states into draft K/V), whereas DFly2 directly reads the **target's cached K/V tensors** (`[47, 51, 55, 59, 63]`) and QSA sparse Top-K indices without allocating its own KV cache.

## Benchmarks (V100 32GB, Patch `0019` + `qsa-indexer-v2-q8_0.gguf`, Universal `ggml` Ops)

Tested on unmerged `Q4_K_M` base + `qsa-indexer-v2-q8_0.gguf` (55.7 MB) + `dfly2-p6c-Q4_K_M.gguf` (`-ngl 99 -np 1 -fa 1`, greedy, zero GPU-specific CUDA kernels):

| Configuration | Short 8k Avg (`math / code / ja`) | Short Speedup | Long 27.4k (`-c 40960`, `q8_0` KV) | Long Speedup | Needle `AURORA-9421` |
|---|---:|---:|---:|---:|:---:|
| QSA baseline | 37.83 t/s (`37.85 / 37.79 / 37.85`) | 1.00× | 33.22 t/s | 1.00× | PASS |
| QSA + DFly2 `n_max=3` | **57.49 t/s** (`65.70 / 58.91 / 47.86`) | **1.52×** | **48.60 t/s** (`51.71 ms/rnd`, `tau=2.53`) | **1.46×** | PASS |
| QSA + DFly2 `n_max=6` | **52.14 t/s** (`62.83 / 47.32 / 46.26`) | **1.38×** | **45.40 t/s** (`60.11 ms/rnd`, `tau=2.74`) | **1.37×** | PASS |
| QSA + DMTP `n_max=3` (`LLAMA_DFLY2_DMTP=1`) | **57.96 t/s** (`66.62 / 57.97 / 49.29`) | **1.53×** | 46.76 t/s (`53.74 ms/rnd`, `tau=2.53`) | 1.41× | PASS |
| **QSA + Built-in MTP `n_max=3`** | **63.68 t/s** (`71.42 / 64.93 / 54.68`, `44.87 ms/rnd`) | **1.68×** | **58.63 t/s** (`54.30 ms/rnd`, `tau=3.20`) | **1.76×** | PASS |

Single-token QSA itself gives `+4.5%` at 32k (`34.52` vs `33.04 t/s`) and `+22.7%` at 64k (`33.56` vs `27.36 t/s`), with `9/9 (100%)` needle recall across 32k/64k/120k.

## Current Limitations

- **MTP is still faster on V100:** DFly2's per-round latency (`42.44 ms/rnd` on `code`) is already faster than MTP (`45.16 ms/rnd`), but Step 3100 acceptance length (`tau = 2.51` vs `2.94`) limits throughput. Ablation & Logit Lens analysis shows quantization (`-0.04`) and QSA sparsity (`-0.03`) are minor; further drafter training is needed to close the acceptance gap.
- **Draft vocabulary:** Truncated 48k draft vocab (`draft_vocab_48k_v2.txt`) lowers acceptance on rare Japanese/multilingual tokens relative to English math/code.

## Credits, References & License

- **Base Model:** Qwen Team, [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)
- **DFly2:** Hong Liu et al. (Tencent Inc.), *DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity* ([arXiv:2611.34776](https://arxiv.org/abs/2611.34776) · [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec), Apache-2.0)
- **QSA:** Qwen Team, *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability* ([arXiv:2608.30320](https://arxiv.org/abs/2608.30320))
- **Compared Drafters:** MTP ([DeepSeek-V3 §2.2, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)), DFlash ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036)), DFlash 2 ([Inco AI Blog](https://inco.ai/blog/dflash2/)), DSpark ([arXiv:2607.05147](https://arxiv.org/abs/2607.05147)), EAGLE-3 ([arXiv:2503.01840](https://arxiv.org/abs/2503.01840))
- **Ecosystem:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), [kuraneko1/qsa-dfly2](https://github.com/kuraneko1/qsa-dfly2) (Apache-2.0), [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT), [Tencent-Hunyuan/Hy4-flash](https://github.com/Tencent-Hunyuan/Hy4-flash) (Tencent Hy License 1.0, architectural reference only)
- **License:** Apache-2.0.
- **Training Datasets:** See `CREDITS.md` in [`kuraneko1/qsa-dfly2`](https://github.com/kuraneko1/qsa-dfly2/blob/main/CREDITS.md) for the public community datasets used alongside synthetic traces (including `JonasLoos/Qwen3.8-27B-thinking-completions`, `CC-BY-SA-4.0`).
