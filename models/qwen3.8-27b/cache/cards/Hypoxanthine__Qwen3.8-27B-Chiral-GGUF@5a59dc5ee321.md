---
base_model:
  - Qwen/Qwen3.8-27B
license: apache-2.0
library_name: gguf
pipeline_tag: image-text-to-text
tags:
  - gguf
  - chiral
  - quantization
  - llama.cpp
  - qwen3.8
---

# Qwen3.8-27B-Chiral-GGUF

Pre-quantized **Chiral** GGUF weights for [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (dense hybrid Gated DeltaNet + full attention, 27.3B parameters), built for single-card consumer GPU inference with **[`llama.cpp-chiral`](https://github.com/HypoxanthineOvO/llama.cpp-chiral)**.

- **16 GB GPUs:** `Chiral-3.5` (`12.10 GiB` file, `11,668.63 MiB` CUDA0 model buffer) + data-free `Chiral-KV-3.5` runs at **`11.76 GiB`** (`8K` ctx), **`12.11 GiB`** (`32K` ctx), and **`13.52 GiB`** (`128K` ctx) total CUDA0 buffers, hitting **`4,568 tok/s`** (`pp512`) and **`107.32 tok/s`** (`tg128`, RTX 5090, `llama.cpp-chiral v1.2.0` — outperforming `IQ3_S` on both prefill and decode).
- **24 GB & 32 GB GPUs:** `Chiral-4.5 M` (`15.67 GiB` file, `15,099.57 MiB` CUDA0 model buffer, built-in `Q6_K` edge/periodic `ffn_down` + `attn_qkv` + `attn_v` policy) reaches **`6.3149 ± 0.0400`** full WikiText-2 PPL (beating single-GPU `Q8_0` `6.3541 ± 0.0406` by `-0.0392`, within `0.3σ` of `Q4_K_M` `6.2980`), using `15.46 GiB` CUDA0 buffers at `32K` context (`chiral_35` KV). Compact `Chiral-4.5` (`14.65 GiB`, `6.3422` PPL) reaches **`4,480 tok/s`** (`pp2048`) and **`93.89 tok/s`** (`tg128`, beating `Q4_K_M` `88.64 tok/s` by **`+5.9%`**).
- **Paper:** [Chiral: A 3.5-Bit Mirrored-Coset Format and Microarchitecture for Low-Bit LLM Inference (`arXiv:2612.42837`)](https://arxiv.org/abs/2612.42837)
- **Code & Format Spec:** [Chiral](https://github.com/HypoxanthineOvO/Chiral) · [llama.cpp-chiral](https://github.com/HypoxanthineOvO/llama.cpp-chiral)

> **Important:** Standard upstream `llama.cpp` does **not** yet include the `CHIRAL_35` / `CHIRAL_45` / `CHIRAL_45_M` / `chiral_35` KV kernels. Please build and run these weights with **[`llama.cpp-chiral`](https://github.com/HypoxanthineOvO/llama.cpp-chiral)** (passing `-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;chiral_35-chiral_35"` at CMake configure time).

## Staged Files

All Chiral variants are quantized from split BF16 GGUF weights using the identical 100-chunk multi-domain importance matrix (`c=2048`, `--parse-special`), with zero offline post-refinement.

| File | Quant / Role | File Size | WT2 Full PPL (145c) | RTX 5090 `tg128` (`v1.2.0`) | SHA-256 (prefix) |
|---|---|---:|---:|---:|---|
| `Qwen3.8-27B-CHIRAL_35-fair.gguf` | `Chiral-3.5` Fair (standard 100-chunk imatrix) | `12.10 GiB` | `6.5593 ± 0.04254` | **107.32 tok/s** | `8dfb2071e7e3` |
| `Qwen3.8-27B-CHIRAL_45-fair.gguf` | `Chiral-4.5` Fair (standard 100-chunk imatrix) | `14.65 GiB` | `6.3422 ± 0.04027` | **93.89 tok/s** | `6cabdd3a93f2` |
| `Qwen3.8-27B-CHIRAL_45_M.gguf` | `Chiral-4.5 M` (built-in `Q6_K` `ffn_down`+`attn_qkv`+`attn_v`, 100c imatrix) | `15.67 GiB` | **`6.3149 ± 0.04004`** | **87.93 tok/s** | `ff7fff82aeb4` |
| `Qwen3.8-27B-multidomain.imatrix` | 100-chunk multi-domain importance matrix (`c=2048`) | `26.08 MiB` | — | — | `e8a39c8a6140` |

Full SHA-256 checksums are provided in `SHA256SUMS.txt`.

> **Note on multimodal projection weights:** These files cover the text backbone only. For vision/video inputs, pair them with a compatible `mmproj` file from `unsloth/Qwen3.8-27B-GGUF`.

## Quick Start (`llama.cpp-chiral`)

### 1. Build `llama.cpp-chiral` (CUDA)

```bash
git clone https://github.com/HypoxanthineOvO/llama.cpp-chiral.git
cd llama.cpp-chiral

# Example: RTX 4090 (89) and/or RTX 5090 (120). Adjust CMAKE_CUDA_ARCHITECTURES for your GPU.
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89;120" \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;chiral_35-chiral_35" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --target llama-server llama-cli -j
```

### 2. Single 16 GB GPU Preset (`Chiral-3.5` + `Chiral-KV-3.5`, up to `128K` ctx)

```bash
./build/bin/llama-server \
  -m Qwen3.8-27B-CHIRAL_35-fair.gguf \
  -ngl 99 -np 1 -c 32768 -fa on \
  -ctk chiral_35 -ctv chiral_35 \
  --jinja
```

### 3. Single 24 GB / 32 GB GPU Preset (`Chiral-4.5 M` + `Chiral-KV-3.5`)

```bash
./build/bin/llama-server \
  -m Qwen3.8-27B-CHIRAL_45_M.gguf \
  -ngl 99 -np 1 -c 32768 -fa on \
  -ctk chiral_35 -ctv chiral_35 \
  --jinja
```

## Verified Single-Card RTX 5090 Benchmarks (`llama.cpp-chiral v1.2.0`)

All quantized models below were produced from the same `BF16` shards (`50.90 GiB` total) using the identical 100-chunk multi-domain imatrix and evaluated on a single RTX 5090 (`sm_120`) with identical flags:
- Full WikiText-2 PPL: `llama-perplexity -c 2048 -b 512 -ub 512 -fa on -ngl 99 -t 32` (`145` chunks)
- Throughput: `llama-bench -p 512,2048 -n 128 -fa 1 -ngl 99 -r 3`

| Model | File Size (GiB) | WT2 Full (145c) PPL | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---:|---:|---:|
| `Q8_0` *(single-5090 reference anchor)* | 27.05 | `6.3541 ± 0.04056` | `4777.70 ± 73.69` | — | `56.16 ± 0.05` |
| **`Chiral-4.5 M`** *(same imatrix)* | **15.67** | `6.3149 ± 0.04004` | **`4277.01 ± 50.55`** | `4083.30 ± 234.70` | **`87.93 ± 0.08`** |
| **`Chiral-4.5`** *(same imatrix)* | **14.65** | `6.3422 ± 0.04027` | `4318.29 ± 222.62` | **`4479.94 ± 6.29`** | **`93.89 ± 0.24`** |
| `Q4_K_M` *(same imatrix)* | 15.66 | **`6.2980 ± 0.03985`** | `4378.15 ± 37.71` | — | `88.64 ± 0.05` |
| **`Chiral-3.5`** *(same imatrix)* | **12.10** | `6.5593 ± 0.04254` | **`4567.98 ± 105.93`** | **`4569.08 ± 8.69`** | **`107.32 ± 0.28`** |
| `IQ3_S` *(same imatrix)* | 11.74 | `6.5500 ± 0.04097` | `4458.75 ± 101.34` | — | `101.57 ± 0.33` |

### Measured CUDA0 Buffer Footprint (`Chiral-KV-3.5`, `-fa on -ctk chiral_35 -ctv chiral_35`)

Because `Qwen3.8-27B` alternates 3 linear-attention layers with 1 full-attention layer (`n_ctx_train = 262,144`), KV cache growth is compact:

| Model | Context | CUDA0 Model | KV (`chiral_35`) | Rotation | Recurrent State | Compute | Total CUDA0 Buffers |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Chiral-3.5`** | **8K** (`8,192`) | `11,668.63 MiB` | `112.00 MiB` | `4.25 MiB` | `149.62 MiB` | `110.18 MiB` | **`11.76 GiB`** |
| **`Chiral-3.5`** | **32K** (`32,768`) | `11,668.63 MiB` | `448.00 MiB` | `4.25 MiB` | `149.62 MiB` | `134.18 MiB` | **`12.11 GiB`** |
| **`Chiral-3.5`** | **128K** (`131,072`) | `11,668.63 MiB` | `1,792.00 MiB` | `4.25 MiB` | `149.62 MiB` | `230.18 MiB` | **`13.52 GiB`** |
| **`Chiral-4.5 M`** | **32K** (`32,768`) | `15,099.57 MiB` | `448.00 MiB` | `4.25 MiB` | `149.62 MiB` | `134.18 MiB` | **`15.46 GiB`** |

<sub>Embedding tensors remain CPU-mapped (`530.47 MiB` for `Chiral-3.5`, `682.03 MiB` for `Chiral-4.5 M`). Generation smoke tests (`-fa on -ctk chiral_35 -ctv chiral_35`) produced coherent text with zero errors or NaNs across all three formats.</sub>

### `v1.2.0` Dense Kernel Update Note

With [`llama.cpp-chiral v1.2.0`](https://github.com/HypoxanthineOvO/llama.cpp-chiral/releases/tag/v1.2.0) (32-bit warp-coalesced MMQ tile loaders, branchless `Chiral-4.5` decoding, dense stream-K unfused MMQ, and `VDR=8` MMVQ decode), dense `Qwen3.8-27B` prefill increases **`+42%–60%`** and decode **`+5%–11%`** over `v1.1.0`: `Chiral-3.5` surpasses `IQ3_S` on both prefill (`4,568` vs `4,459 tok/s`) and decode (`107.3` vs `101.6 tok/s`), and compact `Chiral-4.5` surpasses `Q4_K_M` on both prefill (`4,480` vs `4,378 tok/s`) and decode (`93.9` vs `88.6 tok/s`). Please use `llama.cpp-chiral >= v1.2.0` for these speeds.

## Citation

```bibtex
@article{he2026chiral,
  title         = {Chiral: A 3.5-Bit Mirrored-Coset Format and Microarchitecture for Low-Bit LLM Inference},
  author        = {He, Yunxiang and Chen, Quanyu and Lou, Xin},
  journal       = {arXiv preprint arXiv:2612.42837},
  year          = {2026},
  eprint        = {2612.42837},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2612.42837},
  note          = {Equal contribution: Yunxiang He and Quanyu Chen; corresponding author: Xin Lou (ShanghaiTech University)}
}
```

## License

Quantized model weights are derived from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) and distributed under the **Apache License 2.0**. The `llama.cpp-chiral` runtime and Chiral reference implementation are released under the **MIT License**.
