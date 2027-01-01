---
license: other
license_name: cuckoo-non-commercial-research-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: cuckoo-sph
pipeline_tag: text-generation
language:
  - en
  - ru
  - zh
tags:
  - cuckoo-v2
  - qwen3.8-27b
  - 4-bit
  - data-free-quantization
  - spherical-weight-editing
  - kv-cache-compression
  - gated-deltanet
  - mtp
  - apple-silicon
  - julia
  - cuda
  - long-context-256k
  - distinction-observable-theory
---

> **Unified engine:** **[Cuckoo Engine v3.0.0 (libsph)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** runs this `.sph` container natively without reconversion on Linux CUDA 12.4, macOS Apple Metal, Linux CPU, and Windows x64. See the [migration guide](https://github.com/Nondual-Observer/cuckoo-runtime/blob/main/docs/MIGRATION_V1_V2_TO_V3.md).

# Cuckoo v2 (Qwen/Qwen3.8-27B)

[![Cuckoo Runtime](https://img.shields.io/badge/Runtime-v3.0.0-blue.svg)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) [![GitHub](https://img.shields.io/badge/GitHub-cuckoo--v2-181717?logo=github)](https://github.com/Nondual-Observer/cuckoo-v2) [![Zenodo Compression](https://zenodo.org/badge/DOI/10.5281/zenodo.24959653.svg)](https://doi.org/10.5281/zenodo.24959653) [![Zenodo CAT(0)](https://zenodo.org/badge/DOI/10.5281/zenodo.24959721.svg)](https://doi.org/10.5281/zenodo.24959721) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Russian Model Card](README_RU.md)** · **[Article (EN)](https://github.com/Nondual-Observer/cuckoo-v2/blob/main/article/ARTICLE_EN.md)** · **[Compression (EN)](https://github.com/Nondual-Observer/cuckoo-v2/blob/main/article/COMPRESSION_EN.md)** · **[Inference & CAT(0) (EN)](https://github.com/Nondual-Observer/cuckoo-v2/blob/main/article/INFERENCE_AND_CAT0_EN.md)** · **[GitHub Engines](https://github.com/Nondual-Observer/cuckoo-v2)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)  
> **Release Preprints (Zenodo):** [Weight & KV Compression: 10.5281/zenodo.24959653](https://doi.org/10.5281/zenodo.24959653) · [CAT(0) Index & Prefill: 10.5281/zenodo.24959721](https://doi.org/10.5281/zenodo.24959721)  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Prior releases:** [Cuckoo v1 (Qwen3.5-9B)](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) ([DOI: 10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353)) · SGNE-CC ([v1](https://doi.org/10.5281/zenodo.24235218) · [v2](https://doi.org/10.5281/zenodo.24398165))  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([`LICENSE`](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

Cuckoo v2 implements second-generation spherical 4-bit compression of the Qwen3.8-27B text core without fine-tuning or external calibration corpora: 4-bit weights (14.79 GiB), a 4-bit spherical KV-cache (3.67x smaller than FP16), two-pole hyperbolic CAT(0) v2 indexing, 49 localized SGNE-49 upper-layer rotations, and an 8-bit MTP accelerator (417.8 MiB). Full architectural details are documented in the [Main Release Article](https://github.com/Nondual-Observer/cuckoo-v2/blob/main/article/ARTICLE_EN.md), [Spherical Compression & SGNE-49](https://github.com/Nondual-Observer/cuckoo-v2/blob/main/article/COMPRESSION_EN.md), and [Inference, CAT(0) v2 & MTP](https://github.com/Nondual-Observer/cuckoo-v2/blob/main/article/INFERENCE_AND_CAT0_EN.md).

![Model Specifications: 16-bit, Bonsai 2.5, and Cuckoo v2](cards/card_cuckoo_v2_01_specs_3way_en.png)

- **Memory and speed on Apple M1 Max (32 GB, 3-run average):** at 128K, Cuckoo v2 uses 18.0 GiB at 94 tok/s prefill and 22.4 tok/s decode (4.3x faster than Bonsai 2.5 at 5.2 tok/s; decode slows roughly 7x less across 0.5K..128K), and continues to run comfortably on 32 GB up to full 256K context (20.4 GiB), where Bonsai 2.5's 16-bit KV-cache no longer fits in RAM; multi-needle retrieval passes 5/5 at 65K and 229K.

![Speed vs Context up to 128K on Apple M1 Max](cards/graph_cuckoo_v2_vs_bonsai_ctx_speed_en.png)

- **Quality and response length:** KLD vs. 16-bit is 0.0067 (Top-1 97.2%, 37% closer to 16-bit than calibrated 4-bit `UD-Q4_K_S`); accuracy parity within ±1 pp against 16-bit and post-trained 2-bit Bonsai 2.5 across 600 paired tasks while generating roughly 23% shorter responses (-13%..-31%); genuine pre-`</think>` loops across 773 tasks: 2/773 (0.26%).

![Paired Accuracy across 4 Benchmarks and 600-Task Total (EN)](cards/card_cuckoo_v2_vs_bonsai_scores_en.png)

## Benchmark Summary (600 Paired Tasks)

| Benchmark | Tasks | 16-bit | Bonsai 2.5 (2-bit) | **Cuckoo v2 (4-bit)** | Shorter |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AA-LCR v1.1 (107K) | 100 | 78% | 83% (3.5k) | **80% (2.8k)** | **-19%** |
| AllenAI IFBench (0.1K) | 300 | 81% | 79% (8.6k) | **81% (7.5k)** | **-13%** |
| GPQA Diamond (0.3K) | 111 | 90% | 86% (20.3k) | **88% (14.2k)** | **-30%** |
| LiveCodeBench v6 (0.7K) | 89 | 88% | 89% (23.3k) | **87% (16.1k)** | **-31%** |
| **Weighted Total** | **600** | **83.0%** | **82.2% (12.1k)** | **83.0% (9.2k)** | **-23.6%** |

*Official Qwen3.8-27B passport profile (T = 1, zero presence penalty, unconstrained `<think>`, external tools disabled; unclosed `<think>` scored strictly as 0). Raw JSON reports and offline verifiers are in the [GitHub repository](https://github.com/Nondual-Observer/cuckoo-v2).*

## Practical Takeaway on a 32 GB MacBook

On a standard 32 GB Apple MacBook, the 16-bit Qwen3.8-27B baseline cannot fit in RAM, while a 2-bit build with an uncompressed 16-bit KV-cache loses three quarters of its decode speed by 128K (5.2 tok/s) and exceeds 32 GB beyond that. By compressing both weights and the context cache alongside hyperbolic block indexing without fine-tuning, Cuckoo v2 lets the same MacBook load a large codebase or document bundle at 64K..128K tokens and sustain interactive 22.5..22.4 tok/s generation inside 16.8..18.0 GiB (and run comfortably on 32 GB up to the full 256K window inside 20.4 GiB), matching 16-bit accuracy with roughly 23% shorter responses (for example, solving a 5-fact retrieval and arithmetic task over 65K tokens takes 12.1 min vs. 23.6 min on Bonsai 2.5).

## Repository Files

| File | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `Qwen38_27B_v35_148G_SGNE49.sph` | Main 4.25-bit weights (SPH v3.5) | 14.79 GiB (15,884,354,496 B) | `cdb73b472a0a1426724af86cd3a4818d2842371facc73be33390f43cc349868d` |
| `MTP_Qwen38_27B_v35_S255_FP16.sph` | MTP accelerator (required in Julia worker, optional in MLX/CUDA) | 417.8 MiB (438,052,288 B) | `17756f24672f9ae191a99c55271c9aff676c16a30d1edb97c2a5c3e5028cd7cc` |
| `tokenizer.json` | Qwen3.8-27B tokenizer (248,320 vocab) | 12.2 MiB | see `SHA256SUMS.txt` |
| `config.json` | Qwen3.8-27B architecture configuration | 4.2 KiB | see `SHA256SUMS.txt` |
| `cuckoo_profile.json` | Passport reasoning profile and weight checksums | 1.1 KiB | see `SHA256SUMS.txt` |

## Quickstart

```bash
# 1. Clone standalone Cuckoo v2 engines (Pure Julia + Metal, Python + MLX, NVIDIA CUDA/Triton)
git clone https://github.com/Nondual-Observer/cuckoo-v2.git
cd cuckoo-v2

# 2. Download weights and tokenizer from Hugging Face
huggingface-cli download Nondual-Observer/Qwen3.8-27B-DOT-Cuckoo-v2 --local-dir ./weights

# 3. Verify integrity and CPU gates (0 GPU)
python3 verification/verify_repo_integrity.py
python3 verification/verify_paley2_hadamard_and_gates_cpu.py
python3 run_cuckoo_v2.py --self-gate

# 4. Run on Apple Silicon via Pure Julia + Metal (no MLX required)
julia --project=engine/julia_metal -e 'using Pkg; Pkg.instantiate()'
python3 run_cuckoo_v2.py --backend julia \
  --sph ./weights/Qwen38_27B_v35_148G_SGNE49.sph \
  --mtp ./weights/MTP_Qwen38_27B_v35_S255_FP16.sph \
  --tokenizer ./weights/tokenizer.json \
  --prompt "Compute 17 * 23 and explain briefly."
```

Switch `--backend julia` to `--backend mlx --kv-mode k4v4_s63` (Apple Silicon Python + MLX) or `--backend cuda --kv-mode k4v4_s63` (NVIDIA GPU CUDA/Triton). Add `--interactive` for chat.

## Limitations

1. **Single-run finite sample:** 600 paired tasks (773 full coverage), so differences within 1..3 tasks represent parity within sampling margin (±3 pp overall).
2. **Residual loops (0.26%):** 2 genuine pre-`</think>` loops out of 773 tasks (plus 13 productive long attempts reaching the 81K ceiling).
3. **Text-only weights:** the vision encoder is excluded during packing to minimize memory footprint.
4. **Custom `.sph` format:** standard llama.cpp, vLLM, and GGUF loaders do not parse `.sph` directly; use the standalone engines in GitHub or [SPH_V35_V40_READER_SPEC.md](https://github.com/Nondual-Observer/cuckoo-v2/blob/main/docs/SPH_V35_V40_READER_SPEC.md).

## Citation

```bibtex
@misc{zhuk2026cuckoov2,
  author       = {Zhuk, Igor M.},
  title        = {Cuckoo v2: Data-Free 4-Bit Spherical Weight, RoPE-Split KV-Cache, and Hyperbolic CAT(0) Compression for Qwen3.8-27B},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24959653},
  url          = {https://github.com/Nondual-Observer/cuckoo-v2}
}
```

## Supporting the Research

This is an independent open research project. Support goes toward compute and ongoing work on spherical compression, long-context inference, and open evaluation.

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License & Patent Notice

Released under the **Cuckoo Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) for non-commercial research and personal evaluation only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Applications No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, and No. 2026138007 (FIPS). Upstream base weights (`Qwen3.5 / Qwen3.8`, Copyright Alibaba Cloud) are attributed under Apache-2.0 Section 4.
