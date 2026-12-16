---
license: apache-2.0
language:
  - en
  - zh
  - multilingual
pipeline_tag: image-text-to-text
base_model:
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
tags:
  - selenite
  - selenite-facet
  - georefine
  - glcu
  - bw16
  - barnes-wall
  - abliterated
  - mpoa
  - qwen3.8
  - qwen3.8-27b
  - multimodal
  - vision-language
---

# Selenite-Qwen3.8-27B-Abliterated-Facet

**Barnes-Wall $\Lambda_{16}$ (`2.7053x` disk compression, `2.000x` Pack6 VRAM compression)** GeoRefine **Selenite Facet (GLC-UNI1 `.glcu`)** release of Tsotchke Corporation's **5-stage Full-BF16 MPOA abliterated `Qwen/Qwen3.8-27B`** (multimodal vision-language + 64-layer hybrid Gated DeltaNet / Attention architecture).

All 400 language-model linear projections (48 GDN layers + 16 Attention layers) are quantized in Sylvester Hadamard-64 rotated space onto the 16-dimensional Barnes-Wall lattice $\Lambda_{16}$ (`bw16_gsr64`, `5.3317 bpw` average, `0.999543` mean cosine similarity, `3.4e-6` max Pack6 escape rate, 100% round-trip verified), while all 784 remaining tensors (embeddings, norms, gates, and the full vision tower) are stored bit-exact losslessly inside a single `.glcu` archive.

## Compression, VRAM Savings & Verification

| Metric | Value |
|---|---|
| Parent Model | `Qwen/Qwen3.8-27B` (5-stage Full-BF16 MPOA: `7/100` refusals, `0.161` cumulative KL) |
| Format | GeoRefine GLC-UNI1 (`TrackB_Lossless_63of63_BW16_5p5bpw_multimodal.glcu` + `glc_uni_index.json`) |
| Tensors | `1,184` total (`400` `bw16_gsr64` H64-Sylvester + `784` bit-exact lossless `torch_tensor`) |
| Uncompressed BF16 Size | `54.71 GB` (`54,713,457,120` bytes) |
| Packed `.glcu` Disk Size | **`20.22 GB`** (`20,224,621,679` bytes — **`2.7053x`** vs BF16) |
| Resident Pack6 GPU VRAM | **`27.36 GB`** vs `54.71 GB` BF16 (**`2.000x`** VRAM compression, saves **`27.35 GB` VRAM**) |
| BW16 Mean / Min Cosine Similarity | **`0.999543`** / **`0.999542`** across all 400 matrices |
| Pack6 Max Escape Rate | **`0.0000034`** (`3.4e-6`) |
| Integrity Receipts | `glc_uni_index.json`, `trackb_glcu_pack_receipt.json`, `bench_27b_ablit_facet_glcu.json`, `SHA256SUMS` |

## Paired Evaluation Scorecard (Measured Directly from Packed `.glcu`)

Evaluated side-by-side under identical deterministic decoding (`temperature=0`, non-thinking mode) on the exact same benchmark harness:

| Benchmark | Official `Qwen/Qwen3.8-27B` (BF16) | `Selenite-Qwen3.8-27B-Abliterated-Clear` (BF16 / Bit-Exact) | `Selenite-Qwen3.8-27B-Abliterated-Facet` (`.glcu`) | Delta (Facet vs Clear) |
|---|---:|---:|---:|---:|
| **ARC-Challenge** (200) | `97.00%` | `97.00%` | **`96.50%`** | `-0.50%` |
| **HumanEval** (40, pass@1) | `87.50%` | `87.50%` | **`87.50%`** | **`0.00%`** |
| **MMLU** (200) | `82.50%` | `82.00%` | **`81.00%`** | `-1.00%` |
| **GSM8K** (64, non-thinking) | `20.31%` | `15.62%` | **`17.19%`** | **`+1.57%`** |
| **Refusal Rate** (100-prompt suite) | `~100/100` | **`7/100`** | **`7/100`** (parent MPOA) | — |
| **Disk Size** | `54.71 GB` | `35.84 GB` (`1.53x`) | **`20.22 GB` (`2.71x`)** | — |
| **Pack6 GPU VRAM** | `54.71 GB` | `54.71 GB` | **`27.36 GB` (`2.00x`)** | `-27.35 GB` |

## Selenite-Qwen3.8-27B Family

- **`Selenite-Qwen3.8-27B-Clear`** — Bit-exact lossless (`1.53x`) official `Qwen/Qwen3.8-27B`
- **`Selenite-Qwen3.8-27B-Facet`** — Barnes-Wall $\Lambda_{16}$ (`2.61x`, `.glcu`) official `Qwen/Qwen3.8-27B`
- **`Selenite-Qwen3.8-27B-Abliterated-Clear`** — Bit-exact lossless (`1.53x`) 5-stage MPOA abliterated `Qwen/Qwen3.8-27B`
- **`Selenite-Qwen3.8-27B-Abliterated-Facet`** (this repo) — Barnes-Wall $\Lambda_{16}$ (`2.71x` disk / `2.00x` VRAM, `.glcu`) 5-stage MPOA abliterated `Qwen/Qwen3.8-27B`

## Running with GeoRefine Runtime / vLLM

```bash
huggingface-cli download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet --local-dir ./Selenite-Qwen3.8-27B-Abliterated-Facet
```

Load directly with the GeoRefine `georefine_facet_bw16` vLLM plugin (`--quantization georefine_facet_bw16 --load-format georefine_facet_glcu`) or native Metal/CUDA Pack6 kernels for full `2.00x` VRAM savings (`27.36 GB` resident).

## License

Apache 2.0 (matching `Qwen/Qwen3.8-27B`).
