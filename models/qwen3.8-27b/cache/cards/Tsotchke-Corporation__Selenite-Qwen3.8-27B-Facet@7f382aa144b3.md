---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
tags:
- transformers
- selenite
- georefine
- glc-uni
- multimodal
- lossless
- bw16
- qwen3_5
- text-generation
- conversational
- reasoning
- coding
- agentic
- qwen3
- qwen3.8
- qwen3.8-27b
- facet
- certified-lossless
- quantized
- vision
- vllm
- mtp
- cuda
- 24gb-vram
library_name: transformers
language:
- en
- zh
- multilingual
base_model_relation: quantized
---

# Selenite-Qwen3.8-27B-Facet

`Selenite-Qwen3.8-27B-Facet` is a compressed multimodal checkpoint derived from `Qwen/Qwen3.8-27B` (revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`) using the GeoRefine compression pipeline from Tsotchke Corporation. The weights are stored in the self-describing unified GLC container format (`.glcu`, header `GLC-UNI1`), reducing weight storage from `54,713,457,120 bytes` (`54.713 GB`) in BF16 to `20,943,842,243 bytes` (`20.944 GB`). That reduction saves `33.770 GB` of weight memory (`61.7%` less than BF16, a `2.6124x` reduction at `5.4726 bits per weight` average across all `1,184` tensors).

Because the open-source [`glc-uni-runtime`](https://github.com/Tsotchke-Corporation/GeoRefine/tree/release/v1.1.1/glc-uni-runtime) CUDA kernels decode block-width 16 (`BW16`) weights directly during matrix-vector multiplication without materializing dense BF16 matrices in GPU memory, resident weight VRAM remains at the `20.944 GB` compressed footprint. Roundtrip verification confirmed bit-exact reconstruction for `1,184 of 1,184` tensors in `640.24 seconds`, preserving full text, image, and video capability across `400` `BW16` language weight matrices (`L00` through `L63`), `451` uncompressed language norms, embeddings, and adapters, and `333` uncompressed `model.visual.*` vision-tower tensors.

## VRAM Savings and Context Budget

Weight figures below are measured from `trackb_glcu_pack_receipt.json`. Key-value (KV) cache figures are exact analytical budgets for the `Qwen3.8-27B` grouped-query attention (GQA) layout (`16` full-attention layers, `4` KV heads, head dimension `256`) comparing uncompressed BF16 (`64 KiB` per token) against the `glc_kv_cache` group-32 `K4/V4` codec (`3.56x` smaller, verified at `0.99175` cosine similarity against FP32 attention and `3.58e-7` maximum fused error). Activation scratch and CUDA context overhead are excluded from both columns.

| Configuration | BF16 Parent + BF16 KV | Selenite-Qwen3.8-27B-Facet + GLC K4/V4 KV | VRAM Saved | Reduction |
|---|---:|---:|---:|---:|
| Weights only | `54.713 GB` | `20.944 GB` | `33.770 GB` | `61.7%` (`2.6124x`) |
| Weights + `32K` context KV (`32,768` tokens) | `56.860 GB` | `21.548 GB` | `35.312 GB` | `62.1%` (`2.64x`) |
| Weights + `128K` context KV (`131,072` tokens) | `63.303 GB` | `23.360 GB` | `39.943 GB` | `63.1%` (`2.71x`) |
| Weights + `262K` context KV (`262,144` tokens) | `71.893 GB` | `25.776 GB` | `46.117 GB` | `64.1%` (`2.79x`) |

At `32K` context, the `21.548 GB` combined weight and KV footprint fits on a single `24 GB` GPU, whereas the BF16 parent requires an `80 GB` GPU or two `48 GB` GPUs. At `262K` context, the `25.776 GB` combined footprint fits on a single `32 GB` or `48 GB` GPU, saving `46.117 GB` relative to BF16.

## Measured Quality and Kernel Performance

All sparse autoencoder (SAE) rare-feature survival metrics are measured in FP32 (`tf32_enabled: false`) over `131,070` probe tokens (`probe_chunks_sha256: 22230d2e50a7b74b7ef75a320f751f6cceeb038d9e80a5323da7ff4d4ebbdc03`) and recorded in `trackb_lossless_5p5bpw_sae64_receipt.json`.

| Metric | Measured Value | Scope and Reference |
|---|---|---|
| SAE deciding layers passed | `63 of 63` (`0` failing layers) | Pre-registered threshold `>= 0.975` across `L1` through `L63` |
| Minimum deciding SAE survival | `0.9787` (`+0.0037` above gate) | Layer `L1`, `131,070` tokens, FP32 (`tf32_enabled: false`) |
| Median deciding SAE survival | `0.9881` | Layers `L1` through `L63`, `131,070` tokens, FP32 |
| Mean deciding SAE survival | `0.9889` | Layers `L1` through `L63`, `131,070` tokens, FP32 |
| Layer `L64` SAE survival | `0.9458` | Recorded as non-deciding telemetry |
| Roundtrip bit-exactness | `1,184 of 1,184` tensors (`640.24 s`) | `400` BW16 language, `451` uncompressed language, `333` vision tensors |
| CUDA `BW16` decode kernel | `0.1034 ms` (`1.37x` faster than cuBLAS BF16) | `bw16_gsr64` four-warp vectorized GEMV on NVIDIA A100 GPU |
| CUDA `GLC-KV` fused GQA kernel | `0.99175` cosine similarity, `3.58e-7` max error | `K4/V4` group-32 on `Qwen3.8-27B` GQA geometry (`3.56x` KV reduction) |

## Native Decode Runtime

The Apache-2.0 C17, CUDA, HIP, and Eshkol v1.4.0 decode runtime for `.glcu` archives and compressed KV caches is published in [`Tsotchke-Corporation/GeoRefine`](https://github.com/Tsotchke-Corporation/GeoRefine/tree/release/v1.1.1/glc-uni-runtime).

```bash
git clone https://github.com/Tsotchke-Corporation/GeoRefine.git
cmake -S GeoRefine/glc-uni-runtime -B build-glc-uni-cuda \
  -DGLC_UNI_BUILD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"
cmake --build build-glc-uni-cuda -j
```

## Cryptographic Verification

Every file in this repository is recorded with its SHA-256 digest in `SHA256SUMS` and `trackb_glcu_pack_receipt.json`.

- Bundle SHA-256: `d0f82755b126a09cb42d15780c842bfd4ed8bd58a9ba90c165509a6edbaa8052`
- Container (`TrackB_Lossless_63of63_BW16_5p5bpw_multimodal.glcu`) SHA-256: `b9395c288199fc6c24624fe2c7238b2cc99f54f07fc6c1ba06ce9c3f818eeb85`
- Index (`glc_uni_index.json`) SHA-256: `4fab1c0e2eecb721e96323687989fedd2be40f77eabe25f0845b3cb0d2511272`

Run the following command to verify all repository files locally before loading the archive.

```bash
sha256sum -c SHA256SUMS
```

## Selenite Release Tiers

Tsotchke Corporation organizes compressed releases under the naming convention `Selenite-{Parent}-{Tier}`.

- `Clear`: Bit-exact lossless restoration of the parent model via GeoRefine Context codec v2 (`BCTX`/`PPCX`) ([Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear), `36.314 GB`, `1.530696x` smaller; [Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear), `36.320 GB`, `1.530448x` smaller).
- `Facet`: `63 of 63` FP32 SAE-certified and formally witnessed `.glcu` (`BW16`) compression (this release).
- `Focal`: Compact, surgically weakpoint-repaired, and constitutionally aligned checkpoint targeting local and edge hardware.
- `Prism`: Native non-Euclidean mixed-curvature `qLLM` architecture.

## License

This checkpoint is released under the Apache 2.0 license, inherited from `Qwen/Qwen3.8-27B`.

---

## Explore the Full Selenite Lossless Series by Tsotchke Corporation

- **[Selenite-Qwen4-35B-A3B Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen4-35b-a3b-6b21835578928de6f579d9d7)** — 100% bit-exact BF16 Clear & Heretic Abliterated (`0/100` refusals, `KL = 0.1727`, all `31` MTP heads preserved, fits 1× 96 GB GPU)
- **[Selenite-Qwen3.8-27B Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-6b2183548286e6dede91dad6)** — Bit-Exact Clear + SAE-Certified Lossless Facet (`BW16-Pack6`, `48+ tok/s` on 1× 24 GB GPU w/ `MTP=3`)
- **[Selenite Clear — Bit-Exact Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-clear-bit-exact-lossless-6b218353034ac9b7321ed056)** · **[Selenite Facet — Certified Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-facet-certified-lossless-6b2183537564a803f36f1af0)**
