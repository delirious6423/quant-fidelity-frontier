---
license: apache-2.0
base_model:
- huihui-ai/Huihui-Qwen3.8-27B-abliterated
- Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
tags:
- transformers
- selenite
- georefine
- clear
- lossless-compression
- bit-exact
- bf16
- bctx
- ppcx
- multimodal
- abliterated
- custom-format
- qwen3_5
- text-generation
- conversational
- reasoning
- coding
- agentic
- qwen3
- qwen3.8
- qwen3.8-27b
- uncensored
- lossless
- bfloat16
- quantized
- vision
- vllm
- mlx
- llama-cpp
library_name: transformers
language:
- en
- zh
- multilingual
base_model_relation: quantized
---

# Selenite-Qwen3.8-27B-Abliterated-Clear

`Selenite-Qwen3.8-27B-Abliterated-Clear` (formerly `Qwen3.8-27B-GeoRefine-Context-abliterated`) is the **Clear-tier bit-exact lossless** checkpoint in the Selenite series, derived from `huihui-ai/Huihui-Qwen3.8-27B-abliterated` (revision `739e3c5b89849f6c238ce1e5b70008612ae42cdd`) using GeoRefine Context codec v2 (`GLC v2`) from Tsotchke Corporation. Decoding recovers every parent BF16 tensor bit for bit, including all retained text, vision-tower, and multi-token prediction (MTP) components, with zero quantization, zero pruning, and zero additional weight modification.

## Codec and Storage Measurements

The package uses the reversible `bitexact-predictive-context-package-v1` container (`BCTX` frames combined with reference-conditioned `PPCX` predictive frames), reducing total checkpoint storage by `19.266 GB` relative to the pinned BF16 parent while retaining all model frames, metadata, decoder source, licenses, and release evidence.

| Measurement | Value | Scope |
|---|---:|---|
| Pinned parent checkpoint | `55,586,059,962 bytes` (`55.586 GB`) | Complete pinned `huihui-ai/Huihui-Qwen3.8-27B-abliterated` at `739e3c5b89849f6c238ce1e5b70008612ae42cdd` |
| Complete compressed package | `36,320,115,845 bytes` (`36.320 GB`) | Model frames, metadata, decoder, licenses, and release evidence |
| Complete-package compression ratio | **1.530448x** | Verified against an exact minimum of `1.53x` |
| Restoration fidelity | Bit-exact BF16 | Every tensor and reconstructed safetensors shard hash verified |
| Retained modalities | Text, vision, and MTP | All parent weights, chat template, and license metadata in `package/model-assets.tar.xz` |

Checksums, decoder source, and release provenance accompany this repository.

## Download, Verify, and Restore

The Linux reference decoder uses Python 3.10 or newer, NumPy, and a C++17 compiler. Because weights are stored in compressed `BCTX`/`PPCX` frames rather than dense safetensors, ordinary `transformers.from_pretrained` cannot load the package directly. Download the repository and restore the bit-exact BF16 checkpoint to a new destination directory:

```sh
hf download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear \
  --local-dir ./selenite-qwen38-27b-abliterated-clear
python ./selenite-qwen38-27b-abliterated-clear/package/decoder/predictor_package.py verify \
  ./selenite-qwen38-27b-abliterated-clear/package
python ./selenite-qwen38-27b-abliterated-clear/package/decoder/predictor_package.py restore \
  ./selenite-qwen38-27b-abliterated-clear/package /data/new-parent-bf16
```

Restoration requires disk space for both the compressed package (`36.3 GB`) and the full restored BF16 parent (`55.6 GB`). The decoder verifies each tensor and the reconstructed safetensors shard hashes. Use a new destination directory. Once restored, the checkpoint can be loaded through the parent's supported Transformers architecture and original chat template.

## Scope and Limitations

This bit-exact `Clear`-tier release precedes the separate uncertified dynamically quantized phone models. Phone memory, latency, and accelerated serving measurements for this parent remain pending. The upstream publisher describes the parent model as abliterated; no universal zero-refusal claim has been established by these lossless compression checks.

The parent license and metadata are retained in `model-assets.tar.xz` within `package/`. GeoRefine codec source and release provenance accompany this model; see [Tsotchke-Corporation/GeoRefine](https://github.com/Tsotchke-Corporation/GeoRefine) for the open-source codec and runtime repositories.

## Selenite Release Tiers

Tsotchke Corporation organizes compressed releases under the naming convention `Selenite-{Parent}-{Tier}`.

- `Clear`: Bit-exact lossless restoration of the parent model via GeoRefine Context codec v2 (`BCTX`/`PPCX`), achieving `1.53x+` compression with zero quantization (this release; see also [Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear)).
- `Facet`: `63 of 63` FP32 SAE-certified and formally witnessed `.glcu` (`BW16`) compression ([Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet), `20.944 GB`, `2.6124x` smaller).
- `Focal`: Compact, surgically weakpoint-repaired, and constitutionally aligned checkpoint targeting local and edge hardware.
- `Prism`: Native non-Euclidean mixed-curvature `qLLM` architecture.

## License

This checkpoint retains the Apache 2.0 license inherited from `huihui-ai/Huihui-Qwen3.8-27B-abliterated` and `Qwen/Qwen3.8-27B`.

---

## Explore the Full Selenite Lossless Series by Tsotchke Corporation

- **[Selenite-Qwen4-35B-A3B Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen4-35b-a3b-6b21835578928de6f579d9d7)** — 100% bit-exact BF16 Clear & Heretic Abliterated (`0/100` refusals, `KL = 0.1727`, all `31` MTP heads preserved, fits 1× 96 GB GPU)
- **[Selenite-Qwen3.8-27B Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-6b2183548286e6dede91dad6)** — Bit-Exact Clear + SAE-Certified Lossless Facet (`BW16-Pack6`, `48+ tok/s` on 1× 24 GB GPU w/ `MTP=3`)
- **[Selenite Clear — Bit-Exact Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-clear-bit-exact-lossless-6b218353034ac9b7321ed056)** · **[Selenite Facet — Certified Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-facet-certified-lossless-6b2183537564a803f36f1af0)**
