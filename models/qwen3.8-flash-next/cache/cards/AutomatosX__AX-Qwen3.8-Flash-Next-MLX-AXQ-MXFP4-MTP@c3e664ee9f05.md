---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
library_name: mlx
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- mlx
- apple-silicon
- quantized
- mixed-precision
- axquant
- axq
- development
- qwen4-exp
- MXFP4
- mtp
- vision
---

# AX-Qwen3.8-Flash-Next-MLX-AXQ-MXFP4-MTP — 5.51 BPW measured main

An **AXQuant (AXQ)** mixed-precision MLX checkpoint for Apple Silicon, converted directly from
the BF16 source model. The language path is quantized while the multi-token-prediction (MTP) head and vision tower are preserved at BF16 in the checkpoint (or a bound sidecar when present).

> **Development evidence — not a certified AXQuant release.** This package has conversion and
> artifact-integrity records, but it does not publish measured quality, long-context, kernel-speed,
> or MTP-speed evidence. Do not interpret the AXQ product label as a benchmark claim.


## Model details

| Property | Value |
| --- | --- |
| Base model | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) |
| Source revision | `de4b8e4d43b917e7706784d8bb445c9af86a3540` |
| Product family | `qwen4-exp` |
| Source architecture | `Qwen4ExpForConditionalGeneration` (mixture of experts (MoE)); text path optimized |
| Main-model parameters | 177.39B logical parameters |
| Quantizer | AXQuant `3.0.1` |
| Hub budget class | `MXFP4` |
| Storage formats | `MXFP4, MXFP8, BF16` |
| Planned storage-adjusted BPW | 5.6596 |
| Measured main-model BPW | 5.5076 |
| Measured total BPW, including MTP | **5.6596** |
| Safetensors weight size | 127.34 GB |
| Approximate complete download | 127.37 GB |
| Configured maximum context | 262,144 tokens; practical limits depend on unified memory |
| Primary MLX runtime | MLX-VLM |
| AX Engine native execution | Native manifest included; execution still requires a runtime check |
| MTP present | `True` |
| Vision present | `True` |
| Audio present | `False` |

This repository contains MLX Safetensors. It does **not** contain PyTorch or GGUF weights.

## Choosing an AXQ pack

This family publishes MXFP4 and MXFP8 packs. Both use the same role policy at different
block formats. Protected tensors stay at higher precision, so measured BPW is the figure to
compare.


| Sibling | Intended trade-off |
| --- | --- |
| [MXFP8 sibling](https://huggingface.co/AutomatosX/AX-Qwen3.8-Flash-Next-MLX-AXQ-MXFP8-MTP) | Same AXQ role policy at the other MLX block format. Vision, MTP, norms, and small PLE tensors stay BF16. |

See the [AutomatosX collections](https://huggingface.co/AutomatosX/collections)
for the family catalog, or the [complete index](https://huggingface.co/collections/AutomatosX/automatosx-mlx-model-catalog).

## Download

```bash
python -m pip install -U huggingface_hub
hf download AutomatosX/AX-Qwen3.8-Flash-Next-MLX-AXQ-MXFP4-MTP --local-dir ./AX-Qwen3.8-Flash-Next-MLX-AXQ-MXFP4-MTP
```

Allow at least 127.37 GB of free disk space. Pin the resulting Hub commit in reproducible
deployments rather than relying indefinitely on `main`.

## Run with MLX-VLM

```bash
python -m pip install -U mlx-vlm
python -m mlx_vlm.generate \
  --model AutomatosX/AX-Qwen3.8-Flash-Next-MLX-AXQ-MXFP4-MTP \
  --image ./image.png \
  --prompt "Describe this image." \
  --max-tokens 128 \
  --temperature 0.0
```

The protected vision tower and AXQ language decoder are loaded together by MLX-VLM. The artifact
records MLX `0.32.4`; runtime QA is reported separately from model-quality claims.

## Serve with AX Engine and MTP

After installing AX Engine, download the complete repository (see
[AXQuant](https://github.com/defai-digital/axquant) for conversion, certificates, and
model-card tooling) and serve the local directory:

```bash
ax-engine serve ./AX-Qwen3.8-Flash-Next-MLX-AXQ-MXFP4-MTP --port 31418
```

AX Engine is the authority for the AXQ runtime contract and native MTP sidecar.
This development package does not claim runtime speedups until identical-checkpoint benchmarks are
published. The artifact records AX Engine version `8.1.0`. Native
`model-manifest.json` status: included as `model-manifest.json`.


## Quantization layout

| Main-weight precision | Parameters | Share |
| --- | ---: | ---: |
| `MXFP4` | 123.73B | 68.74% |
| `MXFP8` | 52.57B | 29.20% |
| `BF16` | 3.70B | 2.05% |

- Storage formats: `MXFP4, MXFP8, BF16`; MXFP4 and MXFP8 use 32-weight blocks with one shared E8M0 scale.
- Group sizes used by quantized assignments: `32`.
- MTP sidecar: 31 tensors, 2.61B parameters, 5.21 GB, BF16.
- Vision sidecar: not included.
- Vision weights: protected BF16 in main shards.
- Optimization scope: `text-path`.
- Support tier: `convertible`.

BF16 sidecars, when present, are included in total download size. Their presence does not by itself
establish MTP acceleration or vision-language quality.

## Evidence and validation status

| Check | Status |
| --- | --- |
| Planning evidence | `architecture_prior` |
| Calibration | none; the allocation is based on architecture priors |
| Quantizer execution | 708/708 recorded module conversions succeeded; 0 fallbacks |
| AX Engine native manifest | included as `model-manifest.json` |
| Quality versus BF16 or uniform baselines | Not published; no quality-retention claim |
| MTP acceptance and speed | not measured; no MTP speedup claim |
| AX Engine kernel evidence | `unmeasured` |
| Vision-language quality | Not evaluated or claimed; vision tensors are preserved at BF16 |
| Speech-recognition quality | Not applicable |
| Long-context quality | 262,144-token capacity is config metadata, not a validated claim |
| Release certification | **Not certified**; formal AXQuant M0-M8 gates are not closed |

## Intended use and limitations

- Intended for local development and evaluation on Apple Silicon with MLX-compatible runtimes.
- No minimum unified-memory figure is claimed; loadability depends on model size, context length,
  KV-cache policy, runtime buffers, and other processes using unified memory.
- Architecture-prior allocation is not measured sensitivity. It must not be presented as measured
  model quality.
- MTP may be ignored outside AX Engine and its speedup is unmeasured for this exact checkpoint.
- Vision weights are preserved at BF16, but this release does not claim validated VLM quality.
- The configured context window can require substantially more memory as the KV cache grows.

- Upstream capabilities, limitations, biases, and responsible-use guidance still apply.

## Provenance and audit files

- [`axquant_manifest.json`](axquant_manifest.json): package identity, byte accounting, runtime
  contract, software versions, and file checksums.
- [`axquant_plan.json`](axquant_plan.json): per-tensor precision decisions and planning evidence.
- [`axquant_quantizer_execution.json`](axquant_quantizer_execution.json): conversion coverage and
  fallback records.
- [`axquant_runtime.json`](axquant_runtime.json): declared AX Engine and MLX compatibility metadata; runtime checks remain separate evidence.
- [`axquant_mtp_sidecar_manifest.json`](axquant_mtp_sidecar_manifest.json): MTP tensor provenance.
- [`model-manifest.json`](model-manifest.json): AX Engine native tensor manifest.

All published provenance uses repository-relative paths. Local source paths are stripped before
publication. The checkpoint was converted from BF16 rather than re-quantized from an OptiQ
artifact. If an OptiQ repository is published separately, it uses a different quantizer and
should not be assumed to have identical BPW or quality.

## License

This checkpoint follows the upstream Qwen Community License 1.0
([`LICENSE`](LICENSE)). Retain that license and its notices when redistributing
[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) derivatives. This pack is not Apache-2.0 licensed.
Read the included license for its terms and conditions.
