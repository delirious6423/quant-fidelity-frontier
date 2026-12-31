---
license: other
pipeline_tag: text-generation
library_name: mlx
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
  - mlx
  - aquaduck
  - qwen
  - qwen3
  - conversational
  - layer-shards
---

# Model Card for aquaduck/Qwen3.8-Flash-Next-MLX
Pinned 3bit MLX of Qwen3.8-Flash-Next (`qwen/qwen3.8-flash-next`), plus midpoint layer shards for staged / multi-node loading (aqd mlx-package-v1).
The shard files are not a new quantization. They are contiguous midpoint packages cut from the full 3bit MLX in this repo.

## Model lineage
Qwen/Qwen3.8-Flash-Next
  └── 3bit MLX + midpoint shards → aquaduck/Qwen3.8-Flash-Next-MLX (this repo)
- Base weights: https://huggingface.co/Qwen/Qwen3.8-Flash-Next (other)
- Quantization source: https://huggingface.co/Qwen/Qwen3.8-Flash-Next (tag 3bit)
- This repo: full 3bit MLX (`model-00001-of-00016.safetensors`) and midpoint MLX shards

## Model Details

| | |
|---|---|
| Model id | `qwen/qwen3.8-flash-next` |
| Quantization | 3bit |
| Parameters | 180B |
| Native context | 262,144 tokens |
| License | other |
| Base model | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| Ingest MLX | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |

### Model Description
- Hosted by: Aquaduck (hosting and layer packaging only; base model by Qwen Team / Alibaba Cloud; MLX quant by mlx-lm)
- Shared by: Aquaduck AI
- Model type: Causal language model (Qwen3.8-Flash-Next), MLX 3bit
- Language(s): Multilingual (same as base)
- License: other (inherits from Qwen/Qwen3.8-Flash-Next)
- Finetuned from model: N/A — not a fine-tune
- Derived from: Qwen/Qwen3.8-Flash-Next ← Qwen/Qwen3.8-Flash-Next

### Model Sources
- Base model card: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- Quantized MLX source: https://huggingface.co/Qwen/Qwen3.8-Flash-Next

## Files
| File | Role | Approx. size |
|------|------|--------------|
| `model-00001-of-00016.safetensors` | Full-model MLX (3bit) | ~80.72 GB |
| `layers-0-13/model.safetensors` | Split shard (layers 0–12) | ~40.67 GB |
| `layers-13-48/model.safetensors` | Split shard (layers 13–47) | ~40.33 GB |
- Total layers: 48
- Valid split boundaries: 13
Filenames use exclusive end indices (layers-{start}-{endExclusive}/model.safetensors).

## Uses

### Direct Use
- **Full `model-00001-of-00016.safetensors`:** standard single-file 3bit MLX (mlx-lm-compatible). Use this for single-node / local runs.
- **`layers-*-*/model.safetensors`:** aqd staged loading only. These are not drop-in complete models for stock mlx-lm.
Use the base model’s chat template (including thinking / instruct modes as documented on the base model card); other formats will not work correctly.

### Out-of-Scope Use
- Expecting any one shard to run as a complete model
- Treating this repo as a new training run or re-quant
- Uses prohibited by the other license or the base model’s model card guidance

## Bias, Risks, and Limitations
Same capabilities, biases, and risks as Qwen/Qwen3.8-Flash-Next. 3bit quantization can degrade quality vs. the original higher-precision releases. Layer sharding does not change weights beyond packaging.

### Recommendations
Follow the base model’s docs for chat template, thinking vs instruct modes, and sampling. Prefer `model-00001-of-00016.safetensors` in this repo when you do not need staged loading.

## How to Get Started
These files are meant to be loaded by a compatible client, like the **Aquaduck CLI** or **Aquaduck Desktop App**.

Download the latest version at [aquaduck.ai/download](https://aquaduck.ai/download)

## Training Details
No training. Weights come from Qwen Team / Alibaba Cloud; 3bit MLX from Qwen/Qwen3.8-Flash-Next; this repo hosts that MLX and (when split) packages it into midpoint layer shards.

## Evaluation
No separate evals for the hosted MLX or shards. See Qwen/Qwen3.8-Flash-Next.

## Technical Specifications
- Architecture: Qwen3.8-Flash-Next (~180B params, GQA (24 Q / 2 KV heads), 48 layers, hidden dim 2560)
- Quantization: 3bit
- Packaging: pinned full 3bit MLX; optional aqd midpoint shards (`layers-{start}-{endExclusive}/model.safetensors`)
- Package format: mlx-package-v1
- Split: 2 stages at layer 13 (maxStages: 2)

## Citation
```bibtex
@misc{qwen38flashnext,
    title  = {Qwen3.8-Flash-Next},
    author = {Qwen Team / Alibaba Cloud},
    year   = {2026},
    url    = {https://huggingface.co/Qwen/Qwen3.8-Flash-Next}
}
```

Credit:
- The MLX quantization source (https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- mlx-lm (https://github.com/ml-explore/mlx-lm) for MLX support

## Attribution

Quantized MLX ingested from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). Original weights: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). Redistributed under the base model's license.

Hosted by [Aquaduck](https://huggingface.co/aquaduck).

## Model Card Contact
Aquaduck AI — https://huggingface.co/aquaduck
