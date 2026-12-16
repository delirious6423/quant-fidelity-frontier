---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
library_name: mlx
pipeline_tag: image-text-to-text
tags:
- mlx
- oq
- quantized
- omlx
- mtp
- speculative-decoding
- apple-silicon
- qwen3_5
---

# Qwen3.8-27B-mlx-oQ8-fp16-mtp

oQ8 MLX build of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with FP16 sensitive layers and MTP speculative decoding support for Apple Silicon.

Quantized using [oQ](https://github.com/jundot/omlx) (oMLX v0.6.0.dev1) mixed-precision quantization.

## Quantization details

- **Model type**: `qwen3_5`
- **Bits**: 8
- **Group size**: 64
- **Format**: MLX safetensors
- **Precision profile**: oQ8 mixed-precision with FP16 sensitive/MTP layers
- **MTP**: 1 next-token prediction layer enabled (`num_nextn_predict_layers: 1`)

## Usage

Built for [oMLX](https://github.com/jundot/omlx) on Apple Silicon.
Supports native Lightning-MTP speculative decoding in [oMLX](https://github.com/jundot/omlx).

```bash
hf download georgeis55/Qwen3.8-27B-mlx-oQ8-fp16-mtp --local-dir ./Qwen3.8-27B-mlx-oQ8-fp16-mtp
```
