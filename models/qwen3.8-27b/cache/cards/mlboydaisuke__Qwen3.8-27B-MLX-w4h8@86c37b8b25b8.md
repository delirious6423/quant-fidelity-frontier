---
license: apache-2.0
library_name: mlx
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- mlx
- benchmark
---

# Qwen3.8-27B MLX w4h8

An MLX version of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for [edge-llm-bench](https://github.com/john-rocky/edge-llm-bench), which compares runtimes on the same model only when each runtime's file stores each weight group at the same number of bits.

Run it on an Apple silicon Mac with mlx-lm:

```
pip install mlx-lm==0.32.2
mlx_lm.generate --model mlboydaisuke/Qwen3.8-27B-MLX-w4h8 --prompt "Hello" --max-tokens 256 --chat-template-config '{"enable_thinking": false}'
```

Tested with mlx-lm 0.32.2 on an Apple M4 Max. The folder is 18.1 GB, so it does not fit in the memory of a Mac with 16 GB. It takes text only.

## Bits per weight group

| Weights | Bits |
|---|---|
| Every linear layer (body) | 4 |
| Token embedding | 8 |
| Output head | 8 |
| Small tensors such as norms (353) | bfloat16 |

Its quantization widths match those of `Qwen3.8-27B_mixed_int4.litertlm` in [litert-community/Qwen3.8-27B](https://huggingface.co/litert-community/Qwen3.8-27B) and of `Qwen3.8-27B/Qwen3.8-27B-Q4_0-head-emb-Q8_0.gguf` in [mlboydaisuke/edge-llm-bench-files](https://huggingface.co/mlboydaisuke/edge-llm-bench-files).

The LiteRT-LM file keeps 0.1% of its body weights in float32.

Two parts of the source model are not in this folder: its vision encoder and its multi-token prediction layer (the `mtp.` weights). mlx-lm 0.32.2 leaves both out when it loads the model.

## How it was made

From the files of Qwen/Qwen3.8-27B at revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0, with mlx-lm 0.32.2 (affine quantization):

```python
from huggingface_hub import snapshot_download
from mlx_lm import convert

src = snapshot_download("Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0",
                        local_dir="src")

def rule(path, module, config=None):
    if not hasattr(module, "to_quantized"):
        return False
    if "embed_tokens" in path or "lm_head" in path:
        return {"bits": 8, "group_size": 32}
    return {"bits": 4, "group_size": 32}

convert(src, mlx_path="Qwen3.8-27B-MLX-w4h8", quantize=True, q_bits=4, q_group_size=32,
        quant_predicate=rule)
```
