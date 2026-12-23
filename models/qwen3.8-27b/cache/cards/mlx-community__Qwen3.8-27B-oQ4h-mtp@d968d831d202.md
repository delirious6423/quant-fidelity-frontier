---
library_name: mlx
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- mlx
- oq
- oqh
- oqh-trellis
- quantized
- qwen3_5
- mtp
---

# Qwen3.8-27B-oQ4h-mtp

> [!IMPORTANT]
> This is an oQh checkpoint of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) in the **improved oQh trellis format (oQh v2)**, quantized with [oMLX 0.8.8](https://github.com/jundot/omlx/releases/tag/v0.8.8).
>
> **Requires oMLX 0.8.6rc2 or later.** Earlier oMLX versions cannot load this checkpoint.

## Quantization and Bit Distribution

Trellis codes across the 400 trellis tensors. Shares count tensors, regardless of size.

| Bits | Tensors | Share |
|---|---:|---:|
| 4-bit | 88 | 22% |
| 5-bit | 303 | 75.75% |
| 6-bit | 9 | 2.25% |
| **Total** | **400** | **100%** |

## Storage Breakdown

| Component | Storage |
|---|---:|
| Language backbone | 16.283 GB / 15.165 GiB |
| Vision encoder | 0.921 GB / 0.858 GiB |
| Multi-token prediction (MTP) head | 0.323 GB / 0.301 GiB |
| **Total** | **17.528 GB / 16.325 GiB** |

## License

Apache-2.0, following the source model. See [LICENSE](./LICENSE).
