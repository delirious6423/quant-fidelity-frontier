---
library_name: xinfer
pipeline_tag: image-text-to-text
inference: false
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
tags:
  - xinfer
  - xinfer-v1
  - glm5next
  - moe
  - mtp
  - cuda
  - blackwell
  - directstorage
---

# GLM-5.3-Flash-Xinfer

Pre-quantized and packed native `.xinfer` v1 artifact of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (hybrid KDA/MLA MoE) packaged into `< 4 GB` shards for Windows [Xinfer](https://github.com/Judge-M/Xinfer) + Microsoft DirectStorage 1.4.0.

Distributes `190.82 GB` (`177.71 GiB`) across `48` `< 4 GB` `.xinfer` v1 shards (`1,443 / 12,128` DirectStorage Zstd chunks).

## Hardware Requirements

- **GPU:** NVIDIA Blackwell/Ada GPU with >= 24 GB VRAM (note: `GLM5Next` offloaded MoE cache exceeds 16 GB single-card VRAM even with `--embedding-host --kv-dtype fp8`)
- **System RAM:** 32 GB+ recommended
- **Storage:** ~182 GiB free on NVMe SSD (`--expert-stripe` supported across multiple NVMe drives)
- **OS / Runtime:** Windows 11 x64 + [Xinfer](https://github.com/Judge-M/Xinfer)

## Files & Shards

| Shard | Size (bytes) |
|---|---:|
| `glm5_3_flash.xinfer` | 3,996,639,232 |
| `glm5_3_flash.xinfer.part-0001` | 3,987,767,296 |
| `glm5_3_flash.xinfer.part-0002` | 3,992,358,912 |
| `glm5_3_flash.xinfer.part-0003` | 3,984,760,832 |
| `glm5_3_flash.xinfer.part-0004` | 3,992,920,064 |
| `glm5_3_flash.xinfer.part-0005` | 3,995,148,288 |
| `glm5_3_flash.xinfer.part-0006` | 3,998,765,056 |
| `glm5_3_flash.xinfer.part-0007` | 3,998,470,144 |
| `glm5_3_flash.xinfer.part-0008` | 3,999,313,920 |
| `glm5_3_flash.xinfer.part-0009` | 3,999,465,472 |
| `glm5_3_flash.xinfer.part-0010` | 3,998,629,888 |
| `glm5_3_flash.xinfer.part-0011` | 3,998,355,456 |
| `glm5_3_flash.xinfer.part-0012` | 3,998,355,456 |
| `glm5_3_flash.xinfer.part-0013` | 3,999,117,312 |
| `glm5_3_flash.xinfer.part-0014` | 3,998,375,936 |
| `glm5_3_flash.xinfer.part-0015` | 3,998,068,736 |
| `glm5_3_flash.xinfer.part-0016` | 3,999,313,920 |
| `glm5_3_flash.xinfer.part-0017` | 3,998,068,736 |
| `glm5_3_flash.xinfer.part-0018` | 3,998,494,720 |
| `glm5_3_flash.xinfer.part-0019` | 3,999,014,912 |
| `glm5_3_flash.xinfer.part-0020` | 3,998,728,192 |
| `glm5_3_flash.xinfer.part-0021` | 3,998,121,984 |
| `glm5_3_flash.xinfer.part-0022` | 3,999,461,376 |
| `glm5_3_flash.xinfer.part-0023` | 3,984,756,736 |
| `glm5_3_flash.xinfer.part-0024` | 3,985,461,248 |
| `glm5_3_flash.xinfer.part-0025` | 3,984,769,024 |
| `glm5_3_flash.xinfer.part-0026` | 3,984,379,904 |
| `glm5_3_flash.xinfer.part-0027` | 3,999,449,088 |
| `glm5_3_flash.xinfer.part-0028` | 3,998,322,688 |
| `glm5_3_flash.xinfer.part-0029` | 3,998,162,944 |
| `glm5_3_flash.xinfer.part-0030` | 3,997,736,960 |
| `glm5_3_flash.xinfer.part-0031` | 3,997,302,784 |
| `glm5_3_flash.xinfer.part-0032` | 3,998,240,768 |
| `glm5_3_flash.xinfer.part-0033` | 3,998,142,464 |
| `glm5_3_flash.xinfer.part-0034` | 3,997,097,984 |
| `glm5_3_flash.xinfer.part-0035` | 3,997,429,760 |
| `glm5_3_flash.xinfer.part-0036` | 3,997,614,080 |
| `glm5_3_flash.xinfer.part-0037` | 3,998,216,192 |
| `glm5_3_flash.xinfer.part-0038` | 3,997,323,264 |
| `glm5_3_flash.xinfer.part-0039` | 3,997,421,568 |
| `glm5_3_flash.xinfer.part-0040` | 3,997,106,176 |
| `glm5_3_flash.xinfer.part-0041` | 3,997,020,160 |
| `glm5_3_flash.xinfer.part-0042` | 3,996,880,896 |
| `glm5_3_flash.xinfer.part-0043` | 3,997,556,736 |
| `glm5_3_flash.xinfer.part-0044` | 3,999,596,544 |
| `glm5_3_flash.xinfer.part-0045` | 3,984,556,032 |
| `glm5_3_flash.xinfer.part-0046` | 3,987,210,240 |
| `glm5_3_flash.xinfer.part-0047` | 3,016,056,832 |

## Embedded Xinfer Metadata

- **Format:** `xinfer-v1`
- **Recommended Preset:** `16GB + 32GB MoE Offload`
- **Components:** `text`, `vision`, `mtp`
- **Conversion Recipe:** `glm5next`

## Attribution & License

- **Upstream Model:** [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT)
- **Runtime & Converter:** [Xinfer](https://github.com/Judge-M/Xinfer) (built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer))
- **License:** MIT in accordance with upstream model license.
