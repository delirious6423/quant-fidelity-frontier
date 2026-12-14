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

Routed NVFP4 MoE experts are stored uncompressed so Xinfer streams them directly from NVMe via `MappedHost` without needing `160+ GiB` of host RAM.

Distributes `191.28 GB` (`178.14 GiB`) across `89` `< 4 GB` `.xinfer` v1 shards (`225 / 12,130` DirectStorage Zstd chunks).

## Hardware Requirements

- **GPU:** NVIDIA Blackwell/Ada GPU with >= 16 GB VRAM (verified on RTX 5080 16 GB with `--vram-past-budget --embedding-host --kv-dtype fp8 --max-context 4096 --memory-headroom 256MiB --spec none`; MTP is automatically skipped by `--spec auto` on GPUs < 18 GB)
- **System RAM:** 32 GB+ recommended (routed experts stream from NVMe via `MappedHost`)
- **Storage:** ~180 GiB free on NVMe SSD (`--expert-stripe` supported across multiple NVMe drives)
- **OS / Runtime:** Windows 11 x64 + [Xinfer](https://github.com/Judge-M/Xinfer)

## Recommended RTX 5080 (16 GB) Launch Command

```powershell
xinfer.exe --model glm5_3_flash.xinfer --vram-past-budget --embedding-host --kv-dtype fp8 --max-context 4096 --memory-headroom 256MiB --spec none
```

## Embedded Xinfer Metadata

- **Format:** `xinfer-v1`
- **Recommended Preset:** `16GB + 32GB MoE Offload`
- **Components:** `text`, `vision`, `mtp`
- **Conversion Recipe:** `glm5next`

## Files & Shards

| Shard | Size (bytes) |
|---|---:|
| `glm5_3_flash.xinfer` | 3,996,639,232 |
| `glm5_3_flash.xinfer.part-0001` | 3,987,767,296 |
| `glm5_3_flash.xinfer.part-0002` | 3,992,358,912 |
| `glm5_3_flash.xinfer.part-0003` | 3,984,760,832 |
| `glm5_3_flash.xinfer.part-0004` | 3,992,920,064 |
| `glm5_3_flash.xinfer.part-0005` | 2,811,592,704 |
| `glm5_3_flash.xinfer.part-0006` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0007` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0008` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0009` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0010` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0011` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0012` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0013` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0014` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0015` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0016` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0017` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0018` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0019` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0020` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0021` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0022` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0023` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0024` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0025` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0026` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0027` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0028` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0029` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0030` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0031` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0032` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0033` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0034` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0035` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0036` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0037` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0038` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0039` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0040` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0041` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0042` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0043` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0044` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0045` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0046` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0047` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0048` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0049` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0050` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0051` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0052` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0053` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0054` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0055` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0056` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0057` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0058` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0059` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0060` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0061` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0062` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0063` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0064` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0065` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0066` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0067` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0068` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0069` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0070` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0071` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0072` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0073` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0074` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0075` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0076` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0077` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0078` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0079` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0080` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0081` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0082` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0083` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0084` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0085` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0086` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0087` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0088` | 1,358,962,688 |

## Attribution & License

- **Upstream Model:** [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT)
- **Runtime & Converter:** [Xinfer](https://github.com/Judge-M/Xinfer) (built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer))
- **License:** MIT in accordance with upstream model license.
