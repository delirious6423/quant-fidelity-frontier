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
  - dflash2
  - cuda
  - blackwell
  - directstorage
---

# GLM-5.3-Flash-Xinfer

Pre-quantized and packed native `.xinfer` v1 artifact of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (hybrid KDA/MLA MoE) packaged with the `glm5next_5080` recipe (`NVFP4` routed MoE experts, `Q4`/`Q5` dense & attention projections, `Q5` output head, and quantized `dflash2` draft head) into `< 4 GB` shards for Windows [Xinfer](https://github.com/Judge-M/Xinfer) + Microsoft DirectStorage 1.4.0.

Routed NVFP4 MoE experts are stored uncompressed so Xinfer streams them seamlessly across tiered VRAM cache (`~5.84 GiB` on RTX 5080), Host RAM L2 cache, and NVMe (`MappedHost`) without needing `160+ GiB` of system RAM.

Distributes `188.65 GB` (`175.70 GiB`) across `88` `< 4 GB` `.xinfer` v1 shards (`47 / 11,985` DirectStorage Zstd chunks).

## Hardware Requirements & Verified RTX 5080 Performance

- **GPU:** NVIDIA Blackwell/Ada GPU with >= 16 GB VRAM (verified on RTX 5080 16 GB: `6.65 GiB` GPU weights, `5.84 GiB` VRAM expert cache, `904.0 MiB` FP8 KV cache / ~13.6k tokens)
- **System RAM:** 32 GB+ recommended (`HostExperts` + Host L2 MoE cache)
- **Storage:** ~180 GiB free on NVMe SSD (`--expert-stripe` supported across multiple NVMe drives)
- **OS / Runtime:** Windows 11 x64 + [Xinfer](https://github.com/Judge-M/Xinfer)
- **Verified RTX 5080 Decode (`--spec dflash2 --draft-tokens 1 --ngram-draft-tokens 7 --ngram-min-match 6 --route-prior 0.75 --route-tail-skip 2`):** `11.7 tok/s` coding decode (`17.4 tok/s` prefill, `77.3%` DFlash2 acceptance)

## Recommended RTX 5080 (16 GB) Launch Command

```powershell
xinfer.exe glm5_3_flash.xinfer `
  --vram-past-budget --embedding-host --kv-dtype fp8 `
  --max-context 8192 --memory-headroom 256MiB `
  --spec dflash2 --draft-tokens 1 `
  --ngram-draft-tokens 7 --ngram-min-match 6 `
  --route-prior 0.75 --route-tail-skip 2
```

## Embedded Xinfer Metadata

- **Format:** `xinfer-v1`
- **Recommended Preset:** `16GB + 32GB MoE Offload`
- **Components:** `text`, `vision`, `mtp`, `dflash2`
- **Conversion Recipe:** `glm5next_5080`

## Files & Shards

| Shard | Size (bytes) |
|---|---:|
| `glm5_3_flash.xinfer` | 3,714,973,696 |
| `glm5_3_flash.xinfer.part-0001` | 3,998,969,856 |
| `glm5_3_flash.xinfer.part-0002` | 3,999,956,992 |
| `glm5_3_flash.xinfer.part-0003` | 3,992,920,064 |
| `glm5_3_flash.xinfer.part-0004` | 3,314,909,184 |
| `glm5_3_flash.xinfer.part-0005` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0006` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0007` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0008` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0009` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0010` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0011` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0012` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0013` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0014` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0015` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0016` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0017` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0018` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0019` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0020` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0021` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0022` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0023` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0024` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0025` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0026` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0027` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0028` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0029` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0030` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0031` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0032` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0033` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0034` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0035` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0036` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0037` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0038` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0039` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0040` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0041` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0042` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0043` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0044` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0045` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0046` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0047` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0048` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0049` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0050` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0051` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0052` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0053` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0054` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0055` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0056` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0057` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0058` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0059` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0060` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0061` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0062` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0063` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0064` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0065` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0066` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0067` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0068` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0069` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0070` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0071` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0072` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0073` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0074` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0075` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0076` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0077` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0078` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0079` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0080` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0081` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0082` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0083` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0084` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0085` | 1,358,966,784 |
| `glm5_3_flash.xinfer.part-0086` | 2,717,921,280 |
| `glm5_3_flash.xinfer.part-0087` | 2,479,554,560 |

## Attribution & License

- **Upstream Model:** [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT)
- **DFlash2 Draft:** [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
- **Runtime & Converter:** [Xinfer](https://github.com/Judge-M/Xinfer) (built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer))
- **License:** MIT in accordance with upstream model license.
