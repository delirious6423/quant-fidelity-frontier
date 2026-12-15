---
library_name: xinfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
  - xinfer
  - xinfer-v1
  - qwen4exp
  - moe
  - mtp
  - cuda
  - rtx-5080
  - blackwell
  - directstorage
---

# Qwen3.8-Flash-Next-Xinfer

Pre-quantized and packed native `.xinfer` v1 artifact of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) built for Windows 11 + NVIDIA RTX 5080 (16 GB VRAM) + 32 GB+ system RAM + NVMe SSD using [Xinfer](https://github.com/Judge-M/Xinfer).

Distributes `108.45 GB` (`101.00 GiB`) across `< 4 GB` `.xinfer` v1 shards with raw 4K-aligned Disk-PLE tables streamed on demand via Microsoft DirectStorage 1.4.0.

## Hardware Requirements & Verified RTX 5080 Performance

- **GPU:** NVIDIA RTX 5080 (Blackwell `sm_120`, 16 GB VRAM) or higher
- **System RAM:** 32 GB recommended (`HostExperts` + Host L2 MoE cache)
- **Storage:** ~105 GiB free on NVMe SSD (`--expert-stripe` supported across multiple NVMe drives)
- **OS / Runtime:** Windows 11 x64 + [Xinfer](https://github.com/Judge-M/Xinfer)
- **Verified RTX 5080 Performance:**
  - Coding (`384` tok): **`73.8 tok/s` decode** (`174.0 tok/s` prefill, `68.4%` MTP acceptance, `2.36 tok/round`)
  - Verbatim Copy (`97` tok): **`83.9 tok/s` decode** (`334.9 tok/s` prefill, `97.0%` acceptance, `2.94 tok/round`)

## Files & Shards

| Shard | Size (bytes) |
|---|---:|
| `qwen3_8_flash_next.xinfer` | 3,993,579,520 |
| `qwen3_8_flash_next.xinfer.part-0001` | 3,995,881,472 |
| `qwen3_8_flash_next.xinfer.part-0002` | 3,997,335,552 |
| `qwen3_8_flash_next.xinfer.part-0003` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0004` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0005` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0006` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0007` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0008` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0009` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0010` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0011` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0012` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0013` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0014` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0015` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0016` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0017` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0018` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0019` | 3,996,762,112 |
| `qwen3_8_flash_next.xinfer.part-0020` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0021` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0022` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0023` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0024` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0025` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0026` | 3,992,981,504 |
| `qwen3_8_flash_next.xinfer.part-0027` | 623,382,528 |

## Embedded Xinfer Metadata

- **Format:** `xinfer-v1`
- **Recommended Preset:** `16GB + 32GB MoE Offload`
- **Components:** `text`, `vision`, `mtp`
- **Conversion Recipe:** `qwen3_8_flash_next`

## Quick Start

```powershell
hf download Xinfer/Qwen3.8-Flash-Next-Xinfer --local-dir C:\AI\models\Qwen3.8-Flash-Next-Xinfer

xinfer.exe C:\AI\models\Qwen3.8-Flash-Next-Xinfer\qwen3_8_flash_next.xinfer `
  --kv-dtype fp8 `
  --max-context 32768 `
  --memory-headroom 256MiB `
  --vram-past-budget --embedding-host `
  --spec mtp --draft-tokens 2 `
  --ngram-draft-tokens 8 --ngram-min-match 6 `
  --route-prior 3.5 --route-tail-skip 2 `
  --prompt "Write a clean C++17 MPSC ring buffer."
```

## Attribution & License

- **Upstream Model:** [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- **Runtime & Converter:** [Xinfer](https://github.com/Judge-M/Xinfer) (built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer))
- **License:** Apache-2.0 in accordance with upstream model license.
