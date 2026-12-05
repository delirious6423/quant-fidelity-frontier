---
library_name: xinfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
  - xinfer
  - xinfer-v1
  - qwen3.8
  - multimodal
  - mtp
  - cuda
  - rtx-5080
  - blackwell
---

# Qwen3.8-27B-5080-Xinfer

Pre-quantized and packed native `.xinfer` v1 artifact of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) using the 16 GB RTX 5080 mixed Q3/Q4/Q5/Q8 recipe (`qwen3_8_27b_5080`, paired splits for K128 CUDA kernels), including Text, Vision, and MTP speculative decoding weights.

Built to fit comfortably inside a single 16 GB RTX 5080 with CUDA Graphs, MTP=3, and up to ~100K NVFP4 KV cache tokens (`--embedding-host`, `14.24 GB` / `13.26 GiB` total download).

## Hardware Requirements

- **GPU:** NVIDIA RTX 5080 (Blackwell `sm_120`, 16 GB VRAM)
- **System RAM:** 16 GB+ (`~797 MiB` pinned host embedding when `--embedding-host` is enabled)
- **Storage:** ~14.3 GB free
- **OS / Runtime:** Windows 11 x64 + [Xinfer](https://github.com/Judge-M/Xinfer) (`xinfer.exe`, `xinfer-serve.exe`, or `xinfer-swap.exe`)

## Files & Shards

Packed with `xinfer-pack.exe` into `< 4 GB` shards (`14,235,770,880` bytes total, `3 / 1290` DS14 Zstd chunks):

| Shard | Size (bytes) |
|---|---:|
| `qwen3_8_27b_5080.xinfer` | 3,989,606,400 |
| `qwen3_8_27b_5080.xinfer.part-0001` | 3,991,511,040 |
| `qwen3_8_27b_5080.xinfer.part-0002` | 3,988,963,328 |
| `qwen3_8_27b_5080.xinfer.part-0003` | 2,265,690,112 |

## Embedded Xinfer Metadata

- **Format:** `xinfer-v1`
- **Recommended Preset:** `16GB Blackwell Dense 27B`
- **Components:** `text`, `vision`, `mtp`
- **Conversion Recipe:** `qwen3_8_27b_5080`
- **Recommended Extra Args:** `--embedding-host --kv-dtype nvfp4 --linear-state-dtype bf16 --max-context 65536 --memory-headroom 256MiB --prefix-reuse`

## Quick Start

Download all shards into a local folder via Xinfer Desktop (**1-Click Install**) or Hugging Face CLI, then run `xinfer.exe` or `xinfer-serve.exe` (append `--spec mtp --draft-tokens 3` for MTP speculative decoding, and `--vision` for multimodal inputs):

```powershell
hf download Xinfer/Qwen3.8-27B-5080-Xinfer --local-dir C:\AI\models\Qwen3.8-27B-5080-Xinfer

xinfer.exe C:\AI\models\Qwen3.8-27B-5080-Xinfer\qwen3_8_27b_5080.xinfer `
  --embedding-host `
  --kv-dtype nvfp4 `
  --linear-state-dtype bf16 `
  --max-context 65536 `
  --memory-headroom 256MiB `
  --prefix-reuse `
  --spec mtp --draft-tokens 3 `
  --prompt "Explain prefill and decode in three sentences."
```

OpenAI-compatible server:

```powershell
xinfer-serve.exe qwen3_8_27b_5080.xinfer `
  --host 127.0.0.1 --port 8080 `
  --embedding-host `
  --kv-dtype nvfp4 `
  --linear-state-dtype bf16 `
  --max-context 65536 `
  --memory-headroom 256MiB `
  --prefix-reuse `
  --spec mtp --draft-tokens 3
```

## Attribution & License

- **Upstream Model:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)
- **Runtime & Converter:** [Xinfer](https://github.com/Judge-M/Xinfer) (built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer))
- **License:** Distributed under Apache-2.0 in accordance with the upstream model license.
