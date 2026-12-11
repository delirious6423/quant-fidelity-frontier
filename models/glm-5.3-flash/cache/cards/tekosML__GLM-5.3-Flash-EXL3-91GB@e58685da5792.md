---
base_model: zai-org/GLM-5.3-Flash
library_name: exllamav3
license: mit
tags:
  - exl3
  - exllamav3
  - quantized
  - moe
  - glm
  - vision
  - dgx-spark
---

# GLM-5.3-Flash — Native EXL3 (91 GB, Mixed-K2/K3 + Vision + MTP)

Native EXL3 quantization of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) compressed **3.36×** from **306 GiB** down to **91.02 GiB** — including **lossless FP16 vision** and **3-bit MTP**, built to fit a single **NVIDIA DGX Spark (128 GB)** (or any 96–128 GB multi-GPU rig).

## What's Inside (`91.02 GiB`, `2.32 bpw` avg)

- **Dense layers (`L0–L2`), all attention, `shared_experts`, and `lm_head`:** `6-bit` (`lm_head` **41.4 dB** SQNR)
- **10 critical MoE layers (`L3–L5, L15, L18, L22, L26, L30, L43, L44`):** `3-bit` (**40.9 dB** mean SQNR)
- **Remaining 32 MoE layers:** `2-bit` (**37.1 dB** mean SQNR)
- **MTP (`L45`):** `3-bit` · **Embeddings:** Lossless `BF16` · **Vision tower:** Lossless `FP16` (`347` tensors)
- **All 45 decoder layers:** **`38.69 dB`** mean SQNR (**`99.81%`** mean cosine similarity)
- **Drop-in integer EXL3 (`2/3/6-bit`, `mul1` codebook)** — works directly with stock ExLlamaV3.

## Quick Benchmark (1× DGX Spark GB10, Stock ExLlamaV3)

| Context | Prefill | Decode (no MTP) | Decode (3-bit MTP) | VRAM Loaded |
|---:|---:|---:|---:|---:|
| 1K | `473 tok/s` | `18.5 tok/s` | `21.5 tok/s` *(fresh code)* | `89.6 GiB` *(text)* |
| 4K | `671 tok/s` | `17.8 tok/s` | **`33.9 tok/s`** *(4K code)* | `92.6 GiB` *(+ MTP)* |
| 8K | `1,275 tok/s` | `18.1 tok/s` | — | `93.5 GiB` *(+ MTP + Vision)* |
| 16K | **`1,320 tok/s`** | `17.8 tok/s` | — | Load time: **`41.2s`** |

## Quick Start (ExLlamaV3)

```python
from exllamav3 import Config, Model, Cache, Tokenizer, Generator

model_dir = "path/to/GLM-5.3-Flash-EXL3-91GB"
config = Config.from_directory(model_dir)
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=32768, max_history=4)
model.load()

# Optional 3-bit MTP speculative decoding
draft = Model.from_config(config, component="mtp")
draft_cache = Cache(draft, max_num_tokens=32768, max_history=4)
draft.load()

tokenizer = Tokenizer.from_config(config)
gen = Generator(model=model, cache=cache, draft_model=draft, draft_cache=draft_cache, tokenizer=tokenizer)
```
