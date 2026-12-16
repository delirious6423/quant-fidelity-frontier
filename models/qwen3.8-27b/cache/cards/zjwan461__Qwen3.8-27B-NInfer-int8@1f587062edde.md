---
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
  - ninfer
  - qwen3.8
  - multimodal
  - speculative-decoding
  - dspine
  - dflash2
  - int8
  - cuda
  - rtx-4080
---

# Qwen3.8-27B — NInfer int8 (community build)

A **community** build of the Qwen3.8-27B int8 NInfer artifact, in one repository with the DFlash2
and DSpine drafts side by side. The engine, its artifact format and the quantization recipe belong
to [NInfer](https://github.com/Neroued/ninfer) (Neroued); this repository only redistributes
converted artifacts and is not affiliated with Alibaba, z-lab or Tencent.

Every `.ninfer` file here is a **NInfer artifact**: the native weight container of the NInfer
single-GPU inference engine. It is consumed by `ninfer.exe` / `ninfer-serve.exe`; it is **not** a
`transformers`, `safetensors` or `sglang` checkpoint, and no Python runtime can load it.

> [!IMPORTANT]
> **These weights only run with the engine built from
> [`zjwan461/ninfer-sm89-windows`](https://github.com/zjwan461/ninfer-sm89-windows), branch
> `main`.**

## Files

| File | What it is | Still supported by the current engine? |
|---|---|---|
| `qwen3_8_27b_a8.ninfer` (20.44 GB) | text + vision + mtp; DFlash2 draft is the artifact's MTP block | ✅ yes — `--spec dflash2` (default) |
| `qwen3_8_27b_dspine.ninfer` (20.64 GB) | **legacy layout**: text + vision + mtp + `dspine` embedded as a fourth component | ❌ no — the current engine wants the drafter as its own artifact; kept only for engines from before 2026-12 |
| `qwen3_8_27b_dspine-drafter.ninfer` (2.43 GB) | **current layout**: standalone DSpine drafter, its only component is `dspine` | ✅ yes — `--spec dspine --draft-model …` |
| `qwen3_8_27b_dspine-drafter.ninfer.conversion.json` | the drafter's conversion record | — |

`qwen3_8_27b_a8.ninfer` and the text/vision/mtp components inside `qwen3_8_27b_dspine.ninfer` are
the same int8 weights (SHA-256 `49bf76388e139defbe416c8cc0079abc1c78b59be2a41ff56ae960aeacf5fc19`).

## Running the DSpine draft (current engine)

```bat
ninfer-serve.exe qwen3_8_27b_a8.ninfer ^
  --spec dspine --draft-model qwen3_8_27b_dspine-drafter.ninfer --draft-tokens 15 ^
  --max-context 262144 --kv-dtype int8 --max-concurrency 2
```

`--draft-tokens` takes 1..15. The drafter was converted from
[`tencent/Qwen3.8-27B-DSpine-b16`](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)
revision `5f54174d` (`DFlashDraftModel`) with recipe `dspine_q8`; the target's token embedding and
output head stay in the target artifact and the engine derives the head-dependent table when it
loads the two together.

## Running without a draft (or with DFlash2)

```bat
ninfer-serve.exe qwen3_8_27b_a8.ninfer --max-context 262144 --kv-dtype int8 --max-concurrency 2
```

The DFlash2 draft is the artifact's own MTP block, so no `--draft-model` is needed.

## Checksums

See `SHA256SUMS`.
