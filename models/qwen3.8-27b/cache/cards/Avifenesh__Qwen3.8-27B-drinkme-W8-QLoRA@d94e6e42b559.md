---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: myron
tags:
- safetensors
- qlora
- peft
- text-classification
- w8
---

# Qwen3.8-27B W8 for classifier training

[Open in Colab](https://colab.research.google.com/github/avifenesh/myron/blob/main/experiments/qwen_style/colab.ipynb) · [Myron training recipe](https://github.com/avifenesh/myron/tree/main/experiments/qwen_style) · [Weight manifest](./drinkme.json)

Choose an **A100 40 GB**, `q38`, `packed` and 512 tokens. Supply `train.jsonl` and `valid.jsonl` with raw text and integer labels, for example `{"text":"A little late, perhaps.","label":3}`. Myron trains rank-16 PEFT LoRA and a new 18-class head. This download is a frozen text backbone. It contains no trained classifier, vision tower, language-model head or MTP weights.

## Memory and training

The download is **35.79 GiB**. Device weights occupy **33.41 GiB**. Keep the original BF16 token embedding on the host. I measured these optimizer steps on one A100-SXM4-40GB, using BF16 compute, FP32 adapters and head, and activation checkpointing.

| Batch × tokens | Peak allocated | Training tokens/s |
| --- | ---: | ---: |
| 1 × 512 | 34.55 GiB | 422 |
| 1 × 1,024 | 35.04 GiB | 810 |
| 1 × 2,048 | 36.03 GiB | 919 |
| 4 × 512 | 36.03 GiB | 953 |

Medians of five steps after two warmups per shape. The [A100 run](https://github.com/avifenesh/myron/blob/main/benchmarks/receipts/qwen_style/q38-a100-local-encode.jsonl) quantized locally. All 64 exported layer hashes match that run. All 162 trainable tensors had finite, nonzero gradients on step two. Saving, zeroing and reloading the adapter and head reproduced identical logits. This pack needs an A100-class GPU. On a physical L4, the separate lower-memory layout built from the original weights [trained at 512, 1,024 and 2,048 tokens](https://github.com/avifenesh/myron/blob/main/benchmarks/receipts/qwen_style/q38-l4-layout-l4.jsonl) with peaks of 19.28 to 20.75 GiB.

## Fidelity before training

On 36 held-out Gutenberg excerpts (18,432 positions), I measured **0.00024133 nats** for KL(BF16‖W8), **99.18%** top-1 agreement and **98.98% / 98.97% / 99.08%** top-5/10/128 overlap. Mean-pooled cosine was **0.999992**. A frozen nearest-centroid probe made the same predictions as BF16 on all 36 excerpts, with 20 correct. These are [measurements of the stored weights](https://github.com/avifenesh/myron/blob/main/benchmarks/receipts/qwen_style/q38-a100.json) on an RTX 5090 Laptop, not downstream accuracy. The [lower-memory layout](https://github.com/avifenesh/myron/blob/main/benchmarks/receipts/qwen_style/q38-l4.json) had 0.01567 KL. A [min/max W8 control](https://github.com/avifenesh/myron/blob/main/benchmarks/receipts/qwen_style/q38-a100-minmax.json) had slightly lower KL and higher top-5 overlap, but lower top-1 agreement.

## Local use

Install [Myron with its `quant` extra](https://github.com/avifenesh/myron/tree/main/experiments/qwen_style#quick-start) on Python 3.11 or newer, then run:

```bash
python -m myron.quant.affine.fetch q38 ./q38-w8
USE_HUB_KERNELS=NO myron train-style --model q38 --profile a100 --source ./q38-w8 \
  --train train.jsonl --validation valid.jsonl --length 512 --micro 1 \
  --accumulate 8 --rank 16 --out style-run
```

Keep `style-run/adapter/` with its label order and `classifier.safetensors`. Restore against the same pack. The [`drinkme-affine-text-v1` format](https://github.com/avifenesh/myron/blob/main/docs/quant/qwen-affine.md) stores unsigned W8 codes with an FP16 scale and offset per 16 MLP weights. Mixer projections stay BF16. Gradients pass through the frozen products to the adapters. Use the dedicated loader rather than `AutoModel`, bitsandbytes or an EXL3 reader.

The quantization code that was drinkme now lives in Myron as `myron.quant`. Loaded from that code on an A100, this pack gave the [same frozen-weight hash and validation result as before](https://github.com/avifenesh/myron/tree/main/benchmarks/receipts/quant/merge-gate-a100). Earlier revisions of this card point to the drinkme repository, which is archived read-only and still works.

Source: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0), revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. Modified to a text-only `drinkme-affine-text-v1` checkpoint. [Apache 2.0](./LICENSE).
