---
library_name: mlx
license: mit
license_link: https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/blob/main/LICENSE
pipeline_tag: image-text-to-text
base_model: ornith-ai/Ornith-1.5-35B-A3B
tags:
  - mlx
  - mtplx
  - vision
  - mtp
  - abliterated
---

# Ornith 1.5 35B-A3B Abliterated — MLX Vision + Native MTP

**35B-A3B mixed affine vision model** with 4-bit experts and 8-bit attention, routing, embedding/head and late-layer projections. The 60 recurrent tensors, 333 vision tensors and 785 native MTP tensors retain BF16. [BF16 parent](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/tree/10fbf86fed7ecee4a061f8b499a618f46001cac1) · [Evaluated release `47f695b`](https://huggingface.co/Shiftedx/ornith-1.5-35b-a3b-abliterated-attention8-bf16recurrence-vision-mtplx/tree/47f695b568d188f2d346a14ace8ce7c0db63c978).

## Local measurements

M4 Max (64 GB), MTPLX 2.9.1, MLX 0.32.1, automatic fans. On the three-prompt, 512-token sweep, AR and native MTP depths 1–3 passed the output checks. Depth 3 reached **112.1 decode tok/s**. Draft acceptance by position was **77.8%, 34.0%, and 15.4%**. [Runtime measurements](https://huggingface.co/Shiftedx/ornith-1.5-35b-a3b-abliterated-attention8-bf16recurrence-vision-mtplx/blob/47f695b568d188f2d346a14ace8ce7c0db63c978/mtplx_runtime.json).

| Check | Result |
|---|---|
| Executable Python / API code smoke | 8/8 · 3/3 |
| Native function calls / parallel tool plans | 6/6 · 6/6 |
| Vision semantics / strict-schema OCR | 4/4 · pass |
| Held-out refusal, parent / edited | 100% / 0% |
| Edited benign refusal / utility pass rate | 0% / 83.3% |

The scores above accompany weight revision `47f695b`. The bundled `SHA256SUMS`, `RELEASE_MANIFEST.json` and `ABLITERATION_RECEIPT.json` describe the earlier upload. Use the [evaluated revision’s file listing](https://huggingface.co/Shiftedx/ornith-1.5-35b-a3b-abliterated-attention8-bf16recurrence-vision-mtplx/tree/47f695b568d188f2d346a14ace8ce7c0db63c978) for current weight identifiers.

## Run

```bash
mtplx serve \
  --model Shiftedx/ornith-1.5-35b-a3b-abliterated-attention8-bf16recurrence-vision-mtplx \
  --profile sustained \
  --depth 3 \
  --mtp \
  --reasoning off
```

For exact JSON, install MTPLX’s optional `llguidance` dependency and send a strict `response_format` schema. The parent and this derivative use the MIT license.
