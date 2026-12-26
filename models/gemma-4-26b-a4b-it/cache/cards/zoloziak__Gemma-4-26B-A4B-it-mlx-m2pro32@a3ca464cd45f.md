---
license: other
base_model: google/gemma-4-26B-A4B-it
tags: [mlx, quantized, m2pro32, apple-silicon]
---
# Gemma-4-26B-A4B-it-mlx-m2pro32

**m2pro32** - a tailored MLX quantization of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (MoE 26B, 4B active), baked specifically for **Apple M2 Pro with 32 GB unified memory**. 20 GB on disk, fully resident in RAM, no SSD paging.

## Why not a uniform 4-bit quant?

Uniform quantization treats every tensor as equally disposable. They are not. m2pro32 spends the bit budget where it measurably matters:

- **Attention, embeddings and lm_head at 8-bit** - the tensors that decide what the model pays attention to and what it says next stay near-lossless.
- **MLP down-projections at 6-bit, group 32** - the write-back path into the residual stream gets finer groups than the gate/up path.
- **Gate/up projections at 6-bit, group 64** - bulk compute capacity at a sane price.
- **Shared experts and MTP heads protected** where the architecture has them - speculative decoding and always-on experts are never the place to save bits.
- **N-gram embedding tables never below 4-bit group 32** on Qwen-family models - calibrated quants (GSQ-RCO, MACaQ-R) all converge on the same lesson: the table is sensitive, the routed experts are not.

The result fits a 32 GB machine with room for a real KV cache and context, instead of a quant that technically loads and then pages from SSD on every token.

## Recipe

Full per-tensor recipe in `recipe-m2pro32.json` in this repo. Conversion: custom mixed-bit affine predicate over mlx-lm / mlx-vlm, preflight-verified tensor counts before a single weight was written.

## Run it

```bash
mlx_lm.generate --model zoloziak/Gemma-4-26B-A4B-it-mlx-m2pro32 --prompt "Hello"
```

Works with mlx-lm and mlx-vlm. Evaluation is pending - no benchmark claims until measured on the target hardware. License follows the base model.
