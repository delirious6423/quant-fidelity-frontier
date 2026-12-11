---
license: other
license_name: qwen-community-1.0
base_model: Qwen/Qwen3.8-Flash-Next
tags: [gguf, nvfp4, ember, qwen3.8, flash-next]
---

# Qwen3.8-Flash-Next NVFP4 (Ember GGUF)

Lossless repack of **`nvidia/Qwen3.8-Flash-Next-NVFP4`** (NVIDIA ModelOpt 0.46,
group size 16, E4M3 block scales, MSE-calibrated) into ggml `NVFP4` super-blocks
for the [Ember](https://github.com/Chromadera/ember) HIP engine.

The routed experts were already NVFP4 in NVIDIA's checkpoint and are repacked
**byte-for-byte**: 4 UE4M3 scales + 32 B of E2M1 nibbles per 64 weights (4.5 bpw),
plus the per-expert fp32 scale tensors. No expert weight was dequantized.

## Variants

| Folder | Routed experts | Everything else | Purpose |
|---|---|---|---|
| `bf16dense/` | NVFP4 (unchanged) | BF16 exactly as shipped, n-gram table FP8 | **Zero dequantization** — the closest thing to the NVIDIA checkpoint in GGUF |
| `q8dense/` | NVFP4 (unchanged) | Dense tensors quantized to Q8_0; SSM/hyper-connection/PLE/router keep BF16, n-gram table FP8 | Smaller, for 24 GB cards |

Both are split into <40 GB shards; load the `-00001-of-...` shard.

## Run it with Ember

```sh
ember-server \
  --model qwen38-flash-next-nv4-q8dense-00001-of-0000N.gguf \
  --kv-type nvfp4 --max-ctx 200000 \
  --dflash2 /path/to/a/flash-next/dflash2 --dflash2-codebooks-ram
# or --mtp-model /path/to/mtp-Qwen3.8-Flash-Next.gguf
```

## Provenance

- Source: `nvidia/Qwen3.8-Flash-Next-NVFP4` (NVIDIA ModelOpt).
- Conversion: llama.cpp `convert_hf_to_gguf.py --outtype auto` with the Ember
  NVFP4 repack path, then `llama-quantize --pure` (q8_0) with explicit tensor-type
  rules so the experts pass through untouched.
- No quality (KLD) evaluation has been run on these files yet; they are a
  format conversion of NVIDIA's calibrated weights, not a re-quantization.
- The base model is released under the Qwen community licence; this conversion
  carries no additional restrictions.
