---
pipeline_tag: image-text-to-text
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- nvidia/DeepSeek-V4.1-Flash-1017-NVFP4
license: mit
tags:
- nvidia
- DeepSeekV4
- GGUF
- MXFP4
- NVFP4
- quantized
---

# DeepSeek-V4.1-Flash-1017 NVFP4 — GGUF

GGUF conversion of [`nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4)
for use with [llama.cpp](https://github.com/ggml-org/llama.cpp). The Engram / n-gram lookup
tables are stored as **native `GGML_TYPE_MXFP4`**; the routed experts are kept **bit-exact as
native `NVFP4`**. No re-quantization, calibration, or importance matrix is applied anywhere.

Converted with llama.cpp commit `bbad387cf9a58ed19722e3a14ea7bdf35331f067` (2026-12-12).

## Files

| File | Contents | Size |
|------|----------|------|
| `DeepSeek-V4.1-Flash-1017-NVFP4-Text.gguf` | text model (NVFP4 routed experts + BF16 dense weights) | 300.5 GiB |
| `ple-DeepSeek-V4.1-Flash-1017-NVFP4.gguf` | Engram / per-layer n-gram table, native MXFP4 | 97.3 GiB |
| `mmproj-DeepSeek-V4.1-Flash-1017-NVFP4-F16.gguf` | vision encoder + projector (`deepseek41v`) | 0.9 GiB |

## Weight fidelity

| Component | Source dtype | GGUF dtype | Lossless? |
|-----------|--------------|------------|-----------|
| Routed experts (40 layers × 384) | NVFP4 (E2M1 + E4M3 block scales) | `NVFP4` | yes, bit-exact repack |
| Engram / n-gram table | packed E2M1 + E8M0 scales | `MXFP4` | yes, bit-exact repack |
| Dense attention / FFN / shared experts | FP8-E4M3 (32×32 E8M0 block scales) | `BF16` | yes (exact dequant; GGUF has no block-scaled-FP8 type) |
| Norms / routers / engram gate | FP32 / BF16 | `F32` / `BF16` | yes |

Every original FP4 code and E8M0/E4M3 scale byte is preserved exactly; only bit positions are
rearranged to match GGML's block layout. The repacking was verified bit-exact against the
source checkpoint.

## Loading

The text and Engram GGUFs are loaded together; add the mmproj file for vision input:

```bash
llama-cli -m DeepSeek-V4.1-Flash-1017-NVFP4-Text.gguf \
          --ple ple-DeepSeek-V4.1-Flash-1017-NVFP4.gguf \
          --mmproj mmproj-DeepSeek-V4.1-Flash-1017-NVFP4-F16.gguf
```

## License

MIT, inherited from the source checkpoint. See the
[DeepSeek-V4.1-Flash-1017 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
for the underlying model's terms. This GGUF conversion is not owned or developed by NVIDIA.