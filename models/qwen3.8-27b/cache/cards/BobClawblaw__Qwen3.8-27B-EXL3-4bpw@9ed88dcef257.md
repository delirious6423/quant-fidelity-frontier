---
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
  - exl3
  - exl3-4bpw
  - metal
  - apple-silicon
  - cuda
  - tensorfold
  - qwen3_5
  - multimodal
  - vision
  - dflash2
  - quantized
thumbnail: https://huggingface.co/BobClawblaw/Qwen3.8-27B-EXL3-4bpw/resolve/main/social-card.png
---

# Qwen3.8-27B-EXL3-4bpw (TensorFold Metal Quantizer)

![Qwen3.8-27B-EXL3-4bpw](social-card.png)

> **Mirrors:** Recipes, live telemetry, and cloneable Git repositories are also hosted at [recipes.c21r.com](https://recipes.c21r.com/) in addition to GitHub (use the `recipes.c21r.com` mirror links if GitHub is unavailable).

Native **Apple Silicon Metal EXL3 4.00 bpw (`mul1` codebook)** quantization of official [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`37561816e66b`), built end-to-end on Apple Silicon using TensorFold's native Metal EXL3 quantizer ([convert_qwen35_27b.py](https://github.com/BobClawblaw/TensorFold/blob/qwen4-35b-metal-exl3/tools/exl3_quant/convert_qwen35_27b.py) | [mirror](https://recipes.c21r.com/BobClawblaw/TensorFold/)).

The checkpoint is bit-compatible with standard ExLlamaV3 format (`2,426` tensors matching `turboderp/Qwen3.8-27B-exl3` 1-to-1) and verified for native serving with vision (`--vision`), tool calling, structured outputs, and external **DFlash2** speculative decoding ([z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)) on both **Apple Silicon Metal** and **NVIDIA CUDA** in **TensorFold**.

- **Apple Silicon Metal Recipe & Serving Guide:** [BobClawblaw/qwen38-27b-exl3-4bpw-metal](https://github.com/BobClawblaw/qwen38-27b-exl3-4bpw-metal) ([mirror](https://recipes.c21r.com/recipe/qwen38-27b-exl3-4bpw-metal/))
- **Live `recipe-harness` Telemetry (6/6 PASS, Metal 4 NAX):** [Run `20261207-142258-logic`](https://bobclawblaw.github.io/recipe-harness/target/qwen38-27b-exl3-4bpw-m5/20261207-142258-logic/) ([mirror](https://recipes.c21r.com/target/qwen38-27b-exl3-4bpw-m5/20261207-142258-logic/)) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/) ([mirror](https://recipes.c21r.com/logic/qwen38-27b-exl3-4bpw-m5/))
- **TensorFold Engine & Metal Quantizer Branch:** [BobClawblaw/TensorFold (`feat/qwen4-metal4-unified`)](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-metal4-unified) ([mirror](https://recipes.c21r.com/BobClawblaw/TensorFold/)) (`cc4271a6e5`)
- **Upstream Base Model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`37561816e66b`, Apache-2.0)
- **Compatible DFlash2 Drafter:** [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (`50307d4c4cde`)

## Quantization Layout (`15.72 GiB` on disk, `2,426` tensors)

Quantized in `44.8 minutes` on Apple Silicon using sequential error-propagated Hessian calibration (`250 x 2048` standard ExLlamaV3 corpus across `c4`, `code`, `multilingual`, `technical`, `wiki`, `tiny`, `random`, with `H = X^T X` accumulated in FP64):

| Component | BF16 Original (`~52 GiB`) | EXL3 4bpw Build (`15.72 GiB`) |
| --- | --- | --- |
| **Decoder & MTP Linear Projections (`408` matrices across 64 layers: 48 Gated DeltaNet + 16 Full Attention + 1 MTP)** | BF16 | **EXL3 4.00 bpw `mul1`** (`out_scales=always`, `refit_svh`) |
| **LM Head (`lm_head`, `248,320 x 5,120`)** | BF16 | **EXL3 6.00 bpw `mul1`** (`32.24 dB` SNR) |
| **GDN Small Projections (`in_proj_a`, `in_proj_b`)** | BF16 | **Verbatim FP16** |
| **Embeddings, Norms & 27-Layer Vision Tower (`embed_tokens`, `model.visual.*`, RMSNorms)** | BF16 / F32 | **Verbatim lossless BF16 / F32** |

## Quality: 3-Way WikiText-2 A/B vs BF16 and CUDA ExLlamaV3

Evaluated on identical WikiText-2 test slices (`32 x 2048 = 65,504` scored tokens) against both the upstream BF16 weights and the reference CUDA ExLlamaV3 4.00 bpw build (`turboderp/Qwen3.8-27B-exl3`, rev `113cf7ab`):

| Checkpoint | Quantizer | Size | WikiText-2 PPL | vs BF16 | KLD vs BF16 (nats/tok) | Top-1 Agreement vs BF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` | BF16 reference | `52 GiB` | **6.9380** | baseline | `0.00000` | `100.00%` |
| `turboderp/Qwen3.8-27B-exl3` | ExLlamaV3 CUDA | `15.70 GiB` | **6.9745** | `+0.526%` | `0.01320` | `95.31%` |
| **`BobClawblaw/Qwen3.8-27B-EXL3-4bpw`** | **TensorFold Metal** | `15.70 GiB` | **6.9770** | `+0.562%` | `0.01363` | `95.24%` |

## Cross-Platform Serving & Torture Test Results

Verified end-to-end across **29 functional and parity tests**: 7 multimodal vision checks (PNG, JPEG, WebP, counting, spatial reasoning, bar chart, multi-image), 7 OpenAI tool-calling checks (auto, no-call, required, named, parallel, multi-turn, streaming), 5 grammar-constrained structured output checks (`json_schema`, `json_object`, regex, choice, invalid-regex 400), concurrent `--parallel 2`, warm prompt caching, thinking toggle, Anthropic `/v1/messages` `tool_use`, presence/frequency penalties, and a 256-token greedy Python Dijkstra benchmark:

| Platform | Checkpoint | Mode | Suite | Plain == DFlash2 Parity | 256-tok Decode / DFlash2 Acceptance |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA GB10 CUDA (`sm_121`)** | **TensorFold Metal EXL3** | Plain | **29/29** | baseline | `15.71 tok/s` (`16.30s`) |
| **NVIDIA GB10 CUDA (`sm_121`)** | **TensorFold Metal EXL3** | DFlash2 | **29/29** | **29/29 exact** | **`77.9 tok/s`** decode (`75.76 tok/s` wall, **4.96x**, `6.24` tok/round) |
| **NVIDIA GB10 CUDA (`sm_121`)** | `turboderp` CUDA EXL3 | Plain | **29/29** | baseline | `15.65 tok/s` (`16.36s`) |
| **NVIDIA GB10 CUDA (`sm_121`)** | `turboderp` CUDA EXL3 | DFlash2 | **29/29** | **29/29 exact** | `68.9 tok/s` decode (`67.24 tok/s` wall, `4.39x`, `5.69` tok/round) |
| **Apple Silicon Metal 4 NAX (M5 Ultra)** | **TensorFold Metal EXL3** | Plain | **29/29 + 6/6 gate** | baseline | `36.1-37.5 tok/s` decode (`0.05s` TTFT) |
| **Apple Silicon Metal 4 NAX (M5 Ultra)** | **TensorFold Metal EXL3** | DFlash2 | **29/29 + 6/6 gate** | **100% exact** | **`184.5 tok/s`** avg (**`5.11x`**, **`280.5 tok/s / 7.77x`** structured, **`237.2 tok/s`** logic off, peak **`384.2 tok/s`**) |
| **Apple Silicon Metal 3 (non-NAX)** | **TensorFold Metal EXL3** | Plain / DFlash2 | **29/29 + 6/6 gate** | **100% exact** | `5.6 tok/s` plain / `11.4-18.1 tok/s` DFlash2 (`2.04x`, automatic fallback on M1-M4) |

Cross-platform parity between **Apple Silicon Metal** and **NVIDIA GB10 CUDA** on this checkpoint matched character-for-character on **27/29** prompts (all vision, tool calling, structured output, concurrent, cache, thinking, Anthropic, and greedy penalty checks identical).

## Quick Start with TensorFold

```bash
# Serve on Apple Silicon Metal or NVIDIA CUDA with vision and DFlash2 speculative decoding:
tensorfold-native serve /path/to/Qwen3.8-27B-EXL3-4bpw \
  --port 8080 \
  --context 32768 \
  --vision \
  --drafter /path/to/Qwen3.8-27B-DFlash2 \
  --no-thinking \
  --instruct-sampling card
```

## License & Provenance

Apache-2.0, inheriting from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). See `LICENSE` for full upstream model terms.
