---
library_name: transformers
license: apache-2.0
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
quantized_by: asf0
tags:
- compressed-tensors
- w4a16
- w8a16
- gsq-rco
- kl-qad
- vllm
- strix-halo
- libstrix
- multimodal
---

# Qwen3.8-27B-GSQ-W4A16

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) mixed-precision quantization of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B). Fits comfortably inside a single 24 GB GPU on stock upstream vLLM (**19.32 GiB** text-only), preserves full **vision/image**, **MTP**, and GDN `in_proj_a`/`in_proj_b` weights in BF16, cuts KLD by **~40%** vs AMD's official Quark AWQ INT4, and automatically enables **XDNA2 NPU prefill** across all 47 GDN layers on AMD Strix Halo via [`libstrix`](https://github.com/asf0/libstrix).

## Quantization Method

- **Format:** Standard `compressed-tensors` (`pack-quantized`, symmetric `uint4b8` + `uint8b128`, zero custom ops).
- **Stage 1 — Block-wise GSQ + RCO:** Every dense text linear across all 64 layers (both Gated DeltaNet `in_proj_qkvz`/`out_proj` and full-attention `qkv_proj`/`o_proj`, plus MLP `gate_up_proj`/`down_proj`) is calibrated with 150 steps of differentiable straight-through Gradient-Steered Quantization (`W4A16-g32`, `lr=0.03`) over 64 × 1024-token multi-domain sequences (WikiText-103, Python code, GSM8K, French & Spanish Wikipedia). Sensitivity-guided RCO promotes the top **15%** extra-byte budget (**66 fused linear projections**) to **`W8A16-g128`**.
- **Stage 3 — End-to-End Scale & RMSNorm KL-QAD:** With discrete integer grids frozen, all per-group scales and RMSNorm weights are fine-tuned for 160 steps against cached BF16 teacher top-64 logprobs (256 × 1024-token sequences, lowest validation KL snapshot restored).
- **Untouched in BF16:** `visual`/`vision`, `mtp`, `embed_tokens`, `lm_head`, and GDN `in_proj_a`/`in_proj_b`.

## Benchmarks & Verification

All measurements on **AMD Strix Halo (Radeon 8060S)** with `ghcr.io/asf0/strix-vllm:latest` (vLLM V1):

### Accuracy & Quality vs BF16, FP8, and AMD Quark AWQ INT4

| Checkpoint | Disk | VRAM (text-only) | BOS-KLD @ 2k (↓) | p95 KLD (↓) | Top-1 (↑) | PPL vs BF16 (`3.802`) | Paired GSM8K (`n=250`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.8-27B` (BF16 ref) | 52 GB | 51.5 GiB | 0.000 | 0.000 | 100.0% | `3.802` | — |
| `Qwen3.8-27B-FP8` | 29 GB | 28.2 GiB | 0.00455 | 0.0126 | 97.76% | `3.810 (+0.22%)` | `237/250 (94.8%)` |
| AMD Quark `AWQ-INT4` | 19 GB | 17.5 GiB | 0.04563 | 0.1609 | 92.06% | `3.906 (+2.74%)` | `241/250 (96.4%)` |
| **`GSQ-W4A16`** (**stock vLLM**) | 21 GB | **19.32 GiB** | **0.02758 (-39.6%)** | **0.0911 (-43.4%)** | **93.77%** | **`3.757 (-1.19%)`** | — |
| **`GSQ-W4A16`** (**`libstrix`**) | 21 GB | 22.06 GiB | **0.02846 (-37.6%)** | **0.0929 (-42.2%)** | **93.71%** | **`3.753 (-1.30%)`** | **`242/250 (96.8%)`** |

- **37.6–39.6% lower KLD** and **42–43% lower p95 tail KLD** than AMD Quark AWQ INT4, with **+1.65–1.71 pts higher top-1 agreement**.
- **Paired GSM8K (`n=250`, greedy, thinking off, DFlash2 `SPEC_TOKENS=7`):** **`242/250 (96.8%)`** — highest score of all three (`only FP8 = 1`, `only GSQ = 6`, `p = 0.125`; vs AWQ: `only AWQ = 3`, `only GSQ = 4`, `p = 1.000`).

### Speed, DFlash2 & XDNA2 NPU (Strix Halo 8060S, `libstrix`)

- **Plain (`depth=2048`):** decode **`12.23 tok/s`** (`2.79×` BF16 `4.39`), prefill **`618.0 tok/s`** (**+110%** vs stock vLLM `294.5`, faster than both FP8 `600` and Quark AWQ `603`).
- **Served DFlash2 (`incoai/Qwen3.8-27B-DFlash2`, `SPEC_TOKENS=7`, `int8` KV, `w4rescore` heads):**
  - **`42.3 tok/s`** (`c=1`) / **`121.2 tok/s`** (`c=4`), **`4.62 tok/step`** (`[84.9%, 69.8%, 57.2%, 48.4%, 39.5%, 33.0%, 29.1%]`).
- **XDNA2 NPU prefill:** Automatically active on **47 GDN layers** (`>= 4096` tokens, `4.87 GiB` pinned).
- **Multimodal `smoke.py` (`GPU_UTIL=0.80`):** `weights = 27.46 GiB` (including vision + DFlash2 + `w4rescore`), `KV = 62.14 GiB` (**1.76M** `int8` tokens, `6.72×` @ 262k); text, long prefill (`5251 tok`), **image**, **long image (`5521 tok`)**, `qwen3_coder` tool calling, `qwen3` reasoning, and **NPU ON** all **PASS**.

## Usage

### Stock upstream vLLM (NVIDIA 24 GB+ / AMD ROCm)

```bash
vllm serve asf0/Qwen3.8-27B-GSQ-W4A16 \
  --max-model-len 262144 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --override-generation-config '{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
```

### AMD Strix Halo (`libstrix` + DFlash2 + XDNA2 NPU)

Add `--speculative-config '{"method": "dflash", "model": "incoai/Qwen3.8-27B-DFlash2", "num_speculative_tokens": 7}'`, `--attention-backend=TRITON_ATTN`, `--mm-encoder-attn-backend=TRITON_ATTN`, `--kv-cache-dtype=int8_per_token_head`, `REPLAYSSM=1`, `STRIX_LM_HEAD_W8=w4rescore`, and `STRIX_DRAFT_HEAD_W4=128` on [`ghcr.io/asf0/strix-vllm:latest`](https://github.com/asf0/libstrix).

## License & Attribution

Base weights by Alibaba Qwen Team under **Apache 2.0**. This quantized derivative inherits the upstream license.
