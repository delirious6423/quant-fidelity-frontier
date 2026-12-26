---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
tags:
- gguf
- gptq
- iq4_nl
- w3p2
- mtp
- speculative-decoding
- llama.cpp
- rocm
- gfx906
- mi50
- t24-lab
pipeline_tag: text-generation
---

# Qwen3.8-27B — `W3P2-g64` (`3.25 bpw`) + MTP (GGUF)

Custom **`W3P2-g64`** (`3.25 bpw`) 3-bit non-linear quantization of **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** with the `blk.64` multi-token prediction (MTP) layer preserved, designed for AMD Radeon Instinct MI50 / MI60 (`gfx906`) while remaining **100% compatible with stock `llama.cpp`**.

| File | Size | Format | Notes |
|---|---:|---|---|
| **`Qwen3.8-27B-w3p2-g64.gguf`** | `16.06 GB` (`14.95 GiB`) | `W3P2-g64` (`3.25 bpw` in standard `IQ4_NL`) | 344 `W3P2-g64` (`IQ4_NL`) tensors via FP32 GPTQ; `Q5_K` `ssm_out` (48); `Q4_1` early `ffn_down` (8); `Q6_K` `output.weight`; `blk.64` MTP (`Q4_0` + `Q8_0` `eh_proj`) |

- **Turnkey MI50 recipes & hardware setup:** [tannerbruhn/mi50-llm-recipes](https://github.com/tannerbruhn/mi50-llm-recipes)
- **`W3P2-g64` format specification:** [FORMAT.md](https://github.com/tannerbruhn/mi50-llm-recipes/blob/main/docs/FORMAT.md)
- **`gfx906`-tuned inference engine:** [tannerbruhn/t24-llama](https://github.com/tannerbruhn/t24-llama)
- **Updates:** [@t24_lab on X](https://x.com/t24_lab)

## What Is `W3P2-g64`?

Every quantized weight matrix is stored inside standard `GGML_TYPE_IQ4_NL` blocks using the optimal 8-level Gaussian subset of the `IQ4_NL` lookup table (`idx=[1,3,5,7,9,11,13,15]`, `vals=[-104,-65,-35,-10,+13,+38,+69,+113]`, `14.58 dB` SQNR) with per-64 shared `fp16` scales (`3.00` weight bits + `0.25` scale bits = **`3.25 bpw`**).

- **Works everywhere:** Because it uses zero custom GGUF enums, stock `llama.cpp` (CUDA, ROCm, Vulkan, Metal, CPU) loads and runs this file out of the box.
- **Auto-accelerates on `t24-llama` (`gfx906`):** At load time, `t24-llama` detects the 8-level subset and repacks tensors into 3-bit planar (`48 B / 128w`) VRAM blocks decoded in 1 instruction via Vega 20's `v_perm_b32`, cutting HBM2 weight traffic by **-28% vs `Q4_0`** with bit-for-bit identical greedy output.

## Quality (`llama-perplexity --kl-divergence` vs FP16 Reference)

Calibrated with `128 × 2048` mixed Wiki/C4/code windows using layer-by-layer FP32 Cholesky GPTQ (`act-order`, `1%` damping, MSE scale clip search):

| Dataset | Base Reference PPL | `W3P2-g64` (`3.25 bpw`) PPL | Mean KLD | Same Top-1 |
|---|---:|---:|---:|---:|
| **WikiText-2** | `6.551` | **`7.056`** | **`0.0749`** | **`88.78%`** |
| **Non-Wiki** | `3.398` | **`3.639`** | **`0.1655`** | **`86.02%`** |

## Speed on a Single AMD MI50 32 GB (`gfx906`)

Measured on one MI50 32 GB (`200 W / -50 mV` undervolt, TheRock ROCm 10.3, `-fa on -ctk q4_0 -ctv q4_0`):

| Benchmark | Stock `llama.cpp` (`Q4_0`) | `sixvolts/furnace` (`Q4_0`) | `t24-llama` (`Q4_0`) | **`t24-llama` (`W3P2-g64`)** | Gain vs Stock | Gain vs `furnace` |
|---|---:|---:|---:|---:|---:|---:|
| `tg128 @ d0` | `27.3 t/s` | `35.1 t/s` | `37.6 t/s` | **`41.24 ± 0.10 t/s`** | **`+51.1%`** | **`+17.5%`** |
| `tg128 @ d8192` | — | — | `37.0 t/s` | **`40.15 t/s`** | — | — |
| `tg128 @ d32768` | — | — | `35.4 t/s` | **`38.22 t/s`** | — | — |
| `pp512 @ d0` | — | — | `330 t/s` | **`260 t/s`** | — | — |
| **`llama-server -c 16384` code (MTP d3)** | — | — | — | **`56.8 t/s`** | — | — |

At `16.06 GB`, this leaves ~15 GB of HBM2 VRAM free on a 32 GB MI50 for long context (`32k–64k+`).

## Usage

```bash
llama-server \
  -m Qwen3.8-27B-w3p2-g64.gguf \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 16384 \
  --spec-type draft-mtp --draft-max 3 \
  --host 0.0.0.0 --port 8080
```

## Related Repositories

- **Inference engine:** [tannerbruhn/t24-llama](https://github.com/tannerbruhn/t24-llama) (MIT) — `llama.cpp` fork that detects `W3P2-g64` tensors at load and runs the 3-bit planar `v_perm_b32` fast path (the GGUF is valid `IQ4_NL` and runs unmodified on stock `llama.cpp` across CUDA, ROCm, Vulkan, Metal, and CPU).
- **Setup & serve scripts:** [tannerbruhn/mi50-llm-recipes](https://github.com/tannerbruhn/mi50-llm-recipes) (MIT) — TheRock ROCm install, engine build, `200 W / -50 mV` power setup, `FORMAT.md`, and `serve.sh` / `bench.sh`.

## License & Modifications

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)), inherited from the base model **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** (packed using the [Unsloth](https://huggingface.co/unsloth) GGUF template for non-W3P2 metadata and preserved `Q5_K`/`Q4_1`/`Q6_K`/MTP tensors).

**Modifications from base model:** 344 attention, Gated DeltaNet input, and FFN weight tensors were quantized from BF16 into the 8-level Gaussian subset of `GGML_TYPE_IQ4_NL` with per-64 shared `fp16` scales (`W3P2-g64`, `3.25 bpw`) using layer-by-layer FP32 Cholesky GPTQ (`128 × 2048` calibration).
