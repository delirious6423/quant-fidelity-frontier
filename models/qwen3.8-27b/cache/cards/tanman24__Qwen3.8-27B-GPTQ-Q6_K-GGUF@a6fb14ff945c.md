---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
tags:
- gguf
- gptq
- q6_k
- q8_0
- mtp
- speculative-decoding
- llama.cpp
- rocm
- gfx906
- mi50
- t24-lab
pipeline_tag: text-generation
---

# Qwen3.8-27B — Pure FP32 GPTQ `Q6_K` + `Q8_0` + MTP (GGUF)

Custom MI50-tuned pure **`Q6_K` + `Q8_0`** (`6.67 bpw`) FP32 Hessian GPTQ quantization of **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** with the built-in `blk.64` multi-token prediction (MTP) layer preserved — achieving **near-lossless `Q8_0`-parity quality** while fitting comfortably with up to **192k–235k context (`q8_0` KV)** on a single 32 GB GPU (AMD Radeon Instinct MI50 `gfx906` and standard `llama.cpp` backends).

| File | Size | Format | Notes |
|---|---:|---|---|
| **`Qwen3.8-27B-gptq-q6_k.gguf`** | `22.80 GB` (`21.23 GiB`) | Pure `Q6_K` + `Q8_0` (`6.67 bpw`) | All 320 dense linear projections (layers 0–63: `attn_q`, `attn_output`, fused `attn_qkv_gate`, `ssm_out`, `ffn_gate`, `ffn_up`, `ffn_down`) quantized via FP32 Cholesky GPTQ into exact `Q6_K` blocks; `Q8_0` for `output.weight`, `attn_k`, `attn_v`, `ssm_beta_alpha`, and `blk.64.nextn.eh_proj`; zero `Q5_K`/`Q4_K`/`IQ4` downgrades; `blk.64` MTP included |

- **Turnkey MI50 recipes & hardware setup:** [tannerbruhn/mi50-llm-recipes](https://github.com/tannerbruhn/mi50-llm-recipes) ([`qwen3.8-27b-q6/`](https://github.com/tannerbruhn/mi50-llm-recipes/tree/main/qwen3.8-27b-q6))
- **`gfx906`-tuned inference engine:** [tannerbruhn/t24-llama](https://github.com/tannerbruhn/t24-llama)
- **Faster 3-bit sibling (`16.06 GB`, `41.2 t/s` raw / `56.8 t/s` MTP):** [tanman24/Qwen3.8-27B-W3P2-GGUF](https://huggingface.co/tanman24/Qwen3.8-27B-W3P2-GGUF)
- **Updates:** [@t24_lab on X](https://x.com/t24_lab)

## Why Pure FP32 GPTQ `Q6_K`?

Most community `Q6_K` builds downgrade dozens of layers to `Q5_K`/`Q4_K`/`IQ4` to squeeze onto 24 GB GPUs. On a 32 GB card, every dense transformer weight fits at full `Q6_K` (with KV projections `attn_k`/`attn_v`, GDN gates `ssm_beta_alpha`, `output.weight`, and `nextn.eh_proj` in `Q8_0`).

Each of the 320 `Q6_K` matrices across all 64 layers was quantized with layer-by-layer FP32 Cholesky GPTQ (`128 × 2048` mixed Wiki/C4/code calibration, `act-order`, `1%` damping, MSE scale grid search over the exact `GGML_TYPE_Q6_K` 16-weight sub-block lattice; `linear_attn.out_proj` columns pre-permuted to match GGUF V-head ordering before forming 256-weight superblocks):

| Quant (`Qwen3.8-27B`) | Wiki PPL | Wiki Mean KLD | Wiki 99.9% KLD | Wiki Same Top-1 | Non-Wiki PPL | Non-Wiki Mean KLD | Non-Wiki Same Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q8_0` reference | `6.551` | — | — | — | `3.398` | — | — |
| `W3P2-g64` (`3.25 bpw`, `14.95 GiB`) | `7.056` | `0.0749` | — | `88.78%` | `3.639` | `0.1655` | `86.02%` |
| Plain pure `Q6_K` (RTN, `21.23 GiB`) | `6.519` | `0.002627` | `0.1246` | `97.78%` | `3.408` | `0.004931` | `97.17%` |
| **`Qwen3.8-27B-gptq-q6_k.gguf`** | **`6.554`** | **`0.001723`** (**`-34%`**) | **`0.0698`** (**`-44%`**) | **`98.09%`** | **`3.407`** | **`0.002930`** (**`-41%`**) | **`97.83%`** |

Because every tensor uses standard `GGML_TYPE_Q6_K` / `GGML_TYPE_Q8_0`, this file runs unmodified on stock `llama.cpp` (CUDA, ROCm, Vulkan, Metal, CPU) and hits `t24-llama`'s `gfx906` `q8_repack` `Q6_K` / `Q8_0` kernels automatically.

## Speed on a Single AMD MI50 32 GB (`gfx906`)

Measured on one MI50 32 GB (`200 W / -50 mV` undervolt, TheRock ROCm 10.3, `t24-llama`, `-ngl 99 -fa 1 -lm none`):

| Benchmark | `t24-llama` (`q8_0` KV) | `t24-llama` (`q4_0` KV) |
|---|---:|---:|
| `pp512 @ d0` | **`270.97 ± 0.53 t/s`** | `269.53 ± 0.95 t/s` |
| `pp512 @ d8192` | **`247.31 ± 0.25 t/s`** | `246.76 ± 0.31 t/s` |
| `pp512 @ d32768` | **`197.92 ± 0.17 t/s`** | `197.34 ± 0.14 t/s` |
| `tg128 @ d0` (raw) | **`26.30 ± 0.01 t/s`** | `26.24 ± 0.02 t/s` |
| `tg128 @ d8192` (raw) | **`25.49 ± 0.02 t/s`** | `25.56 ± 0.01 t/s` |
| `tg128 @ d32768` (raw) | **`24.47 ± 0.04 t/s`** | `24.58 ± 0.03 t/s` |
| **`llama-server` w/ MTP d3** | **`~50.5–51.5 t/s`** *(94.9% acc)* | — |

At `21.23 GiB`, this fits **`196,608` (192k) context** (`30.2 / 32.8 GiB`, `2.5 GiB` free; max `--fit` `235k`) on a 32 GB MI50 with lossless `q8_0` KV cache.

## Usage

```bash
llama-server \
  -m Qwen3.8-27B-gptq-q6_k.gguf \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 65536 --load-mode none --jinja \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 1 \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 \
  --host 0.0.0.0 --port 8080
```

## Related Repositories

- **Inference engine:** [tannerbruhn/t24-llama](https://github.com/tannerbruhn/t24-llama) (MIT) — `llama.cpp` fork with `gfx906` `q8_repack` `Q6_K`/`Q8_0` kernels (this GGUF also runs unmodified on stock `llama.cpp` across CUDA, ROCm, Vulkan, Metal, and CPU).
- **Setup & serve scripts:** [tannerbruhn/mi50-llm-recipes](https://github.com/tannerbruhn/mi50-llm-recipes) (MIT) — TheRock ROCm install, engine build, `200 W / -50 mV` power setup, and `serve.sh` / `bench.sh`.

## License & Modifications

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)), inherited from the base model **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)**.

**Modifications from base model:** Converted from BF16 with the `blk.64` MTP layer preserved, quantized to pure `Q6_K` + `Q8_0` (`6.67 bpw`), and all 320 `Q6_K` dense linear weight tensors across layers 0–63 were replaced with second-order FP32 Cholesky GPTQ weights (`128 × 2048` mixed calibration).
