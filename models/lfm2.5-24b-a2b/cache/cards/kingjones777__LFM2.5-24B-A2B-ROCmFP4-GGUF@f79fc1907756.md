---
license: other
license_name: lfm1.0
license_link: https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/blob/main/LICENSE
base_model: LiquidAI/LFM2.5-24B-A2B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
tags:
  - gguf
  - llama.cpp
  - rocm
  - amd
  - rocmfp4
  - rocmfpx
  - gfx1151
  - strix-halo
  - amd-strix-halo
  - ryzen-ai-max
  - ryzen-ai-max-395
  - radeon-8060s
  - lfm2
  - liquid-ai
  - quantized
---

# LFM2.5-24B-A2B (LEAN) — ROCmFP4 for AMD Strix Halo (gfx1151)

> **Super Roc 0.26.6 on Strix Halo** (Ryzen AI Max+ 395, gfx1151, 128 GiB): prompt processing **3,976 tok/s** on 14,758- to 20,803-token prompts and generation **99.5 tok/s** on short code requests, both in Lemonade (median of three first-run requests, nothing from the prompt cache, as Lemonade reports it), with `-t 0 --prompt-lookup --recipe tuned`.

<video controls muted playsinline width="100%" src="https://huggingface.co/kingjones777/LFM2.5-24B-A2B-ROCmFP4-GGUF/resolve/main/media/lfm2.5-24b-a2b.mp4"></video>

*Speed video: the spec card, a live chat answer and about 25 seconds of steady generation on Lemonade's Monitor, recorded on a Ryzen AI Max+ 395.*

**Same file, same machine, one request, drafting off** (Super Roc 0.21.3 vs llama.cpp, ROCm build): prompt **3,992 vs 1,914 tok/s** on about 2K tokens (2.1×), **3,740 vs 1,725** on about 16K (2.2×), short code generation **103.4 vs 98.6** (1.05×); at 16K context llama.cpp generates faster (86.1 vs 79.7).

> Earlier measurement: Super Roc speed (AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.13.0): prompt processing 2459.2 tok/s, generation 97.8 tok/s, code 101.8 tok/s.
A 4-bit ROCmFP4 quantisation of **LiquidAI/LFM2.5-24B-A2B**, a mixture-of-experts model with 64 experts (top-4), 40 layers (30 double-gated short-convolution layers plus 10 grouped-query attention layers), 2 dense leading layers, hidden size 2048, a 128K vocabulary with tied embeddings, and a 131K-token native context. The model ships no MTP head.

<!-- precision: made from the file headers -->
## Precision: what is in this file

**4-bit quantization, 4.53 bits per weight on average** (13.57 GB).

| Part of the model | Stored as | Bits per weight | Size |
|---|---|---:|---:|
| Experts, recurrent layers, feed-forward layers, attention | ROCmFP4 | 4.5 | 13.33 GB |
| Input embedding | Q6_K | 6.56 | 0.21 GB |
| Routers (they pick the experts), recurrent layers, norms and scales | FP32 | 32 | 22 MB |

ROCmFP4 is a 4-bit format made for AMD GPUs: 4.5 bits per weight with two scales for 32 weights.
Hugging Face does not know these tensor types yet, so its own label for this repository can show another number. The table is read from the file itself.
<!-- /precision -->

## Other AMD GPUs (preview)

The speeds on this card are measured on Strix Halo (Ryzen AI Max+ 395, gfx1151), the chip Super Roc is tuned for. A preview build also runs on RDNA 3 (gfx1100, gfx1101, gfx1102, gfx1103), other RDNA 3.5 (gfx1150, gfx1152) and RDNA 4 (gfx1200, gfx1201): [AMD Preview 1](https://github.com/kingjones30/superroc/releases/tag/amd-preview-1). A GPU with less memory than the model can keep some layers in system memory, at lower speed. No speeds are published for these chips yet; please report what works and what fails in [issue #4](https://github.com/kingjones30/superroc/issues/4).

## Measured on Super ROC

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.13.0. One request at a time, temperature 0, cold prompt cache, no drafter.

| Measurement | Result |
|---|---:|
| Prompt processing, 1518-token prompt | 2459.2 tok/s |
| Generation after that prompt (up to 256 tokens) | 97.8 tok/s |
| Code generation, 6 prompts, up to 256 tokens each, mean (range) | 101.8 tok/s (101.7-101.8) |
| Drafted tokens accepted on those prompts | no drafter |
| Tool calls correct, tool_choice required / auto | 7/7 / 6/7 |

## Files

| File | Size |
|---|---:|
| `LFM2.5-24B-A2B-Q4_0_ROCMFP4_LEAN.gguf` | 13,578,191,040 bytes |

## Why it was built from the vendor QAD file

When the vendor ships a quantization-aware (QAD) 4-bit file, building ROCmFP4 from it beats building from BF16: the same LEAN recipe applied to BF16 reads perplexity 16.0320 (1.044 times the stock Q4_K_M file), while built from the QAD file it reads 14.2330 (0.927 times).

## How it was built

```sh
llama-quantize --allow-requantize LFM2.5-24B-A2B-QAD-Q4_0.gguf scratch-QAD-F16.gguf F16 16
superroc-quant --protect tools/superroc-quant/protect/lfm2moe-v0.txt --manifest LFM2.5-24B-A2B-Q4_0_ROCMFP4_LEAN.manifest.json --time \
  scratch-QAD-F16.gguf LFM2.5-24B-A2B-Q4_0_ROCMFP4_LEAN.gguf LEAN 16
```

Result: 428 tensors, 4.53 bits per weight. Every expert, attention, short-convolution projection and dense feed-forward matrix is Q4_0_ROCMFP4; the token embedding (which is also the tied output head) is Q6_K; routers, norms, `exp_probs_b` and short-convolution state stay F32. The `lfm2moe-v0` protection preset is a single rule: `=token_embd.weight` at Q6_K.

## Quality

Perplexity on wikitext-2 test (512-token context, 320 chunks) with llama.cpp (ROCmFPX build); ratio against the stock Q4_K_M file, lower is better:

| Build | Perplexity | Ratio vs stock |
|---|---|---:|
| Vendor QAD-Q4_0 | 13.9774 | 0.910 |
| **This file (LEAN from the QAD file)** | **14.2330** | **0.927** |
| Stock Q4_K_M | 15.3536 | 1.000 |
| LEAN from BF16 | 16.0320 | 1.044 |

On Super ROC itself the served file reads 14.5655 on the decode path and 14.5154 on batched prefill, against 14.5560 on llama.cpp (ROCmFPX build) with the same file and text.

## Run it

```sh
GPU_MAX_HW_QUEUES=2 superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/LFM2.5-24B-A2B-Q4_0_ROCMFP4_LEAN.gguf --served-model-name lfm2.5 --context 32768
```

## Notes

- The model ships no MTP head; DSpark drafters run exact (matching drafter-off text) but at about half the speed of drafter-off, so serve without a drafter.
- No DSpark drafter was measured for the 24B model.
- Tool calls in the model's own pythonic format work, including required, named, parallel and streaming calls; the prompt cache works (a repeated 2,412-token prompt reaches the first token in 2.2 ms).

These files use ROCmFP4 tensor types (100 and above), which stock llama.cpp does not load. They were measured with Super ROC (https://github.com/kingjones30/superroc).
