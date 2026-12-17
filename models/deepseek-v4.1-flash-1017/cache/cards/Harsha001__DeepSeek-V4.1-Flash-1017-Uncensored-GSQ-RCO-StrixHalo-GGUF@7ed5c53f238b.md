---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
new_version: Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF
pipeline_tag: text-generation
library_name: gguf
tags:
- deepseek
- gguf
- moe
- strix-halo
- amd
- rocmfpx
- rocmiq
- expert-pruning
- low-bit
- speculative-decoding
- uncensored
- abliteration
---

<h1 align="center">⚠️ THIS IS THE OLD MODEL ⚠️</h1>

<h1 align="center">👉 <a href="https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF">DOWNLOAD THE NEW ONE: DeepSeek-V4.1-Flash-1214</a> 👈</h1>

<h2 align="center">👁️ VISION + ⚡ MTP speculative decoding, both included</h2>

<p align="center"><b>The number is the release date: 1017 = 17 October (this page), 1214 = 14 December (new).</b></p>

```bash
hf download Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF \
  --include "IQ1_S_ROCMIQ-E312/*" "mmproj-*.gguf" "MTP-DStrix/*IQ2_XXS_ROCMIQ*" --local-dir .
```

This gets the model, the vision encoder and the MTP drafter.

| | 1017 (this page) | [**1214 (new)**](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF) |
|---|---|---|
| Vision (image input) | no | **yes** |
| MTP drafter (`DStrix`) | yes, 4.8 GB | **yes, 4.0 GB** |
| DeepSeek checkpoint | October | **December** |
| Closeness to its full model (KL divergence, lower is better) | 0.524 | **0.478** |
| GPU memory | 97.3 GiB | 97.3 GiB |
| New updates | no | **yes** |

The KL numbers are for `IQ1_S_ROCMIQ-E312`, each against its own full model. Neither E312 build has been confirmed on a
Strix Halo GPU yet. Please share your results in the [1214 Community tab](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF/discussions).

The old files stay up for people who already use them.

Thank you all for the support and love you have shown these quants so far. It means a lot!

---

# Old model: DeepSeek-V4.1-Flash-1017 Uncensored for Strix Halo (128 GB)

DeepSeek-V4.1-Flash-1017 with its refusals removed, cut down to run on one AMD Ryzen AI Max+ 395 (Strix Halo) with
128 GB of unified memory, aiming at a 64K context. The most useful experts of each layer are kept at 1 to 2 bits, so
**about 97 GiB has to sit in GPU memory**. The 110 GB Engram lookup table stays on the SSD and is read on demand.

## Files (old 1017)

> **These are the old 1017 files.** New download? [**Get 1214 here**](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF).

| Folder | What | Experts kept | GPU memory | Needs ROCmFPX |
|---|---|---|---|---|
| `IQ1_S_ROCMIQ-E312/` **(best 1017 build)** | ROCmIQ1_S gate/up + ROCmIQ2_XXS down, 1.73 bit | 312 of 384 | 97.3 GiB | `bb36a5fdb` or later |
| `IQ1_M-E320/` | GSQ-RCO IQ1_M, 1.75 bit | 320 of 384 | 97.3 GiB | any build with DeepSeek-V4.1 |
| `DStrix/` (optional drafter) | `IQ2_XXS_ROCMIQ` (recommended, 4.8 GB), `Q4_0_STRIX` (8.3 GB), `Q8_0_ROCMFPX` (14.7 GB) | - | + 4.4 GiB for IQ2_XXS | `5442b0714` or later |

Each build is 4 files: shards 1 to 3 are the model, shard 4 is the Engram table (110.6 GB). Download one folder and
point the runtime at shard 1. The total size the Hub shows adds up every file in the repository; you only download one
build (about 215 GB) and only about 97 GiB of it is loaded into GPU memory.

## Quality

Against the full model (lower KL divergence is better), wikitext-2, 32 chunks of 2048 tokens, CPU:

| Build | KL divergence | Same top token | Perplexity |
|---|---|---|---|
| `IQ1_S_ROCMIQ-E312` | **0.524 ± 0.006** | **78.4%** | **3.43** |
| `IQ1_M-E320` | 0.550 ± 0.006 | 77.7% | 3.54 |
| full model (Infatoshi, native MXFP4) | - | - | 2.28 |

DStrix drafter with `IQ1_S_ROCMIQ-E312` as the main model (6 fixed prompts, greedy, CPU): all three files accept as
many drafted tokens as the original drafter (55.5 to 56.1% against 56.0%, about 2.65 tokens per pass of the main model).

## How to run (old 1017)

> **These are the old 1017 files.** New download? [**Get 1214 here**](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF).

Use the [ROCmFPX](https://github.com/HV3002/ROCmFPX) fork of llama.cpp (upstream llama.cpp has no
DeepSeek-V4.1 support yet). If you built it before 28 November, `git pull` and build again.

```bash
git clone https://github.com/HV3002/ROCmFPX
cd ROCmFPX
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j

hf download Harsha001/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-StrixHalo-GGUF \
  --include "IQ1_S_ROCMIQ-E312/*" "DStrix/*IQ2_XXS_ROCMIQ*" --local-dir .

./build/bin/llama-server \
  -m IQ1_S_ROCMIQ-E312/DeepSeek-V4.1-Flash-1017-Uncensored-StrixHalo-IQ1_S_ROCMIQ-E312-00001-of-00004.gguf \
  -md DStrix/DeepSeek-V4.1-Flash-1017-DStrix-IQ2_XXS_ROCMIQ.gguf --spec-type draft-dspark -ngld 99 \
  -ngl 99 -lm dio -lzm on -c 65536 --jinja
```

Leave out the `-md ... -ngld 99` line to run without the drafter. For the other build use `IQ1_M-E320` in both places.

- **Keep `-lm dio -lzm on`** (also for `llama-bench` and `llama-cli`). `-lzm on` leaves the 103 GiB Engram table on the
  SSD and reads only the rows it needs; `-lm dio` loads the rest without filling the file cache. Keep the files on a fast
  NVMe drive.
- **Changed on 17 December 2026.** Our earlier command used `-lm mmap`. On integrated GPUs that pulled the whole
  Engram table into RAM, which may crash the GPU driver. Please do not use it with builds
  before commit `1901e9d51`.
- The GPU must be able to use about 100 GiB (about 102 GiB with the drafter): set the largest graphics memory in the
  BIOS or AMD Software on Windows, or raise the GTT limit on Linux.
- ROCmIQ types are made for the GPU (Vulkan). They also run on the CPU, but slowly.
- With thinking on, the model may plan at length before answering a request the original would decline; give such
  requests a larger token budget or lower effort.

## How the builds were made

- **`IQ1_S_ROCMIQ-E312`:** from Infatoshi's uncensored full weights (pqhaz's refusal edit in the attention layers,
  experts unchanged). Experts ranked per layer by the REAP score on the full model, 312 kept (96.4% of the routing
  weight, list in `keep/`), quantized from the native MXFP4 experts with an importance matrix (calibration, agentic and
  coding text). Everything else Q8_0, Engram IQ4_NL. We have not measured refusals on this build ourselves; see the
  Infatoshi and pqhaz cards.
- **`IQ1_M-E320`:** IST-DASLab's GSQ-RCO experts, pruned to 320, with AtomicChat's refusal edit added to 82 tensors
  (attention output, shared-expert down, Engram value). Our test: JailbreakBench refusals 98% to 3%, XSTest 8.4% to 0%,
  KL divergence 0.012 from the regular build; GSM8K 196 / 200.
- **`DStrix`:** DeepSeek's own DSpark drafter (3 MTP layers) from the Infatoshi weights, ROCmFPX tensor scales on,
  importance matrix collected during real speculative decoding. `IQ2_XXS_ROCMIQ`: experts ROCmIQ2_XXS gate/up and
  IQ3_XXS down.

**Responsible use.** These builds answer requests the original declines. You are responsible for how you use them and
for following the laws that apply to you.

## Change log

- **17 Dec 2026:** this page now points to the newer 1214 checkpoint. The files are unchanged.
- **28 Nov 2026:** `DStrix/` drafter added. `IQ1_S_ROCMIQ-E312` replaces `IQ1_S_ROCMIQ-E344` (KLD 0.604 against 0.629
  on 8 chunks).
- **27 Nov 2026:** first ROCmIQ build `IQ1_S_ROCMIQ-E344`; `IQ2_XXS-E277` removed.
- **1 Nov 2026:** uncensored version replaces the regular files.
- **27 Oct 2026:** first release.

Removed builds are still in the repository history.

**Vote on what we quantize next:** [hv3002.github.io/ROCmFPX](https://hv3002.github.io/ROCmFPX/).

## Credits

- Model: [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), MIT.
- Uncensored weights: [Infatoshi](https://huggingface.co/Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored) with the
  refusal edit by [pqhaz](https://huggingface.co/pqhaz/DeepSeek-V4.1-Flash-1017-heretic), MIT.
- GSQ-RCO expert quantization (`IQ1_M-E320`): IST-DASLab (arXiv:2604.18556, arXiv:2605.00649), MIT.
- Refusal edit of `IQ1_M-E320`: AtomicChat ([adapter](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GGUF),
  [GSQ-RCO release and measurements](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF)), MIT.
- DeepSeek-V4.1 runtime support: llama.cpp pull request #30817 (Daniel Han), included in the ROCmFPX fork.
- Expert ranking: REAP (router-weighted expert activation pruning). ROCmIQ formats and kernels: the ROCmFPX fork.

This repository only selects, edits, quantizes and repackages those weights; all credit for the model, the quantization
methods and the refusal edits goes to their authors.
