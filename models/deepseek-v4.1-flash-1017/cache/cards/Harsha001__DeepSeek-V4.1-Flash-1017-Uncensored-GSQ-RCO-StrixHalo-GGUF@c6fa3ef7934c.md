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

<p align="center"><b>The number is the release date: 1017 = 17 October (this page), 1214 = 14 December (new).</b></p>

| | 1017 (this page) | [**1214 (new)**](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF) |
|---|:---:|:---:|
| Vision (image input) | no | **yes** |
| MTP drafter | yes | **yes** |
| Speed on Strix Halo | not measured yet | **about 21 tok/s** |
| GPU memory | 94.9 GiB | 94.9 GiB |
| KL divergence from its full model (lower is better) * | 0.524 | **0.478** |

\* Both measured before the change of 20 December. The 1214 speed was measured by the community.

The old files stay up for people who already use them. Thank you all for the support and love you have shown these quants so far. It means a lot!

# DeepSeek-V4.1-Flash-1017 Uncensored for Strix Halo (128 GB)

Refusals removed, the 312 most useful of 384 experts per layer kept at 1 to 2 bits. About 95 GiB has to sit in GPU memory; the 110 GB Engram lookup table stays on the SSD.

## What's new

- **20 Dec: smaller.** `IQ1_S_ROCMIQ-E312` needs 2.4 GiB less memory. Same file names, so please download shards 1 to 3 again.
- **20 Dec: one build instead of two.** `IQ1_M-E320` is removed; `E312` measured closer to the full model.
- **17 Dec: start command fixed.** Use `-lm dio -lzm on`, not `-lm mmap`, which may crash the GPU driver.

## Quick start (old 1017)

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

Leave out the `-md ... -ngld 99` line to run without the drafter.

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

## Files (old 1017)

> **These are the old 1017 files.** New download? [**Get 1214 here**](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF).

| Folder | What | Experts kept | GPU memory | Needs ROCmFPX |
|---|---|---|---|---|
| `IQ1_S_ROCMIQ-E312/` **(best 1017 build)** | experts: ROCmIQ1_S gate/up + ROCmIQ2_XXS down; attention and shared experts: Q5_K | 312 of 384 | 94.9 GiB | `bb36a5fdb` or later |
| ~~`IQ1_M-E320`~~ (removed) | GSQ-RCO IQ1_M, 1.75 bit | 320 of 384 | 97.3 GiB | any build with DeepSeek-V4.1 |
| `DStrix/` (optional drafter) | `IQ2_XXS_ROCMIQ` (recommended, 4.8 GB), `Q4_0_STRIX` (8.3 GB), `Q8_0_ROCMFPX` (14.7 GB) | - | + 4.4 GiB for IQ2_XXS | `5442b0714` or later |

The build is 4 files: shards 1 to 3 are the model, shard 4 is the Engram table (110.6 GB). Download the folder and
point the runtime at shard 1. The download is about 213 GB, and only about 95 GiB of it is loaded into GPU memory.

<details>
<summary><b>Quality</b></summary>

Against the full model (lower KL divergence is better), wikitext-2, 32 chunks of 2048 tokens, CPU:

| Build | KL divergence | Same top token | Perplexity |
|---|---|---|---|
| `IQ1_S_ROCMIQ-E312` | **0.524 ± 0.006** | **78.4%** | **3.43** |
| ~~`IQ1_M-E320`~~ (removed) | 0.550 ± 0.006 | 77.7% | 3.54 |
| full model (Infatoshi, native MXFP4) | - | - | 2.28 |

`IQ1_S_ROCMIQ-E312` was measured here before its change of 20 December 2026. On tool calls and code (16 chunks of 2048 tokens,
CPU) the old file has a perplexity of 1.660 ± 0.018 and the current one 1.671 ± 0.019, so the difference is inside the margin
of error. The same change made the 1214 build faster on a Strix Halo, from 18.4 to about 21 tokens per second
(measured by the community, see the [1214 page](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF)). We have no speed numbers for 1017 yet.

DStrix drafter with `IQ1_S_ROCMIQ-E312` as the main model (6 fixed prompts, greedy, CPU): all three files accept as
many drafted tokens as the original drafter (55.5 to 56.1% against 56.0%, about 2.65 tokens per pass of the main model).

</details>

<details>
<summary><b>How the builds were made, responsible use</b></summary>

- **`IQ1_S_ROCMIQ-E312`:** from Infatoshi's uncensored full weights (pqhaz's refusal edit in the attention layers,
  experts unchanged). Experts ranked per layer by the REAP score on the full model, 312 kept (96.4% of the routing
  weight, list in `keep/`), quantized from the native MXFP4 experts with an importance matrix (calibration, agentic and
  coding text). Attention projections and shared experts Q5_K, output head Q6_K,
  the other small tensors Q8_0, Engram IQ4_NL. We have not measured refusals on this build ourselves; see the
  Infatoshi and pqhaz cards.
- **`IQ1_M-E320`:** IST-DASLab's GSQ-RCO experts, pruned to 320, with AtomicChat's refusal edit added to 82 tensors
  (attention output, shared-expert down, Engram value). Our test: JailbreakBench refusals 98% to 3%, XSTest 8.4% to 0%,
  KL divergence 0.012 from the regular build; GSM8K 196 / 200.
- **`DStrix`:** DeepSeek's own DSpark drafter (3 MTP layers) from the Infatoshi weights, ROCmFPX tensor scales on,
  importance matrix collected during real speculative decoding. `IQ2_XXS_ROCMIQ`: experts ROCmIQ2_XXS gate/up and
  IQ3_XXS down.

**Responsible use.** These builds answer requests the original declines. You are responsible for how you use them and
for following the laws that apply to you.

</details>

<details>
<summary><b>All updates</b></summary>

- **20 Dec 2026:** `IQ1_M-E320` removed to save space; `IQ1_S_ROCMIQ-E312` measured closer to the full model.
- **20 Dec 2026, smaller and faster `E312`:** shards 1 to 3 of `IQ1_S_ROCMIQ-E312` are replaced under the same names (shard 4 is
  unchanged). The layers that every token reads are now Q5_K instead of Q8_0, which needs 2.4 GiB less memory. The experts are
  byte for byte the same.
- **17 Dec 2026:** this page now points to the newer 1214 checkpoint. The files were unchanged.
- **28 Nov 2026:** `DStrix/` drafter added. `IQ1_S_ROCMIQ-E312` replaces `IQ1_S_ROCMIQ-E344` (KLD 0.604 against 0.629
  on 8 chunks).
- **27 Nov 2026:** first ROCmIQ build `IQ1_S_ROCMIQ-E344`; `IQ2_XXS-E277` removed.
- **1 Nov 2026:** uncensored version replaces the regular files.
- **27 Oct 2026:** first release.

Removed builds are still in the repository history.

**Vote on what we quantize next:** [hv3002.github.io/ROCmFPX](https://hv3002.github.io/ROCmFPX/).

</details>

<details>
<summary><b>Credits and licence</b></summary>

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

</details>
