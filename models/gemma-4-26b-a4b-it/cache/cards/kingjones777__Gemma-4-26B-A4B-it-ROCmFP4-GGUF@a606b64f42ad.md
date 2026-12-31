---
license: gemma
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags: [gguf, rocmfp4, rocmfpx, strix-halo, gfx1151, amd, rocm, gemma, moe, multimodal, quantized]
---

# Gemma 4 26B-A4B IT · Super Roc for AMD Strix Halo

- **96.4 % the same next word as the original** (COHERENT)
- **On Super Roc: up to 4,027 tok/s reading, 166 tok/s writing** (Ryzen AI Max+ 395)

**Thank you, [@google](https://huggingface.co/google), for Gemma 4 26B-A4B.** An open model from Google DeepMind that reads text and images, thinks when asked to, and supports more than 140 languages.

> **New files for Super Roc 0.27.3 on Strix Halo**, 29 December 2026.
>
> | | File | Size | Prompt processing, up to | Generation, up to | Same next word as the original |
> |---|---|---:|---:|---:|---:|
> | **LEAN** | `Gemma-4-26B-A4B-it-ROCmFP4-LEAN-w3.gguf` | 13.7 GB | **4,027 tok/s** | **166.0 tok/s** | 92.4 % |
> | **FAST** | `Gemma-4-26B-A4B-it-ROCmFP5-FAST-w3.gguf` | 13.9 GB | **3,549 tok/s** | **162.0 tok/s** | 93.2 % |
> | **COHERENT [quality]** | `Gemma-4-26B-A4B-it-ROCmFP5-COHERENT-w3.gguf` | 17.4 GB | **3,295 tok/s** | **116.0 tok/s** | 96.4 % |
>
> *Same next word*: how often the file's first choice for the next word is the one of the full-precision model. LEAN is the smallest and quickest, COHERENT the closest to the original, FAST in between.

**Start it** (needs [Super Roc 0.27.3](https://github.com/kingjones30/superroc/releases/tag/v0.27.3) or later):

```sh
hf download kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF Gemma-4-26B-A4B-it-ROCmFP5-FAST-w3.gguf Gemma-4-26B-A4B-it-ROCmFP5-FAST-w3.recipe.json mtp-gemma-4-26B-A4B-it-Q8_0.gguf --local-dir .
superroc serve -i 127.0.0.1 -p 8080 llm -m Gemma-4-26B-A4B-it-ROCmFP5-FAST-w3.gguf --context 131072 \
  --recipe Gemma-4-26B-A4B-it-ROCmFP5-FAST-w3.recipe.json --mtp-model mtp-gemma-4-26B-A4B-it-Q8_0.gguf
```

Every file has its own `.recipe.json` with the settings it was measured with. `--context` is the length of a chat in tokens; a smaller number needs less memory. Without it the server reserves the longest chat the model can hold.

**In coding programs** such as OpenCode and GitHub Copilot CLI: use [Super Roc 0.28.3](https://github.com/kingjones30/superroc/releases/tag/v0.28.3) or later for increased quality. In our test with 160 requests in the form these programs send (80 each, two thinking settings, 31 December 2026), the FAST file got every one right or looked at the files first.

**On AMD's HRX runtime** (needs [Super Roc 0.28.2](https://github.com/kingjones30/superroc/releases/tag/v0.28.2) or later; AMD still calls the runtime experimental): write `superroc serve --runtime hrx` and leave the rest of the command as it is. The same files work. Replies are faster on it: FAST, average of 16 replies on Strix Halo, 147 tok/s on HRX and 138 on HIP; prompts 3,467 and 3,376 tok/s.

<details><summary>One complete run over four texts, and the setup</summary>

| Prompt / generation, tok/s | prose, 4K | code, 4K | prose, 32K | code, 32K |
|---|---:|---:|---:|---:|
| LEAN | 4,027 / 76.6 | 3,984 / 110.6 | 3,156 / 71.6 | 2,796 / 94.2 |
| FAST | 3,549 / 79.2 | 3,530 / 121.6 | 2,941 / 64.3 | 2,634 / 87.7 |
| COHERENT [quality] | 3,295 / 61.0 | 3,240 / 85.1 | 2,759 / 60.0 | 2,499 / 72.0 |

The four texts are public prompts of 3,200 to 46,000 tokens ([Strix Benchmarks](https://github.com/JohannesBertens/strix-benchmarks)); thinking off, temperature 0, one request at a time, empty prompt cache, 128 tokens
written. "Up to" is the best speed measured with the file: on these texts, on three programming tasks or in Lemonade. Your speed depends on the text; code is usually faster than prose.

Machine: Ryzen AI Max+ 395 (gfx1151), 128 GB, power profile "performance", about 140 W for the whole chip under load. With a lower power limit the
chip is slower. Weights made from Google's original model.

</details>

> **Earlier files, Super Roc 0.27.1** (2026-12-28, Ryzen AI Max+ 395, gfx1151, 128 GB; engine built with ROCm 7.2.4, running on ROCm 7.13.0): prompt processing **3,338 tok/s**,
> generation **87.7 tok/s**, means of the four texts below.
>
> | tok/s | prose, 4K | code, 4K | prose, 32K | code, 32K |
> |---|---:|---:|---:|---:|
> | Prompt processing | 3,933 | 3,872 | 2,936 | 2,609 |
> | Generation | 78.2 | 114.5 | 71.3 | 86.8 |
>
> Setup: COHERENT, MTP drafter; thinking off; temperature 0, one request, empty prompt cache, 128 tokens written, median of two
> server starts. The texts are public prompts of 3,200 to 46,000 tokens.
>
> In Lemonade, as Lemonade itself reports it (Super Roc 0.27.1, 2026-12-28, Ryzen AI Max+ 395, gfx1151, 128 GB, ROCm 7.13): prompt processing
> **3,200 tok/s** on 15,000- to 23,200-token prompts, generation **115.5 tok/s** on three short coding requests (110.2 to 129.5). Medians of three first runs.

<video controls muted playsinline width="100%" src="https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF/resolve/main/media/gemma-4-26b-a4b.mp4"></video>

*Speed video: the spec card, a live chat answer and about 25 seconds of steady generation on Lemonade's Monitor, recorded with Super Roc 0.27.1 on a Ryzen AI Max+ 395.*

I built these GGUFs from Google's [instruction-tuned Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) for the Ryzen AI Max+ 395 with Radeon 8060S graphics and 128 GB of unified memory. This is the 26B mixture-of-experts model with about 4B active parameters per token.

**Start with [Q4 COHERENT](https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF/resolve/main/gemma-4-26B-A4B-it-Q4_0_ROCMFP4_COHERENT.gguf) (13.45 GiB)** for text. For speculative decoding, also download the [matching Q8 MTP assistant](https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF/resolve/main/mtp-gemma-4-26B-A4B-it-Q8_0.gguf). The model can also run without the assistant. For image input, see the separate vision instructions below.

These are post-training quantizations of the standard IT checkpoint. Google's [QAT release](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) uses separately trained weights. Keep each target with its corresponding assistant.

## Super Roc measurements · December 2026

I tested Q4 COHERENT on one GPU with a single request at a time. Rates are tokens per second. Prompt processing and generation are timed separately. Prompt length, output and runtime affect speed.

### With the files in this repository

| Input tokens | Warm prefill | Generation without MTP | Generation with the included Q8 MTP |
|---:|---:|---:|---:|
| 2,048 | 1,977.7 | 59.85 | 69.08 |
| 8,192 | 1,757.6 | 58.62 | 59.65 |

The prefill and undrafted columns are medians of three runs. The MTP column uses two proposals on a separate fixed continuation at each length, with 128 timed output tokens. Those two drafted continuations matched their respective greedy controls.

### Development results

A separate development build with an adapted [Oneiron MTP assistant](https://huggingface.co/oneiron-dev/gemma-4-26B-A4B-it-MTP-v1-GGUF) produced the following completed answers. That assistant is separate from the Q8 file in this repository.

| Task | Input tokens | Output tokens | Prefill | Generation | End to end |
|---|---:|---:|---:|---:|---:|
| Write an announcement from notes | 2,102 | 91 | 2,330.55 | 76.66 | 2.23 s |
| Explain lunar phases | 51 | 93 | 350.96 | 81.74 | 1.30 s |
| Write a Python function | 54 | 103 | 375.72 | 135.96 | 0.91 s |

These are medians of three runs per task. All three answers matched their target-only controls. The Python function passed 3,280 inputs. The coding rate applies to this function only. On two prose prompts of 2,030 and 2,038 tokens, four-run mean prefill ranged from 2,388 to 2,472 tok/s and generation from 72.07 to 74.35 tok/s with output capped at 128 tokens.

<!-- precision: made from the file headers -->
## Precision: what is in these files

**The new files**

| File | Format | Bits per weight, average | Size |
|---|---|---:|---:|
| `Gemma-4-26B-A4B-it-ROCmFP4-LEAN-w3.gguf` | ROCmFP4 | 4.35 | 13.7 GB |
| `Gemma-4-26B-A4B-it-ROCmFP5-FAST-w3.gguf` | ROCmFP5 | 4.4 | 13.9 GB |
| `Gemma-4-26B-A4B-it-ROCmFP5-COHERENT-w3.gguf` | ROCmFP5 | 5.51 | 17.4 GB |

The average counts every weight in the file. ROCmFP4 stores a weight in 4.25 or 4.5 bits, ROCmFP5 in 5.25 bits; a file can hold both, and small parts at higher precision.

**The earlier files**

| File | Quantization | Bits per weight, average | How the layers are stored | Size |
|---|---|---:|---|---:|
| `gemma-4-26B-A4B-it-Q4_0_ROCMFP4_FAST_COHERENT.gguf` | 4-bit | 4.33 | ROCmFP4 (4.25 bits): experts, attention, feed-forward layers; Q6_K (6.56 bits): input embedding | 13.66 GB |
| `gemma-4-26B-A4B-it-Q4_0_ROCMFP4_COHERENT.gguf` | 4-bit | 4.57 | ROCmFP4 (4.5 bits): experts, attention, feed-forward layers; Q6_K (6.56 bits): input embedding | 14.42 GB |
| `gemma-4-26B-A4B-it-Q6_0_ROCMFPX_AGENT.gguf` | mixed 6- and 8-bit | 7.42 | ROCmFPX, 8-bit (8.25 bits): experts, attention, feed-forward layers; ROCmFPX, 6-bit (6.5 bits): experts, attention, feed-forward layers; Q8_0 (8.5 bits): input embedding | 23.4 GB |
| `gemma-4-26B-A4B-it-Q8_0_ROCMFPX.gguf` | 8-bit | 8.27 | ROCmFPX, 8-bit (8.25 bits): experts, attention, feed-forward layers; Q8_0 (8.5 bits): input embedding | 26.08 GB |
| `gemma-4-26B-A4B-it-Q8_0_ROCMFPX_AGENT.gguf` | 8-bit | 8.39 | Q8_0 (8.5 bits): experts, attention, input embedding, feed-forward layers; ROCmFPX, 8-bit (8.25 bits): experts, attention, feed-forward layers | 26.47 GB |

Routers, norms and scales stay in full precision (FP32).

Extra files: `mmproj-BF16.gguf` BF16/FP32, 1.19 GB; `mtp-gemma-4-26B-A4B-it-Q8_0.gguf` Q8_0, 0.45 GB.

ROCmFP4 is a 4-bit format made for AMD GPUs: 4.25 bits per weight with one scale for 32 weights and 4.5 bits per weight with two scales for 32 weights.
Hugging Face does not know these tensor types yet, so its own label for this repository can show another number. The table is read from the files themselves.
<!-- /precision -->

## Run a text server

Install [Super Roc](https://github.com/kingjones30/superroc/releases) and run this command in the directory containing the two files. Use a build with Gemma 4 26B-A4B support. This is a starting configuration for text generation. The experimental measurements above use development builds.

```bash
superroc serve llm -m gemma-4-26B-A4B-it-Q4_0_ROCMFP4_COHERENT.gguf \
  --host 127.0.0.1 --port 8080 -c 10240 \
  --speculative mtp --mtp-model mtp-gemma-4-26B-A4B-it-Q8_0.gguf
```

Send requests to `http://127.0.0.1:8080/v1/chat/completions`. From Super Roc 0.27.0 on the engine picks the draft length itself. To run without drafting, omit the last line and remove the preceding continuation backslash.

## Other quantizations and compatibility

These files use custom ROCmFP4 or ROCmFPX tensor types. A generic GGUF loader may reject them. The table below preserves the original ROCmFPX llama.cpp measurements for choosing among the files. These are older 300-token decode tests on ROCm 7.2.4, in tok/s, with the first warm-up discarded. They used a different engine and workload from the Super Roc tests above.

| file | ftype | size | BPW | `token_embd` | decode + MTP | decode alone |
|---|---|---|---|---|---|---|
| `gemma-4-26B-A4B-it-Q4_0_ROCMFP4_COHERENT.gguf` | 102 | 13.45 GiB | 4.57 | q6_K | **60.11 t/s** | 54.39 |
| `gemma-4-26B-A4B-it-Q4_0_ROCMFP4_FAST_COHERENT.gguf` | 104 | 12.73 GiB | 4.33 | q6_K | 55.50 t/s | **58.33 t/s** |
| `gemma-4-26B-A4B-it-Q6_0_ROCMFPX_AGENT.gguf` | 114 | 21.81 GiB | 7.42 | q8_0 | 45.33 t/s | 43.39 |
| `gemma-4-26B-A4B-it-Q8_0_ROCMFPX.gguf` | 111 | 24.30 GiB | 8.27 | q8_0 | 46.50 t/s | 41.84 |
| `gemma-4-26B-A4B-it-Q8_0_ROCMFPX_AGENT.gguf` | 115 | 24.67 GiB | 8.39 | q8_0 | **47.58 t/s** | 41.34 |

### ROCmFPX text example

```bash
llama-server -m gemma-4-26B-A4B-it-Q4_0_ROCMFP4_COHERENT.gguf \
  --spec-type draft-mtp --model-draft mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --spec-draft-ngl 999 --spec-draft-n-max 3 \
  -ngl 999 -c 4096 -fa on -fit off -np 1
```

### Vision

Download [mmproj-BF16.gguf](https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF/resolve/main/mmproj-BF16.gguf) for images. **Run vision without MTP.** The ROCmFPX build used here can abort when image input and drafting are enabled together. Start a separate server for vision.

```bash
llama-server -m gemma-4-26B-A4B-it-Q4_0_ROCMFP4_COHERENT.gguf \
  --mmproj mmproj-BF16.gguf -ngl 999 -c 4096 -fa off -fit off
```

## Sources and verification

- Google DeepMind provided [Gemma 4 26B-A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it) and its [assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant). The upstream model card lists Apache 2.0.
- I used the [ROCmFPX](https://github.com/charlie12345/ROCmFPX) quantization tools and tested text generation with [Super Roc](https://github.com/kingjones30/superroc).
- [Original measurements and vision checks](https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF/blob/48f2f3b290d121a1014f87879d02681fc944a0cf/README.md) include the earlier per-run data. The December update refreshes the documentation and measurements. The GGUF files are unchanged.
- [Gemma 4 31B IT for Strix Halo](https://huggingface.co/kingjones777/Gemma-4-31B-it-ROCmFP4-GGUF) is the other size in this comparison.
