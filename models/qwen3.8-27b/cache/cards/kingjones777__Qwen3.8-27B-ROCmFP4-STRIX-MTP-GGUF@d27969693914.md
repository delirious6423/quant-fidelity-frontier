---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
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
  - strix-halo
  - amd-strix-halo
  - gfx1151
  - ryzen-ai-max
  - ryzen-ai-max-395
  - radeon-8060s
  - mtp
  - speculative-decoding
  - reasoning
  - qwen3.5
  - quantized
---

# Qwen3.8-27B — ROCmFP4 for AMD Strix Halo (gfx1151)

> **Super Roc 0.27.3 on Strix Halo: up to 753 tok/s reading prompts, up to 77.0 tok/s writing.** New files, 29 December 2026.
>
> | | File | Size | Prompt processing, up to | Generation, up to | Same next word as the original |
> |---|---|---:|---:|---:|---:|
> | **LEAN** | `Qwen3.8-27B-ROCmFP4-LEAN-w3.gguf` | 15.3 GB | **753 tok/s** | **77.0 tok/s** | 94.5 % |
> | **FAST** | `Qwen3.8-27B-ROCmFP5-FAST-w3.gguf` | 17.4 GB | **602 tok/s** | **68.0 tok/s** | 95.9 % |
> | **COHERENT [quality]** | `Qwen3.8-27B-ROCmFP5-COHERENT-w3.gguf` | 18.4 GB | **577 tok/s** | **60.0 tok/s** | 96.5 % |
>
> *Same next word*: how often the file's first choice for the next word is the one of the full-precision model. LEAN is the smallest and quickest, COHERENT the closest to the original, FAST in between.

> **COHERENT needs [Super Roc 0.28.1](https://github.com/kingjones30/superroc/releases/tag/v0.28.1) or later.** Older versions read two small tables of this file wrongly whenever a step wrote a single word, for example without a drafter. The file is unchanged. LEAN and FAST were never affected.

**Start it** (needs [Super Roc 0.27.3](https://github.com/kingjones30/superroc/releases/tag/v0.27.3) or later):

```sh
hf download kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF Qwen3.8-27B-ROCmFP5-FAST-w3.gguf Qwen3.8-27B-ROCmFP5-FAST-w3.recipe.json mmproj-Qwen3.8-27B-BF16.gguf --local-dir .
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q4_K_M.gguf --local-dir .
superroc serve -i 127.0.0.1 -p 8080 llm -m Qwen3.8-27B-ROCmFP5-FAST-w3.gguf --context 131072 \
  --recipe Qwen3.8-27B-ROCmFP5-FAST-w3.recipe.json --dflash-model Qwen3.8-27B-DFlash2-Q4_K_M.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf
```

Every file has its own `.recipe.json` with the settings it was measured with. `--context` is the length of a chat in tokens; a smaller number needs less memory. Without it the server reserves the longest chat the model can hold.

<details><summary>One complete run over four texts, and the setup</summary>

| Prompt / generation, tok/s | prose, 4K | code, 4K | prose, 32K | code, 32K |
|---|---:|---:|---:|---:|
| LEAN | 753 / 27.4 | 737 / 53.5 | 654 / 24.6 | 621 / 43.3 |
| FAST | 602 / 24.1 | 593 / 46.2 | 540 / 24.6 | 517 / 37.8 |
| COHERENT [quality] | 577 / 22.5 | 570 / 43.6 | 523 / 22.6 | 502 / 36.4 |

The four texts are public prompts of 3,200 to 46,000 tokens ([Strix Benchmarks](https://github.com/JohannesBertens/strix-benchmarks)); thinking off, temperature 0, one request at a time, empty prompt cache, 128 tokens
written. "Up to" is the best speed measured with the file: on these texts, on three programming tasks or in Lemonade. Your speed depends on the text; code is usually faster than prose.

Machine: Ryzen AI Max+ 395 (gfx1151), 128 GB, power profile "performance", about 140 W for the whole chip under load. With a lower power limit the
chip is slower. The programming tasks ran on a second machine of the same kind with a lower power limit. Weights made from Qwen's original model; drafter: z-lab's [DFlash2 drafter](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF).

</details>

> **Earlier files, Super Roc 0.27.1** (2026-12-28, Ryzen AI Max+ 395, gfx1151, 128 GB; engine built with ROCm 7.2.4, running on ROCm 7.13.0): prompt processing **686 tok/s**,
> generation **35.7 tok/s**, means of the four texts below.
>
> | tok/s | prose, 4K | code, 4K | prose, 32K | code, 32K |
> |---|---:|---:|---:|---:|
> | Prompt processing | 740 | 731 | 652 | 619 |
> | Generation | 25.2 | 47.9 | 25.6 | 44.2 |
>
> Setup: the FAST-w2 file, DFlash2 drafter; thinking off; temperature 0, one request, empty prompt cache, 128 tokens written, median of two
> server starts. The texts are public prompts of 3,200 to 46,000 tokens.
>
> In Lemonade, as Lemonade itself reports it (Super Roc 0.27.1, 2026-12-28, Ryzen AI Max+ 395, gfx1151, 128 GB, ROCm 7.13): prompt processing
> **681 tok/s** on 14,400- to 22,200-token prompts, generation **65.1 tok/s** on three short coding requests (60.4 to 74.0). Medians of three first runs.

> **Super Roc 0.27.0** (2026-12-26, AMD Ryzen AI Max+ 395, 128 GB, ROCm 7.2.4): **two new files with better 4-bit weights**. One of them picks the same next
> word as the full-precision model 96.35 % of the time. Three files, three labels: **COHERENT [quality]**, **FAST** and **LEAN**.

<video controls muted playsinline width="100%" src="https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF/resolve/main/media/qwen3.8-27b.mp4"></video>

*Speed video: the spec card, a live chat answer and about 25 seconds of steady generation on Lemonade's Monitor, recorded with Super Roc 0.27.1 on a Ryzen AI Max+ 395.*
<!-- precision: made from the file headers -->
## Precision: what is in these files

**The new files**

| File | Format | Bits per weight, average | Size |
|---|---|---:|---:|
| `Qwen3.8-27B-ROCmFP4-LEAN-w3.gguf` | ROCmFP4 | 4.48 | 15.3 GB |
| `Qwen3.8-27B-ROCmFP5-FAST-w3.gguf` | ROCmFP5 | 5.1 | 17.4 GB |
| `Qwen3.8-27B-ROCmFP5-COHERENT-w3.gguf` | ROCmFP5 | 5.39 | 18.4 GB |

The average counts every weight in the file. ROCmFP4 stores a weight in 4.25 or 4.5 bits, ROCmFP5 in 5.25 bits; a file can hold both, and small parts at higher precision.

**The earlier files**

| File | Quantization | Bits per weight, average | How the layers are stored | Size |
|---|---|---:|---|---:|
| `Qwen3.8-27B-Q4_0_ROCMFP4_FAST.gguf` | 4-bit | 4.25 | ROCmFP4 (4.25 bits): feed-forward layers, attention, recurrent layers, output head, input embedding | 14.3 GB |
| `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX_LEAN.gguf` | 4-bit | 4.34 | ROCmFP4 (4.25 to 4.5 bits): feed-forward layers, attention, recurrent layers, output head; Q5_K (5.5 bits): input embedding | 14.58 GB |
| `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf` | 4-bit | 4.39 | ROCmFP4 (4.25 to 4.5 bits): feed-forward layers, attention, recurrent layers, output head; Q6_K (6.56 bits): input embedding | 14.75 GB |
| `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX-imatrix-headQ6K.gguf` | 4-bit | 4.5 | ROCmFP4 (4.25 to 4.5 bits): feed-forward layers, attention, recurrent layers, built-in draft head; Q6_K (6.56 bits): output head, input embedding | 15.37 GB |
| `Qwen3.8-27B-Q4_0_ROCMFP4_FAST-w2.gguf` | 4-bit | 4.61 | ROCmFP4 (4.25 to 4.5 bits): feed-forward layers, attention, recurrent layers, built-in draft head; Q6_K (6.56 bits): output head, input embedding | 15.73 GB |
| `Qwen3.8-27B-Q4_0_ROCMFP4_COHERENT-w2.gguf` | mixed 4- and 6-bit | 5.97 | Q6_K (6.56 bits): feed-forward layers, output head, input embedding, built-in draft head; ROCmFP4 (4.25 to 4.5 bits): attention, recurrent layers, built-in draft head | 20.39 GB |
| `Qwen3.8-27B-Q8_0_ROCMFPX.gguf` | 8-bit | 8.28 | ROCmFPX, 8-bit (8.25 bits): feed-forward layers, attention, recurrent layers; Q8_0 (8.5 bits): output head, input embedding | 27.82 GB |
| `Qwen3.8-27B-Q8_0_ROCMFPX_AGENT.gguf` | 8-bit | 8.39 | Q8_0 (8.5 bits): feed-forward layers, attention, output head, input embedding; ROCmFPX, 8-bit (8.25 bits): feed-forward layers, attention, recurrent layers | 28.2 GB |

Norms and scales stay in full precision (FP32).

Extra files: `mmproj-Qwen3.8-27B-BF16.gguf` BF16, 0.93 GB; `mtp-Qwen3.8-27B-Q4_0.gguf` Q4_0, 1.67 GB; `mtp-Qwen3.8-27B-Q8_0.gguf` Q8_0, 3.15 GB.

ROCmFP4 is a 4-bit format made for AMD GPUs: 4.25 bits per weight with one scale for 32 weights and 4.5 bits per weight with two scales for 32 weights.
Hugging Face does not know these tensor types yet, so its own label for this repository can show another number. The table is read from the files themselves.
<!-- /precision -->

## Other AMD GPUs (preview)

The speeds on this card are measured on Strix Halo (Ryzen AI Max+ 395, gfx1151), the chip Super Roc is tuned for. A preview build also runs on RDNA 3 (gfx1100, gfx1101, gfx1102, gfx1103), other RDNA 3.5 (gfx1150, gfx1152) and RDNA 4 (gfx1200, gfx1201): [preview builds of 0.27.3](https://github.com/kingjones30/superroc/releases/tag/amd-preview-0.27.3). A GPU with less memory than the model can keep some layers in system memory, at lower speed. No speeds are published for these chips yet; please report what works and what fails in [issue #4](https://github.com/kingjones30/superroc/issues/4).

## Three files: COHERENT [quality], FAST, LEAN

| label | file | size | divergence from the full model (KL) | same next word |
|---|---|---:|---:|---:|
| **COHERENT [quality]** | `Qwen3.8-27B-Q4_0_ROCMFP4_COHERENT-w2.gguf` | 20.4 GB | 0.0059 | 96.35 % |
| **FAST** | `Qwen3.8-27B-Q4_0_ROCMFP4_FAST-w2.gguf` | 15.7 GB | 0.0173 | 94.26 % |
| **LEAN** | `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX-imatrix-headQ6K.gguf` | 15.4 GB | 0.0271 | 92.56 % |

- **COHERENT [quality]**: the feed-forward layers in 6 bits, everything else in the new 4-bit weights. The closest to the original.
- **FAST**: every layer in the new 4-bit weights. As quick as LEAN over the four texts below and closer to the original: the one to start with.
- **LEAN**: the smallest, the file of October. It also runs on older releases; the two new files need **Super Roc 0.27.0 or later**.

"Same next word" compares the most likely next word with the full-precision (BF16) model at 5,120 positions of chat text, the model alone without a drafter.
All three files were scored on the same text with the same program.

**How the new files were made:** `superroc-quant` from the BF16 model with an importance matrix; the step values fit the weights better, and the rounding takes
the model's own input statistics into account.

**Generation, tok/s** (public [Strix Benchmarks](https://github.com/JohannesBertens/strix-benchmarks) prompts, 128 generated tokens, temperature 0, thinking off, one request at a time, empty prompt cache, median of three fresh servers, DFlash2 drafter):

| | prose 4K | code 4K | prose 32K | code 32K |
|---|---:|---:|---:|---:|
| COHERENT [quality] | 20.9 | 44.7 | 19.0 | 38.6 |
| FAST | 25.0 | 50.6 | 25.5 | 43.8 |
| LEAN | 26.9 | 55.5 | 23.7 | 40.2 |

**Prompt processing, tok/s**, same runs:

| | prose 4K | code 4K | prose 32K | code 32K |
|---|---:|---:|---:|---:|
| COHERENT [quality] | 632 | 606 | 560 | 530 |
| FAST | 669 | 640 | 587 | 550 |
| LEAN | 672 | 640 | 589 | 553 |

The drafter decides how fast a reply comes: it guesses code better than prose. Between the three rounds a number moved by 2 % at most.

```sh
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q4_K_M.gguf --local-dir qwen38
hf download kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF Qwen3.8-27B-Q4_0_ROCMFP4_FAST-w2.gguf --local-dir qwen38
superroc serve llm -m qwen38/Qwen3.8-27B-Q4_0_ROCMFP4_FAST-w2.gguf --context 65536 \
  --speculative dflash2 --dflash-model qwen38/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
```
[Super Roc](https://github.com/kingjones30/superroc)

## LEAN in detail (2026-10-25): `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX-imatrix-headQ6K.gguf`

The ROCmFP4 files already in this repository (STRIX, STRIX_LEAN and FAST) are built without importance weighting. This file keeps the STRIX recipe but adds importance-matrix weighting from an agentic calibration imatrix, and raises the output head and the token embedding to Q6_K. The numbers below pair it with the DFlash2 draft head rather than the in-repo MTP head.

**How it was built:**
- Tool: `superroc-quant`, recipe STRIX, weighted with the agentic imatrix.
- Tensor overrides: `output.weight` and `token_embd.weight` at Q6_K; census 866 tensors (82 at type 100, 421 at type 101).
- The exact command line was not recorded.

**Measured on Super ROC**, release 0.22.8, 2026-12-13 (AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4; one request at a time, temperature 0, cold prompt cache):

| Measurement | Result |
|---|---:|
| Prompt processing, 1566-token prompt | 680.0 tok/s |
| Generation after that prompt (up to 256 tokens) | 31.0 tok/s |
| Prompt processing, 13384-token prompt | 663.6 tok/s |
| Generation after that prompt | 23.4 tok/s |
| Prompt processing, 26821-token prompt | 627.7 tok/s |
| Generation after that prompt | 22.0 tok/s |
| Code generation, 6 prompts, up to 256 tokens each, mean (range) | 64.0 tok/s (53.0-81.2) |
| Drafted tokens accepted on those prompts | 1078/1467 |
| Tool calls correct, tool_choice required / auto | 7/7 / 7/7 |

**Quality** (measured with Super ROC's perplexity tool on a 6K-token long-text corpus, context 4096, and against BF16 logits on wikitext-2, 16 x 512 tokens): perplexity 5.2830, KL divergence 0.033983, top-1 agreement 91.078 %. The stock Unsloth UD-Q4_K_XL file measures 5.1989, 0.006348 and 95.858 % on the same tests.

**Run it with Super ROC** (https://github.com/kingjones30/superroc):
```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Qwen3.8-27B-Q4_0_ROCMFP4_STRIX-imatrix-headQ6K.gguf --served-model-name qwen3.8-27b --context 32768 --speculative dflash2 --dflash-model /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
```


## The three files of August (for the ROCmFPX fork of llama.cpp)

Everything from here to the end of the page is about `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf`, `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX_LEAN.gguf` and
`Qwen3.8-27B-Q4_0_ROCMFP4_FAST.gguf` (without `w2` in the name), as published in August 2026. For Super Roc take one of the three files at the top of this page.

Three ROCmFP4 quantisations of **Qwen3.8-27B** for AMD Ryzen AI Max+ 395 / Radeon 8060S / gfx1151,
bundled with the multi-token-prediction draft head. ROCmFP4 is a runtime tensor format that comes
from the [ROCmFPX](https://github.com/charlie12345/ROCmFPX) fork of llama.cpp. [Super Roc](https://github.com/kingjones30/superroc) reads it too.

The headline here is not the quantisation on its own — it is **what the MTP head is worth once it is
tuned**, which turns out to be more than the quantisation itself.

| Metric | Result |
| --- | ---: |
| Quantization | ROCmFP4 (ggml types 103 / 105 / 106), 3 variants |
| Model size | 13.33 – 13.75 GiB |
| Effective BPW | 4.25 – 4.39 (measured, not advertised) |
| Tested hardware | AMD Ryzen AI Max+ 395 (Strix Halo), 128 GB unified |
| GPU | Radeon 8060S, gfx1151 |
| ROCm version | 7.2.4 |
| **8K decode, MTP tuned** | **30.30 tok/s** (vs 10.70 for Q4_K_M — **2.83×**) |
| 8K decode, no speculation | 13.46 tok/s (vs 10.70 — 1.26×) |
| 32K decode, no speculation | 12.58 tok/s (vs 10.12 — 1.24×) |
| Prompt processing, 8K | 317.6 tok/s (vs 306.0 for Q4_K_M) |
| Perplexity (wikitext-2, held out) | **5.8877 ± 0.068** vs **5.8926 ± 0.069** for Q4_K_M — parity |
| Cold load, 13.7 GiB with `-dio` | 6.3 s (vs 9.4 s for Q4_K_M) |
| MTP acceptance | 0.926 at `n-max 4` |
| Context validated | 65536 — see *Not yet measured* |
| Vision | ✅ **4/4 on spatial ground truth, and works with `-fa on`** |
| Tool calling | ✅ **7/7 — and 7/7 again with thinking enabled** |

## Why this build?

- **2.83× the decode of a standard Q4_K_M** on the same box, same binary, same flags — 30.30 vs
  10.70 tok/s, once the MTP head is tuned
- **Perplexity parity at 22% smaller**: 5.8877 vs 5.8926, a 0.08% difference against ±1.2% error
  bars. No measurable quality cost for the missing bits.
- **The MTP depth curve is published.** llama.cpp's default `--spec-draft-n-max` is **16**, which on
  this model gives roughly *half* the achievable throughput. The optimum is **3–4**.
- **Prefill improves rather than regressing** (+3.8%), which is unusual for a ROCmFP4 build
- Cold load in **6.3 s**
- Every number below came off a quiesced machine with a **0.08% measured noise floor**

## Which of these three older files?

**Start with `STRIX`.** All three variants measured *identical* in speed, so there is no speed reason
to take fewer bits.

Ryzen AI Max+ 395, ROCm 7.2.4, ctx 65536, batch 1, greedy (`temp 0`, `top_k 1`), `ignore_eos` so every
arm generates exactly 256 tokens, unique nonce per request and `cache_prompt: false` so the prefix
cache never serves a hit (`cached_tokens = 0` verified on every run). Median of 3–5 reps.

| Build | ftype | Size | BPW | TG 8K (no spec) | TG 8K (MTP) | PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`ROCmFP4-STRIX`** | 105 | 13.75 GiB | 4.39 | 13.46 | **30.30** | 5.8877 |
| `ROCmFP4-STRIX_LEAN` | 106 | 13.59 GiB | 4.34 | 13.46 | — | 5.8871 |
| `ROCmFP4-FAST` | 103 | 13.33 GiB | 4.25 | 13.44 | 30.13 | 5.9233 |
| *`Q4_K_M`* (reference, ggml-org) | — | 17.67 GiB | — | 10.70 | — | 5.8926 |

> **The variants are speed-equivalent, and that is the finding.** 13.44 / 13.46 / 13.46 tok/s is a
> **0.15% spread** — smaller than most measurement noise, and this instrument's noise floor is 0.08%.
> The ftype names imply a size/speed trade that does not materialise on this architecture: decode
> here is not purely weight-bandwidth-bound, so shaving 3% off the file buys nothing. Take the bits.

**`FAST` (103) is therefore dominated on this model** — the same speed as `STRIX` but the highest
perplexity of the three, and the only one above the Q4_K_M reference. It is published for
completeness and for anyone who wants the smallest file, not because it is a good default. (On other
architectures `FAST` genuinely is faster; on this one it is not.)

`STRIX` and `STRIX_LEAN` are indistinguishable in perplexity (5.8877 vs 5.8871, ±0.068) and that gap
should **not** be read as ranking them — `STRIX` is recommended on bit-count. Note also that
perplexity measures next-token prediction on prose; it is not a proxy for code-execution
correctness, where the extra bits in `STRIX` have mattered on other models.

`ROCmFP4-BASE` (ftype 100) is **not** published here: it is larger and, on every axis measured, not
better.

## Quick start

```bash
hf download kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf mtp-Qwen3.8-27B-Q4_0.gguf --local-dir qwen38
```

```bash
llama-server \
  -m qwen38/Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf \
  --spec-type draft-mtp \
  --model-draft qwen38/mtp-Qwen3.8-27B-Q4_0.gguf \
  --spec-draft-ngl 99 --spec-draft-device ROCm0 \
  --spec-draft-n-max 4 --spec-draft-n-min 0 --spec-draft-p-min 0.0 \
  -ngl 999 -fa on -dio --jinja -fit off --parallel 1 -dev ROCm0 \
  -c 65536 --host 127.0.0.1 --port 8080
```

The ROCm environment prefix is mandatory on a machine that also has a Vulkan llama.cpp build,
to avoid a soname clash:

```bash
env LD_LIBRARY_PATH=/path/to/ROCmFPX/build/bin:/opt/rocm/lib \
    HSA_OVERRIDE_GFX_VERSION=11.5.1 GGML_HIP_ENABLE_UNIFIED_MEMORY=1 llama-server ...
```

Requires a llama.cpp built with ROCmFP4 support (ggml types 100–106). Stock llama.cpp rejects these
tensor types.

### Four flags that matter more than which file you pick

| Flag | Why |
| --- | --- |
| `--spec-draft-n-max 4` | **The default is 16**, which lands far down the far side of the curve — 19.17 tok/s at `n-max 12` versus 30.30 at 4. This single flag is worth more than the quantisation choice. |
| `--spec-draft-ngl 99` | Without it the draft head can be placed on CPU and the speculative gain disappears entirely. |
| `--jinja` | Required, or `chat_template_kwargs` are **silently ignored** — including the thinking controls below. |
| `-fit off` | llama.cpp's autofit reads `MemAvailable` on integrated GPUs, and that is at its lowest right after a model unload. Leaving it on can silently shrink context or push tensors to CPU. |

`-dio` is also worth setting: it cold-loads the 13.7 GiB file in 6.3 s.

> ### ⚠️ If the MTP draft command crashes on your build
> The separate-model `draft-mtp` path has known bugs in the legacy `charlie12345/ROCmFPX`
> line — reported on **Windows 11 / gfx1151 / HIP SDK 7.2** (five stacked bugs, ending in an
> h-row width mismatch in the draft's embedding buffer).
>
> **Fix: build the official repo instead — no patches needed.**
>
> ```bash
> git clone https://github.com/ROCmFPX/ROCmFPX.git
> ```
>
> The MTP path was reworked there (unified `n_embd_out` row widths, `t_h_nextn` reset in
> `llm_graph_result::reset()`, `ctx_other` wired centrally), which covers the whole chain.
> Reported and verified on that configuration: 24–31 tok/s, coherent output, tool calling working.
> Legacy-line patch: [PR #109](https://github.com/charlie12345/ROCmFPX/pull/109).
>
> Linux builds on the legacy line are not known to be affected.


## Speculative decoding (MTP)

Qwen3.8-27B ships a **multi-token-prediction head** — `nextn_predict_layers = 1`, published
separately by [ggml-org](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) as an 18-tensor draft
model (`block_count = 65`: the 64 base layers plus one nextn layer, with its own embeddings and
output head). The quants in this repository contain the 64 base layers only; the head is a separate
`--model-draft` file and is bundled here.

| `--spec-draft-n-max` | decode @8K | vs Q4_K_M | acceptance |
| ---: | ---: | ---: | ---: |
| off | 13.46 | 1.26× | — |
| 1 | 21.74 | 2.03× | 0.881 |
| 2 | 27.79 | 2.60× | 0.917 |
| 3 | 30.13 | 2.82× | 0.875 |
| **4** | **30.30** | **2.83×** | **0.926** |
| 5 | 27.52 | 2.57× | 0.844 |
| 6 | 27.55 | 2.58× | 0.900 |
| 8 | 21.87 | 2.04× | 0.875 |
| 12 | 19.17 | 1.79× | 0.845 |

Classic rise / knee / decline: past `n-max 4` the draft head's cost grows linearly while acceptance
compounds downward, and wasted draft work dominates.

**⚠️ Use the Q4_0 draft head, not Q8_0.** The head's per-step cost is dominated by its output
projection over a 248K-token vocabulary, so the cheaper head is *faster end to end* at equal or
better acceptance — and the advantage widens with depth: **+6.0%** at `n-max 1`, **+10.2%** at
`n-max 2`. Both are bundled so you can check this yourself.

### A faster path exists — external sidecar + custom build (~45 tok/s)

The MTP numbers above are what **this repository's own files** do under a ROCmFPX build. A different
combination measures **~50 % faster**, at the cost of two things this repo does not ship:

| config | code | prose | reason | json | accept |
|---|---:|---:|---:|---:|---:|
| this repo, MTP `n-max 4`, gate open (below) | 30.30 | — | — | — | 0.544–0.93 |
| **`FAST` target + DFlash2 sidecar, adaptive drafting** | **45.44** | **48.26** | **46.85** | **46.03** | **0.95+** |

At **~21k context** the same config sustains **32.3 tok/s** with full-length generations.

Verified independently at 9 reps/workload: **0 truncations in 36 generations**, every one reaching the
full 400 tokens. The mechanism is acceptance — adaptive draft length holds **0.95+** where fixed `n`
settles around 0.54.

**What you need beyond this repo:**
1. The **`Qwen3.8-27B-Q4_0_ROCMFP4_FAST.gguf`** target — already here.
2. A **DFlash2 draft sidecar**, third-party:
   [`agentionai/Qwen3.8-27B-DFlash2-ROCmFP4-FAST-GGUF`](https://huggingface.co/agentionai/Qwen3.8-27B-DFlash2-ROCmFP4-FAST-GGUF)
   (0.96 GiB, derived from [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)).
   **Not our work** — credit to those authors.
3. A **source build** of [LaurentZuijdwijk/llama.cpp](https://github.com/LaurentZuijdwijk/llama.cpp),
   which adds `--spec-draft-adaptive`. Its prebuilt Linux asset did not run on our box
   (`OPENSSL_3.3.0 not found`, `GLIBC_2.43 not found` against OpenSSL 3.0.13 / glibc 2.39) — build it.

```bash
llama-server \
  -m Qwen3.8-27B-Q4_0_ROCMFP4_FAST.gguf \
  -md Qwen3.8-27B-DFlash2-Q4_0_ROCMFP4_FAST.gguf \
  --spec-type draft-dflash --spec-draft-adaptive \
  --spec-draft-n-min 3 --spec-draft-n-max 7 --spec-draft-ngl 99 \
  -ngl 999 -fa on --no-mmap -fit off -b 2048 -ub 1024 -t 16 -c 32768
```

> ### ⚠️ Two flags are load-bearing — omit either and it breaks
>
> **`--spec-draft-p-min 0.10`** — this build defaults to **`0.00`**, i.e. *no* confidence gate on the
> draft. Without it a low-probability EOS proposed at position 0 is accepted unchallenged and the request
> returns **exactly 1 token, empty, with no error and `/health` still 200**. We measured **6/28** such
> failures ungated at short context, and **every** request failing at ~21k context. With the gate:
> **0/40 truncations** shallow and full-length generation at 21k. It costs nothing — 45.61 vs 45.63 tok/s.
>
> **`--chat-template-file`** (the model's own template, extractable from the GGUF's
> `tokenizer.chat_template`) — without it this build does not render tool definitions and the model
> replies *"I don't have any weather tools available"*. With it: `finish_reason: tool_calls`.

> Backend note: this path runs on **Vulkan**. That contradicts our own earlier finding that Vulkan
> loses on this model and cannot do MTP — true of the ROCmFPX Vulkan backend, not of this fork's.

**MTP costs about 6% of prefill** (326 → 293 tok/s at 8K). That is the honest trade against ~2.2×
decode.

For scale: the memory-bandwidth ceiling for a *dense* 27B at ~13.7 GiB on this hardware is roughly
**18.6 tok/s**. Speculative decoding clears it because several tokens are produced per weight read.
This is a dense model — all 27B parameters are read on every token — which is why the ceiling is low
and why MTP matters so much more here than it would on a sparse MoE.

## Tool calling

**7/7, and 7/7 again with thinking enabled.** Run against this build through llama-swap, scored on
whether llama.cpp populates **native `tool_calls`** — raw XML appearing in `content` counts as a
failure, since that is the known breakage when the parser does not match the template's format.

| Case | thinking (`reasoning_effort: low`) | non-thinking |
| --- | --- | --- |
| multi-arg (string / int / bool) | ✅ | ✅ |
| nested object argument | ✅ | ✅ |
| enum constraint | ✅ | ✅ |
| correctly declines (no spurious call) | ✅ | ✅ |
| multi-turn tool-result follow-up | ✅ | ✅ |
| streaming tool-call deltas | ✅ | ✅ |
| **two parallel calls in one turn** | ✅ | ✅ |
| **Total** | **7/7** | **7/7** |

⭐ **Tool calling and reasoning are not mutually exclusive on this model.** Both arms scored 7/7, so
you can run tools with `reasoning_effort` active — no need to disable thinking for agent work.

⭐ **Parallel calls work.** This is worth calling out because it is a common failure point: several
open-weight models emit only the first call when asked for two in one turn. This one returns both.

Requires **`--jinja`**. The template emits the XML-style Qwen3-Coder tool format
(`<tool_call><function=name><parameter=arg>…`), and llama.cpp parses it into native `tool_calls` —
verified with nested objects surviving as real JSON objects rather than flattened strings.

Raw example (nested object, as returned):

```json
{"name": "book_flight",
 "arguments": {"passenger": {"name": "Alice Smith", "age": 34},
               "route": "LHR-JFK", "cabin": "business"}}
```

## Vision

Works, and is verified for **spatial correctness** rather than plausible-sounding output. A
four-quadrant colour image is scored on whether each colour lands in the *right* corner — a
misapplied attention mask names colours confidently but places them wrongly, so this distinguishes
a working projector from a fluent-but-broken one.

| `-fa` | Result |
| --- | ---: |
| `on` | **4/4** |
| `off` | **4/4** |

```bash
llama-server -m Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf \
  --mmproj mmproj-Qwen3.8-27B-BF16.gguf \
  -ngl 999 -fa on -dio --jinja -c 16384
```

**Vision does not require `-fa off` on this model.** Both settings scored 4/4, so text and images
can be served from one endpoint with flash attention enabled — there is no accuracy-versus-speed
split to manage here.

## Architecture note

Qwen3.8-27B is **dense with hybrid attention**: 64 layers, `full_attention_interval = 4`, so 16
full-attention layers and 48 linear/SSM layers.

Two practical consequences:

- **KV cache is cheap.** Only 16 of 64 layers grow with context, so decode barely decays with length
  — 13.46 tok/s at 8K versus 12.58 at 32K, a 6.5% drop over 4× the context.
- **Prompt caching works on Super Roc.** It keeps each conversation's state between turns (the
  attention rows and the recurrent state of the linear-attention layers), so a second turn prefills
  only its new tokens: 8,511 of 8,532 prompt tokens came from the cache in a measured second turn,
  and 99.98 % on a 107K-token conversation. Stock llama.cpp builds without hybrid-memory reuse report
  `forcing full prompt re-processing due to lack of cache data (SWA or hybrid/recurrent memory)` and
  reprocess the entire prompt every turn; that is a server limitation, not a property of these quants
  (see the llama.cpp MTP prompt-cache fix below).

## Sampling

Qwen publishes two profiles. Note `repetition_penalty` stays at 1.0 in both — the intended lever is
`presence_penalty`.

| | thinking | instruct (non-thinking) |
| --- | ---: | ---: |
| `temperature` | 1.0 | 0.7 |
| `top_p` | 0.95 | 0.80 |
| `top_k` | 20 | 20 |
| `min_p` | 0.0 | 0.0 |
| `presence_penalty` | 0.0 | 1.5 |
| `repetition_penalty` | 1.0 | 1.0 |

`presence_penalty` above 1.5 can cause language mixing.

### ⛔ The reasoning-effort trap

Thinking is **on by default at `reasoning_effort: "xhigh"`**. With a small `max_tokens` the whole
budget goes to reasoning and `content` comes back **empty** — the model looks broken when it is not.

The chat template accepts **only** `xhigh`, `medium`, `low`. Anything else raises:

```
Unexpected reasoning effort {...}. Supported types are xhigh (default), medium, and low.
```

In particular **`reasoning_effort: "none"` is not valid and will throw.** To disable thinking, use
the separate flag:

```
--chat-template-kwargs '{"enable_thinking":false}'
```

To keep thinking but bound it, use `'{"reasoning_effort":"low"}'`.

## Quantization methodology

```bash
# 1. measure the real BPW first — the help text is not reliable
llama-quantize --dry-run Qwen3.8-27B-BF16.gguf /tmp/x.gguf Q4_0_ROCMFP4_STRIX 8

# 2. quantize (~150 s for 27B at 16 threads)
llama-quantize Qwen3.8-27B-BF16.gguf Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf Q4_0_ROCMFP4_STRIX 16
```

Source: `Qwen3.8-27B-BF16.gguf` (50.11 GiB, 851 tensors) from
[ggml-org/Qwen3.8-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF). Architecture is
`qwen35`, already supported by the ROCmFPX fork — **no porting was required for this model.**

The dry-run step is not ceremony: the help text advertises STRIX at ~4.49 BPW and the real figure
here is **4.39**.

These were produced on the quantizer's **unweighted reference path**. The fork also has an
importance-matrix path (`rocmfp4_quantize_row_*_weighted`, with an exhaustive weighted scale search)
which is not used here — see *Not yet measured*.

## Files

| File | Size | Role |
| --- | ---: | --- |
| `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf` | 13.75 GiB | model — **recommended** |
| `Qwen3.8-27B-Q4_0_ROCMFP4_STRIX_LEAN.gguf` | 13.59 GiB | model — equivalent to STRIX on every measure taken |
| `Qwen3.8-27B-Q4_0_ROCMFP4_FAST.gguf` | 13.33 GiB | model — smallest, but no faster and slightly worse PPL |
| `mtp-Qwen3.8-27B-Q4_0.gguf` | 1.56 GiB | MTP draft head (ggml-org's, unmodified) — **use this** |
| `mtp-Qwen3.8-27B-Q8_0.gguf` | 2.95 GiB | MTP draft head, higher precision — measurably slower |
| `mmproj-Qwen3.8-27B-BF16.gguf` | 0.87 GiB | vision projector (ggml-org's, unmodified) — verified 4/4 |

The draft heads are redistributed unmodified from
[ggml-org/Qwen3.8-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) so the repo is
self-contained.

## Not yet measured

Listed so nobody mistakes absence for a pass:

| Test | Status |
| --- | --- |
| Context scaling beyond 65536 (native is 262144) | ❓ only 8K and 32K prompts measured |
| Vision beyond the spatial smoke test (OCR, charts, video) | ❓ only 4-quadrant placement verified |
| Multi-step agentic loop (plan → act → observe → finish) | ❓ not run; the 7 tool cases are single-step plus one follow-up |
| Imatrix-weighted ROCmFP4 build | ❓ not built — the fork supports it; these use the reference path |
| KL divergence vs BF16 | ❓ not measured (perplexity is) |
| MMLU-Pro, GPQA, GSM8K, HumanEval+ | ❓ not run |
| Long-context needle retrieval | ❓ not run |
| Sustained multi-thousand-token generation | ❓ not measured |
| Independent reproduction | ❓ none yet |

**Perplexity caveat.** 40 chunks at ctx 2048 on held-out wikitext-2 (never used for any calibration
here). It is a regression guard strong enough to say *no measurable quality loss versus Q4_K_M*; it
is not a capability benchmark and says nothing about coding, tool use or long-context behaviour.

## Known issues

1. **Vulkan / CUDA / CPU cannot load these files** — ROCmFP4 is a ROCm-only tensor format.
2. **Prompt reuse needs a server that keeps recurrent state.** Super Roc does (8,511 of 8,532 prompt
   tokens cached on turn 2); stock llama.cpp builds without hybrid-memory reuse reprocess the full prompt every turn.
3. **Small `max_tokens` returns empty `content`** — the budget goes to reasoning. Allow several
   hundred tokens, or set `enable_thinking: false`.
4. **`reasoning_effort: "none"` throws** — it is not a valid value despite appearing in some
   third-party documentation. Use `enable_thinking: false`.
5. **`--spec-draft-n-max` defaults to 16**, roughly halving throughput on this model.

## Independent results

None yet. If you run this build, please open a discussion with hardware, GPU, ROCm version, runtime
commit, exact command, context, prompt-processing tok/s, generation tok/s and peak RAM. Independent
reproductions will be listed separately from author benchmarks and carry more weight.

## License and attribution

Base model and MTP draft head are the Qwen team's, under Apache 2.0. ROCmFP4 quantisation types are
from the ROCmFPX fork of llama.cpp. This repository contains the quantised weights and the
measurements above.

<!-- CREDITS:START -->

## Acknowledgements

**[ROCmFPX](https://github.com/charlie12345/ROCmFPX) — maintained by
[`charlie12345`](https://github.com/charlie12345)**
The ROCmFP4 / ROCmFPX tensor formats (ggml types 100–106) come from this fork. [Super Roc](https://github.com/kingjones30/superroc) reads the 4-bit types 100 and 101 and the 8-bit type 103 too. The
three files of August were produced with its `llama-quantize` and run on its runtime; the files at the top of this page are for Super Roc. Licensed MIT, based on
upstream llama.cpp.

**[llama.cpp](https://github.com/ggml-org/llama.cpp) — ggml-org and contributors**
The inference engine, GGUF format and conversion tooling everything here is built on, and the source
of the BF16 and MTP GGUFs used.

**[AMD ROCm](https://github.com/ROCm/ROCm)** — the compute platform these builds target, ROCm 7.2.4
on gfx1151 / Radeon 8060S.

**[Qwen team](https://huggingface.co/Qwen)** — the base model, its MTP head and its licence are
theirs. This repository contributes quantisation and measurement only.

If you use these files, please credit ROCmFPX alongside this repository.

<!-- CREDITS:END -->

## 🩹 Prompt caching with the MTP draft head — fixed

**Reported by a user of this repo:** with `--spec-type draft-mtp` loaded, `llama-server` disabled
prefix caching entirely. Every agentic turn reprocessed the whole prompt. Reproduced here on an
8045-token stable prefix:

| config | prompt_n | cache_n | prompt_ms |
|---|---|---|---|
| no draft head | 519 | 7526 reused | 1 908 |
| **draft head (the defect)** | 8045 | **0** | **27 948** |
| **draft head + this patch** | **4** | **5101** | **100** |

**279× less prompt processing per turn**, with MTP still drafting.

### Root cause
The saved speculative state is the **MTP boundary** — the target model's pre-norm hidden row at the
cached prompt's *exact end position*. Any partial-prefix reuse would leave it describing a position
that no longer exists, so the server demanded an exact full-prefix match and otherwise reprocessed
cold, erasing its own context checkpoints on the way.

### The fix
`patches/mtp-prompt-cache-fix.patch` (4 files, applies to `2809dc5`) captures the speculative
boundary **inside the context checkpoint** (`common_prompt_checkpoint::data_spec`).
`create_checkpoint` runs between decode batches — exactly where that boundary is valid — so exact
state is saved and restored **together with the KV**, never rebuilt.

⛔ Two approaches were tried first and **rejected**: rebuilding the boundary from a zero-fill
changed the model's output (deterministically, 3/3), and truncating the KV back to the reuse point
is impossible here — the bounded rollback window is **4 tokens** against the 333 a real turn needs.
Exact state restore is the only shape that preserves output.

### Verification
Independently gated **10/10**: same prompt cold vs warm, `temperature 0`, byte-identical every run,
with the cache genuinely engaged (`cache_n=5101`, not a vacuous pass). The output hash also matches
the **unpatched** build, so behaviour is unchanged. Fails closed — an unreachable rollback logs
`reason=spec-checkpoint-missing` and cold-reprocesses rather than guessing.

### Related upstream
This is the same family as open llama.cpp issues
[#20225](https://github.com/ggml-org/llama.cpp/issues/20225),
[#19794](https://github.com/ggml-org/llama.cpp/issues/19794) and
[#24055](https://github.com/ggml-org/llama.cpp/issues/24055) — checkpoints being invalidated on
hybrid/recurrent models. This patch is **not** upstreamed; it is offered here as-is.
