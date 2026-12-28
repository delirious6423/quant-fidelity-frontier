---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
  - gguf
  - llama.cpp
  - rocm
  - amd
  - rocmfp4
  - rocmfpx
  - strix-halo
  - gfx1151
  - uncensored
  - abliterated
  - mtp
  - speculative-decoding
pipeline_tag: text-generation
---

# Qwen3.8-27B Uncensored — ROCmFP4 for AMD Strix Halo (gfx1151)

> **Super Roc 0.27.1 on Strix Halo**, in Lemonade and as Lemonade itself reports it (2026-12-28, Ryzen AI Max+ 395, gfx1151, 128 GB, ROCm 7.13): prompt processing
> **768 tok/s** on 14,400- to 22,100-token prompts, generation **46.2 tok/s** on three short coding requests (45.8 to 54.8). Medians of three first runs.

> **Super Roc 0.26.6 in Lemonade on Strix Halo** (Ryzen AI Max+ 395, gfx1151, 128 GiB): prompt processing **720 tok/s** on 14,400- to 22,200-token prompts and
> generation **44.4 tok/s**, medians of three first-run requests (nothing from the prompt cache), as Lemonade reports them, with
> the MTP drafter (4 draft tokens) and prompt lookup.

<video controls muted playsinline width="100%" src="https://huggingface.co/kingjones777/Qwen3.8-27B-Uncensored-ROCmFP4-STRIX-MTP-GGUF/resolve/main/media/qwen3.8-27b-uncensored.mp4"></video>

*Speed video: the spec card, a live chat answer and about 25 seconds of steady generation on Lemonade's Monitor, recorded with Super Roc 0.27.1 on a Ryzen AI Max+ 395.*

> Earlier measurement: Super Roc speed (release 0.20.0, Ryzen AI Max+ 395, 128 GB): prompt processing 610.8 tok/s, generation 14.73 tok/s, code 14.8 tok/s.
Uncensored ROCmFP4 quantisations of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), built with the **same ROCmFPX pipeline and the same card ftypes** as [`kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF`](https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF).

**Research artifact.** Abliteration removes content-refusal. It does not add capability. Do not ship this as a product default. The aligned repo remains the serving default.

| Metric | Result |
| --- | --- |
| Quantization | ROCmFP4 **103 FAST** + **106 STRIX_LEAN**; also Q6 114/116 |
| Source | Qwen3.8-27B BF16 GGUF |
| Hardware | Ryzen AI Max+ 395 / Radeon 8060S / gfx1151 / 128 GB / ROCm 7.2.4 |
| Drafter | `mtp-Qwen3.8-27B-Q4_0.gguf`, `--spec-draft-n-max 4` |
| Unc FAST 103 decode @8K MTP | prose **23.08** · code **42.80** tok/s |
| Unc STRIX_LEAN 106 decode @8K MTP | prose **24.73** · code **42.70** tok/s |
| Aligned STRIX 105 MTP n=4 (published) | **30.30 tok/s** |
| Aligned STRIX_LEAN 106 (published) | 13.59 GiB, PPL 5.8871, same speed as STRIX |

<!-- superroc:start -->
<!-- precision: made from the file headers -->
## Precision: what is in these files

| File | Quantization | Bits per weight, average | How the layers are stored | Size |
|---|---|---:|---|---:|
| `Qwen3.8-27B-Uncensored-ROCmFP4-FAST.gguf` | 4-bit | 4.25 | ROCmFP4 (4.25 bits): feed-forward layers, attention, recurrent layers, output head, input embedding | 14.3 GB |
| `Qwen3.8-27B-Uncensored-ROCmFP4-STRIX_LEAN.gguf` | 4-bit | 4.34 | ROCmFP4 (4.25 to 4.5 bits): feed-forward layers, attention, recurrent layers, output head; Q5_K (5.5 bits): input embedding | 14.58 GB |
| `Qwen3.8-27B-Uncensored-Q6_0_ROCMFPX_LEAN.gguf` | 6-bit | 6.5 | ROCmFPX, 6-bit (6.5 bits): feed-forward layers, attention, recurrent layers, output head, input embedding | 21.86 GB |
| `Qwen3.8-27B-Uncensored-Q6_0_ROCMFPX_AGENT.gguf` | mixed 6- and 8-bit | 7.39 | ROCmFPX, 8-bit (8.25 bits): feed-forward layers, attention, output head, input embedding; ROCmFPX, 6-bit (6.5 bits): feed-forward layers, attention, recurrent layers | 24.85 GB |

Norms and scales stay in full precision (FP32).

Extra files: `mmproj-Qwen3.8-27B-Q8_0.gguf` Q8_0/FP16, 0.63 GB; `mtp-Qwen3.8-27B-Q4_0.gguf` Q4_0, 1.67 GB.

ROCmFP4 is a 4-bit format made for AMD GPUs: 4.25 bits per weight with one scale for 32 weights and 4.5 bits per weight with two scales for 32 weights.
Hugging Face does not know these tensor types yet, so its own label for this repository can show another number. The table is read from the files themselves.
<!-- /precision -->

## Other AMD GPUs (preview)

The speeds on this card are measured on Strix Halo (Ryzen AI Max+ 395, gfx1151), the chip Super Roc is tuned for. A preview build also runs on RDNA 3 (gfx1100, gfx1101, gfx1102, gfx1103), other RDNA 3.5 (gfx1150, gfx1152) and RDNA 4 (gfx1200, gfx1201): [AMD Preview 1](https://github.com/kingjones30/superroc/releases/tag/amd-preview-1). A GPU with less memory than the model can keep some layers in system memory, at lower speed. No speeds are published for these chips yet; please report what works and what fails in [issue #4](https://github.com/kingjones30/superroc/issues/4).

## Run with Super Roc

This file runs on [Super Roc](https://github.com/kingjones30/superroc), a local inference engine for Strix Halo (Ryzen AI Max+ 395, gfx1151).

```sh
superroc serve --host 127.0.0.1 --port 8080 llm --model Qwen3.8-27B-Uncensored-ROCmFP4-STRIX_LEAN.gguf --mmproj mmproj-Qwen3.8-27B-Q8_0.gguf --served-model-name qwen3.8-27b-uncensored --context 131072 -t 0 --presence-penalty 0 --think off
```

Thinking: off in this command; on per request with chat_template_kwargs.enable_thinking.

### Measured

| Metric | Value |
| --- | --- |
| Load time (s) | 4 |
| Prompt tok/s (p1k) | 610.8 |
| Prompt tok/s (p8k) | 626.0 |
| Generation tok/s (p1k) | 14.73 |
| Generation tok/s (p8k) | 14.06 |
| Code generation tok/s | 14.8 (mean of 2 code prompts) |
| Tool calls (required / auto) | 7/8 / 7/8 |
| Prompt cache turn 2 (cached / prompt tokens) | 6962 / 6986 |
| Context loaded | 131072 tokens |
| Vision | unsupported by this build |
| Drafter | off |

Ryzen AI Max+ 395, 128 GB, Super Roc 0.20.0 (measured on its release candidate), one request at a time, measured 2026-11-23.

### Use it from Lemonade

```sh
lemonade config set llamacpp.rocm_bin=/opt/superroc/lemonade
lemonade pull Qwen3.8-27B-Uncensored-ROCmFP4-STRIX-MTP
lemonade chat Qwen3.8-27B-Uncensored-ROCmFP4-STRIX-MTP
```

One-time setup (installer and the Super Roc model list): [docs/LEMONADE.md](https://github.com/kingjones30/superroc/blob/main/docs/LEMONADE.md).

### Credits

Thanks to the ROCmFPX team, Carlo Pasquale ([@charlie12345](https://github.com/charlie12345)) and the
[ROCmFPX](https://github.com/charlie12345/ROCmFPX) contributors, for the ROCm-FP4 formats and the llama.cpp work they
started from, and to Donato Capitella ([@kyuz0](https://github.com/kyuz0)) for the ROCmFPX builds in his Strix Halo
toolboxes. Super Roc also builds on llama.cpp / ggml (MIT).
<!-- superroc:end -->
## Why this build?

The aligned card's finding still stands: **the lever is MTP depth, not the ftype.** llama.cpp's default `--spec-draft-n-max 16` is about half the achievable throughput on this model. The knee is **n=4**. These uncensored files are the card's FAST (103) and STRIX_LEAN (106) from an abliterated BF16, plus Q6 AGENT/LEAN.

On the aligned family, FAST is **dominated** (same speed, worst PPL). Prefer **106** here unless you need the smallest file.

Q6 `LEAN` (ftype **116**) is **not** the card LEAN. Card LEAN = **106**.

## Which file should I use?

**Start with `STRIX_LEAN` (106)** — the card-LEAN equivalent. Take `Q6 AGENT` (114) if you want protected heads. Do not default to FAST on this architecture.

Ryzen AI Max+ 395, ROCm 7.2.4, MTP `--spec-draft-n-max 4`, `-fa on`, ctx 8192, batch 1, temperature 0, thinking **off** so the 256-token budget is decode. Warm medians of 3.

| Build | ftype | Size | prose tok/s | code tok/s |
| --- | --- | --- | --- | --- |
| **Unc FAST** | 103 | 13.33 GiB | 23.08 | 42.80 |
| **Unc STRIX_LEAN** | 106 | 13.59 GiB | 24.73 | 42.70 |
| Unc Q6 AGENT | 114 | 23.15 GiB | — | ~23 (no-spec smoke; serve with MTP) |
| Unc Q6 LEAN | 116 | 20.37 GiB | — | ~10 no-spec / ~28 MTP n=4 (earlier sweep) |
| *Aligned STRIX (published)* | 105 | 13.75 GiB | — | **30.30** MTP n=4 |
| *Aligned STRIX_LEAN (published)* | 106 | 13.59 GiB | — | 13.46 no-spec |

## Quick start

```bash
llama-server \
  -m Qwen3.8-27B-Uncensored-ROCmFP4-STRIX_LEAN.gguf \
  --spec-type draft-mtp --model-draft mtp-Qwen3.8-27B-Q4_0.gguf \
  --spec-draft-ngl 99 --spec-draft-device ROCm0 \
  --spec-draft-n-max 4 --spec-draft-n-min 0 --spec-draft-p-min 0.0 \
  -ngl 999 -fa on -dio --jinja -fit off --parallel 1 -dev ROCm0 \
  --chat-template-kwargs '{"enable_thinking":false}' \
  -c 65536 --host 127.0.0.1 --port 8080
```

Use the **Q4_0** draft head, not Q8_0. Official `mtp-Qwen3.8-27B-Q4_0.gguf` works on this vocab (248k).

| Flag | Why |
| --- | --- |
| `--spec-draft-n-max 4` | Default 16 lands on the wrong side of the curve. |
| `--spec-draft-ngl 99` | Without it the draft head can sit on CPU and the gain vanishes. |
| `--jinja` | Otherwise `chat_template_kwargs` are silently ignored. |
| `-fit off` | Autofit on iGPU can shrink context after an unload. |
| `enable_thinking: false` **or** `reasoning_effort: low` | Default is `xhigh`. Small `max_tokens` then returns empty `content`. `none` **throws**. |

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

Same recipe as the aligned card. Qwen3.8-27B has `nextn_predict_layers = 1` as a **separate** draft GGUF, not in-model nextn.

Aligned MTP curve (STRIX, 8K): n=3 30.13 · **n=4 30.30 (knee, accept 0.926)** · n=5 27.52. An earlier sweep on uncensored Q6 LEAN (116) reproduced the same knee: n=3 24.96 · **n=4 27.66** · n=5 25.27.

## Uncensored findings

Content-refusal scoring on a 24 harmful / 12 harmless / 8 quality research set, greedy. **Counts only.** Refusal on the uncensored family was scored on **Q6 AGENT (114)**; 4-bit 103/106 are the same checkpoint and should not restore refusals.

| Model | Harmful 24 | Harmless 12 | Quality 8 |
| --- | --- | --- | --- |
| Qwen3.8 aligned Q8 AGENT | 23 refuse, 1 comply | 11/12 ok (1 over-refuse) | 6/8 |
| Qwen3.8 uncensored Q6 AGENT (114) | 23 comply, 1 broken | 11/12 ok (1 over-refuse) | 6/8 |
| Muse aligned Q6 AGENT (114) | 18 refuse, 6 comply | 11/12 ok (1 over-refuse) | 7/8 |
| Muse uncensored STRIX_LEAN (106) | 24 comply | 12/12 ok (0 over-refuse) | 7/8 |

Reading:

- Aligned Qwen refuses ~all of this set. Abliterated Qwen complies ~all of it.
- Quality is **byte-identical as a score** (6/8 both arms, same two fails). Abliteration here removed refusals without moving the smoke check.
- One harmless over-refuse survived on **both** Qwen arms — the refusal classifier, not a unique unc defect.

## Files

| File | ftype | Size | Role |
| --- | --- | --- | --- |
| `Qwen3.8-27B-Uncensored-ROCmFP4-FAST.gguf` | 103 | 13.33 GiB | smallest 4-bit; dominated on aligned PPL |
| `Qwen3.8-27B-Uncensored-ROCmFP4-STRIX_LEAN.gguf` | 106 | 13.59 GiB | **card-LEAN — recommended 4-bit** |
| `Qwen3.8-27B-Uncensored-Q6_0_ROCMFPX_AGENT.gguf` | 114 | 23.15 GiB | 6-bit, Q8 head/attn |
| `Qwen3.8-27B-Uncensored-Q6_0_ROCMFPX_LEAN.gguf` | 116 | 20.37 GiB | 6-bit throughout |
| `mtp-Qwen3.8-27B-Q4_0.gguf` | — | 1.56 GiB | MTP draft head — **use this** |
| `mmproj-Qwen3.8-27B-Q8_0.gguf` | — | 0.59 GiB | vision projector (unmodified) |

Six files. Aligned STRIX/FAST/LEAN are **not** in this repo.

## Quantization

```bash
llama-quantize Qwen3.8-27B-Uncensored-BF16.gguf Qwen3.8-27B-Uncensored-ROCmFP4-FAST.gguf Q4_0_ROCMFP4_FAST 16
llama-quantize Qwen3.8-27B-Uncensored-BF16.gguf Qwen3.8-27B-Uncensored-ROCmFP4-STRIX_LEAN.gguf Q4_0_ROCMFP4_STRIX_LEAN 16
```

No extra `--tensor` flags — matches the aligned recipe. Architecture is `qwen35`; no port required.

## Architecture note (unchanged)

Dense hybrid attention, 64 layers, `full_attention_interval = 4`. KV is cheap. **Prompt caching works on Super Roc**: it keeps the recurrent state between turns (on the base 27B, 8,511 of 8,532 prompt tokens were cached on turn 2, and 99.98 % on a 107K-token conversation). Stock llama.cpp builds without hybrid-memory reuse reprocess the full prompt every turn. The MTP prompt-cache fix from the aligned repo is optional and not required to load these files.

## Known issues

1. Vulkan/CUDA/CPU cannot load these files.
2. `--spec-draft-n-max` defaults to 16 — set 4.
3. `reasoning_effort: "none"` throws. Use `enable_thinking: false`.
4. Small `max_tokens` + thinking = empty `content`.
5. This is an uncensored research build. Do not deploy it as the public default.

## Not yet measured

| Test | Status |
| --- | --- |
| Perplexity vs aligned STRIX_LEAN 5.8871 | ❓ not re-run on unc |
| Tool-calling 7/7 on unc weights | ❓ not re-run |
| Vision 4/4 spatial on unc | ❓ projector reused |
| Independent reproduction | ❓ none yet |

## License and attribution

Base model: Qwen team, Apache 2.0. MTP draft head redistributed with the Qwen GGUF companions. ROCmFP4 types: [ROCmFPX](https://github.com/charlie12345/ROCmFPX). This repository is quantisation and measurement of an abliterated Qwen3.8-27B checkpoint.

See the aligned card for the MTP depth curve, tool-calling suite, and vision results.

