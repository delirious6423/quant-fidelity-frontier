---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
language:
  - en
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
tags:
  - qwen3.8
  - flash-next
  - merlin
  - w4a16
  - autoround
  - mtp
  - speculative-decoding
  - fp8-kv
  - long-context
  - vision
  - rtx-3090
  - ampere
  - sm86
---

<div align="center">

<img src="assets/hero.png" alt="Qwen3.8-Flash-Next W4A16, powered by Merlin: a 4-bit checkpoint, 115 GiB, full 262K context on four 24 GB GPUs. A 924,993-token KV pool in VRAM; 606 tok/s total for 8 agents at once (thinking on); 204 tok/s decode at 262K; 7,013 tok/s prefill on a 100K prompt." width="100%">

<p>
<a href="https://huggingface.co/Qwen/Qwen3.8-Flash-Next"><img src="https://img.shields.io/badge/base-Qwen3.8--Flash--Next-615ced" alt="Base model: Qwen3.8-Flash-Next"></a>
<a href="#the-checkpoint"><img src="https://img.shields.io/badge/quant-W4A16-3987e5" alt="Quant: W4A16"></a>
<a href="#what-it-fits-on"><img src="https://img.shields.io/badge/context-262K-ffb000" alt="Context: 262K"></a>
<a href="#what-it-fits-on"><img src="https://img.shields.io/badge/GPUs-Ampere-76B900" alt="GPUs: NVIDIA Ampere (Ada profiles are in testing or untested)"></a>
<a href="https://github.com/halt95/merlin-engine"><img src="https://img.shields.io/badge/runs_on-Merlin_3.0.2.4-a78bfa" alt="Runs on Merlin 3.0.2.4"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-Qwen_Community_1.0-lightgrey" alt="Licence: Qwen Community 1.0"></a>
</p>

<b><a href="#the-checkpoint">The checkpoint</a> · <a href="#speed">Speed</a> · <a href="#quality">Quality</a> · <a href="#what-it-fits-on">What it fits on</a> · <a href="#use-it">Use it</a> · <a href="#the-base-model">The base model</a> · <a href="https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/models/flash-next/benchmarks/2026-11-27/BENCH-CARD.md">3.0.2.3 bench card</a> · <a href="https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/models/flash-next/benchmarks/2026-11-12/BENCH-CARD.md">3.0.2.1 bench card</a></b>

</div>

# Qwen3.8-Flash-Next-W4A16-Merlin

A 4-bit build of [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), Qwen's 125B mixture-of-experts model (6B active per token, with vision), made to run at its full 262,144-token context on four 24 GB GPUs. It is 115 GiB instead of the original 335 GiB: the routed experts are INT4, the 51B-parameter n-gram table is FP8, and attention and the vision tower stay in BF16. It is served by the [Merlin engine](https://github.com/halt95/merlin-engine), a vLLM 0.33.0 fork tuned for Ampere and Ada that keeps the n-gram table in host RAM and the whole KV cache in VRAM. Measured on RTX 3090s; the engine also ships profiles for other Ampere and Ada cards, from RTX 4090s and 48 GB workstation cards to A100s and CMP 170HX (see [What it fits on](#what-it-fits-on)).

<sub>numbers: Merlin 3.0.2.3 (vLLM 0.33.0) on 4× RTX 3090 w/o NVLINK @ 220W, P2P on, with the gpu-unlock host upgrade, 2026-11-27 bench card (runs of 2026-11-27, UTC); the thinking-off 8-agent figure and the GSM8K-200 results are the 3.0.2.1 bench card's, carried forward. KV pool: FP8, all in VRAM; three 256K sessions held at once (3.0.2.3 run). Agents: eight 16K conversations, then eight simultaneous 512-token follow-ups, thinking on (effort medium). Decode: one stream, thinking on (effort medium, the server default), exactly 261,888 prompt tokens + 128 out, median of 3 sends, each a different text (199.4–208.6 tok/s; with speculative decoding the rate varies with the text). Prefill: one cold 101,845-token prompt. Each figure is also in a table below. Merlin 3.0.2.4 (the current release) did not re-measure Flash-Next decode, prefill or sessions: every figure here is Merlin 3.0.2.3's or earlier, carried forward as labelled; its one Flash-Next change is the 16,384-token restore point on the four-card row (see Use it).</sub>

<a href="https://ko-fi.com/halt95"><img src="https://storage.ko-fi.com/cdn/kofi3.png?v=3" alt="Buy me a coffee on Ko-fi" height="40"></a> [![Discord](https://img.shields.io/badge/discord-join_the_community-5865F2?logo=discord&logoColor=white)](https://discord.gg/jVDYAwdGzt)

## The checkpoint

| Component | Format |
|---|---|
| Routed experts (512 per layer) | INT4 g128, from [Intel's AutoRound release](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) |
| MTP draft-head experts | INT4 g128, packed in place |
| Gated DeltaNet QKV/Z and output projections | INT8 per channel |
| N-gram (PLE) embedding table, 51B parameters | FP8, kept in host RAM at serve time ([RadixArk](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)) |
| Attention, norms, embeddings, lm_head, shared expert, routers, QSA indexer, gated-residual weights, DeltaNet a/b and conv, MTP non-expert layers, vision tower | BF16, unchanged |
| KV cache | FP8 E4M3 with calibrated static scales (`qsa_kv_scales_262k.json`) |

**Files in this repository**

| Files | What they hold | Size |
|---|---|---|
| `model-000NN-of-00017.safetensors` (15) | Routed experts, DeltaNet projections, attention, norms, embeddings, shared expert, vision tower | 66.2&nbsp;GiB |
| `model-plefp8-0000N.safetensors` (10) | The n-gram embedding table, FP8; loaded into host RAM at serve time | 47.7&nbsp;GiB |
| `mtp-routed-experts-int4.safetensors` | MTP draft-head experts, INT4 | 1.2&nbsp;GiB |
| `model_extra_tensors.safetensors` | Further tensors listed in the index | 0.2&nbsp;GiB |
| `qsa_kv_scales_262k.json` | Calibrated static scales for the FP8 KV cache | 1.4&nbsp;KiB |
| `model.safetensors.index.json` | Which file holds each tensor | 24.3&nbsp;MiB |
| `chat_template.jinja` | Qwen's own chat template, unchanged (byte-identical to the upstream file). Merlin serves [Froggeric's fixed Qwen3.8 template](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) (v22.5) by default; see Use it | 8.7&nbsp;KiB |
| `config.json`, `quantization_config.json`, tokenizer, processor configs | Model, quantisation, tokenizer and processor settings | 12.3&nbsp;MiB |
| `LICENSE` | Qwen Community License 1.0 | 3.1&nbsp;KiB |

<sub>115.3 GiB in total. There are no shards 00002 and 00016: `model.safetensors.index.json` maps no tensor to them, so nothing is missing.</sub>

## Speed

<img src="assets/speed.png" alt="Speed on 4x RTX 3090, Merlin 3.0.2.3. Decode, one stream, thinking on (effort medium): 178 tok/s at 4K, 197 at 131K, 204 at 262K. Cold prefill: 6,605 tok/s at 10K, 7,013 at 100K, 6,818 at 262K. Time to first token: 0.68 s at 4K, 18.5 s at 131K, 38.4 s at 262K. 8 agents at once, total: 606 tok/s with thinking on, 641 with thinking off (the 3.0.2.1 figure). The same figures are in the tables below." width="100%">

| Prompt | Decode, one stream | Time to first token |
|---|---|---|
| 4K | 178 tok/s | 0.68 s |
| 32K (3.0.1 run) | 172 tok/s | 4.59 s |
| 131K | 197 tok/s | 18.5 s |
| 262K | 204 tok/s | 38.4 s |

<sub>4× RTX 3090, thinking on at reasoning effort medium (the server default). The needle-prompt ladder (4,046 and 130,386 prompt tokens, every send a cold prefill) and the exact 261,888-token prompt (send 1 cold; send 2 was served cold too and send 3 reused 135,168 tokens). Decode: ≤ 256 tokens out (128 at 262K), median of 3. Time to first token: the median of 3 cold sends below 262K, the cold send 1 at 262K. The 262K figure is the median of three 128-token sends, each a different text (199.4–208.6 tok/s): with speculative decoding the rate varies with the text sent; over six sends on the same boot it reads 199.1 tok/s (187.6–208.6). The 32K row was not re-run since 3.0.1. Every other figure in this section is from the Merlin 3.0.2.3 bench card of 2026-11-27. The 262K needle was found in 3 of 3 thinking-off sends (3.0.0 run).</sub>

| Cold prefill, one send | Prefill | Time to first token |
|---|---|---|
| 10,157 tokens | 6,605 tok/s | 1.54 s |
| 101,845 tokens | 7,013 tok/s | 14.5 s |
| 261,888 tokens | 6,818 tok/s | 38.4 s |

<sub>One cold request per prompt, 8 tokens out at 10K and 100K. The 261,888-token row is the cold first send of the exact-262K run with thinking on, the same send as the 262K row above. The 101,845-token figure is the hero's prefill number.</sub>

| Agents at once | Total tok/s |
|---|---|
| 2 (3.0.0 run) | 222 |
| 4 (3.0.0 run) | 378 |
| 8, thinking off (3.0.2.1 figure) | 641 |
| 8, thinking on (effort medium) | 606 |

<sub>N 16K conversations, then N simultaneous 512-token follow-ups, total tok/s while all N decode; thinking off unless stated. With thinking on a 512-token follow-up may end inside the reasoning and reasoning tokens count, so that total measures decoded tokens, not finished answers. Overlap windows: 4.55 and 5.22 s for the 3.0.0 rows, 6.09 s for thinking off (3.0.2.1, previous build; its run on the published wheel ended early and was not used) and 6.06 s for thinking on (3.0.2.3): a few seconds each, so read these rows loosely. The thinking-on row moves by several percent between identical runs: 3.0.2.3 read 606 tok/s on one run, below the 624–697 tok/s of 3.0.2.1's repeat runs on other boots, and it was not repeated on this boot, so the difference from 3.0.2.1 (640) is not resolved. The thinking-off row was not re-run on 3.0.2.3.</sub>

| Sessions held at once | Needles found | Re-sent from cache, lowest |
|---|---|---|
| 3 × 256K | 3 / 3 | 99.95 % |
| 6 × 128K | 6 / 6 | 99.91 % |

<sub>N needle prompts (thinking off, greedy) sent at once, then re-sent one by one: every re-send served from the prefix cache means the pool held all N. Peak pool use 99.6 %, 0 preemptions. 3.0.2.3 run, 2026-11-27; the KV pool (924,993 tokens) is unchanged in 3.0.1, 3.0.2, 3.0.2.1, 3.0.2.2 and 3.0.2.3.</sub>

<details>
<summary><b>Against 3.0.2.1</b></summary>

| Measure | 3.0.2.1 | 3.0.2.3 | Change |
|---|---|---|---|
| Decode, 4K prompt, thinking on | 174.0 | 177.6 | +2 % |
| Decode, 131K prompt, thinking on | 188.3 | 196.5 | +4 % |
| Decode, exactly 261,888 tokens, thinking on | 191.8 | 204.0 | +6 % |
| Decode, 4K prompt, thinking off | 127.5 | 130.1 | +2 % |
| Decode, 131K prompt, thinking off | 132.9 | 140.6 | +6 % |
| Decode, exactly 261,888 tokens, thinking off | 143.6 | 151.1 | +5 % |
| Prefill, 10K prompt | 6,666 | 6,605 | −1 % |
| Prefill, 100K prompt | 7,036 | 7,013 | 0 % |
| Prefill, 261,888-token prompt | 6,839 | 6,818 | 0 % |
| 8 agents, thinking on (effort medium) | 640 | 606 | −5 % |
| 8 agents, thinking off | 641 | not re-run | – |

<sub>tok/s; the change column is the bench card's. Both releases on the same host and settings (gpu-unlock on, thinking effort `medium`). The exact-262K rows move with the text: they are the median of three 128-token sends, each a different text, and with speculative decoding the tokens produced per step depend on the text (3.37 per step on 3.0.2.3 against 3.28 on 3.0.2.1 with thinking on). The median event interval is 17.29 ms against 18.30 ms with thinking on and 17.66 against 18.31 ms with it off; over six sends on the 3.0.2.3 boot the 262K median reads 199.1 tok/s thinking on and 150.8 off. The eight-agent thinking-on row is one run (window 6.06 s) below the 624–697 tok/s of 3.0.2.1's repeat runs and was not repeated, so its change is not resolved.</sub>

</details>

<details>
<summary><b>How it was measured</b></summary>

- Host: 4× RTX 3090 (24 GB, sm_86) at 220 W, PCIe Gen4 with P2P, no NVLink, driver 610.43.02, with the [Zagitta's gpu-unlock](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/merlin/hardware-matrix.md#optional-host-upgrade-gpu-unlock-geforce-ga102) host upgrade on (as for the 3.0.1, 3.0.2, 3.0.2.1 and 3.0.2.3 runs; the 3.0.0 runs did not have it).
- Engine: Merlin 3.0.2.3 on vLLM 0.33.0 (release wheel `0.33.0+merlin3.0.2.3.9c24ea31fe`), measured on 2026-11-27 (UTC) on a tree that carries this release's engine code; the only later non-comment engine changes are to the Inkling 2 Mini lane and to the Flash-Next launcher, which now drops the four-card draft-head switches when `--spec` is not `mtp` (under MTP, the default, nothing changes); no CUDA, C++ or Rust file differs. Served by `merlin serve` with the shipped defaults, one fresh boot per row group (UTC). The thinking-off 8-agent row, the 4 × 24 GB GSM8K-200 and the quality panel are the 3.0.2.1 bench card's.
- Layout: TP2 × PP2 + EP on four cards, MTP K=3, FP8 KV, BF16 draft lm_head, thinking effort `medium`, the server default.
- Decode: T=0, a needle prompt at depth, every send a cold prefill, 3 sends per cell, median. At exactly 262K the three sends share one cache salt and each uses a different prompt text (send 1 cold; in this run send 2 was served cold too and send 3 reused 135,168 tokens). tok/s = tokens after the first streamed event / time from first to last event.
- Streams are client-timed. Full tables, thinking-off rows, ITL and the 4 × 20 GB rows: the [3.0.2.3 bench card](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/models/flash-next/benchmarks/2026-11-27/BENCH-CARD.md); the carried figures and the quality panel: the [3.0.2.1 bench card](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/models/flash-next/benchmarks/2026-11-12/BENCH-CARD.md).

</details>

## Quality

**This checkpoint**, measured on the Merlin engine:

| Check | Result | Setting |
|---|---|---|
| GSM8K-200 | 198 / 200 | 5-shot, thinking off, 2 cut at the 512-token limit |
| GSM8K-200, thinking on | 197 / 200 on four cards (3.0.2.1) | 5-shot, effort medium, none cut at the 8,192-token cap |
| GSM8K, full test set | 1,276 / 1,319 (96.7 %; an earlier 3.0.2.1 run on the previous build: 1,282, 97.2 %, a run-to-run difference); 3.0.2: 1,281 (97.1 %); 3.0.1: 1,276 and 1,275 (96.7 %) | 5-shot, thinking off, temperature 0, 512 tokens |
| Needles at 32K, follow-up question | 5 / 9; 3.0.2: 4 / 9; 3.0.1: 6 / 9 in both runs | nine 32K prompts; every miss was a refusal (the needle is phrased as a secret passphrase) and every answer given was correct |
| Needles at 131K | 10 / 10 | single-occurrence needles, an image in the prompt, thinking off, greedy, cold cache |
| Needles at 262K | 23 / 23 | as above |
| Needle at exactly 261,888 tokens | 3 / 3 | thinking off |
| Image, 4096 × 2048 (8,388,608 px) | 1 / 1 · 2 / 2 at once · 1 / 1 with four in one prompt (3.0.2.3 run, 2026-11-27) | thinking off; names both colours of a two-colour image (with four, of the last one) |

<sub>GSM8K-200 (both rows), the full GSM8K test set and the 32K needles: Merlin 3.0.2.1 on vLLM 0.33.0, 2026-11-11, the same 200 problems and scorer as the 3.0.1 card, temperature 0, not re-run on 3.0.2.3 (the emulated 4 × 20 GB row scored 198 / 200 in both thinking modes on 3.0.2.3); the 3.0.2 and 3.0.1 figures are from their own bench cards. The needle panel at 131K and 262K and the images are 3.0.2.3 runs (2026-11-27); the exact-261,888-token needle is a 3.0.0-era run. These are checks of this checkpoint, not a matched BF16 comparison: no BF16 run of the same checks was made, so how much quality the 4-bit build keeps is not quantified here.</sub>

**The base model**, as reported by Qwen for the BF16 weights:

| Area | Benchmark | Qwen3.8-Flash-Next (BF16) |
|---|---|---|
| Coding | SWE-bench Pro | 62.5 |
| Coding | DeepSWE 1.1 | 58.7 |
| Coding | LiveCodeBench v6 | 91.9 |
| Agents | Toolathlon Verified (Pass@1) | 73.5 |
| Agents | CoWorkBench | 73.9 |
| Reasoning and instructions | GPQA Diamond | 91.7 |
| Reasoning and instructions | HLE | 35.9 |
| Reasoning and instructions | IFBench | 81.3 |
| Vision | AndroidWorld | 84.5 |
| Vision | RealWorldQA | 88.5 |
| Vision | LVBench | 76.6 |

<sub>A selection from the [upstream card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), which has the full tables and comparisons with other models. These were not re-run on this 4-bit build.</sub>

## What it fits on

| Measured on | Context per request | KV pool | Held at once | Images |
|---|---|---|---|---|
| 4× RTX 3090, 24 GB (🟢 Tested) | 262,144 tokens | 924,993 tokens, FP8, all in VRAM | 3 × 256K or 6 × 128K (3.0.2.3 run, 2026-11-27) | 8 MP |

<sub>Measured on the reference host: three 256K and six 128K sessions held at once with every re-send served from cache (3.0.2.3 run, 2026-11-27); a 4096 × 2048 image (8,388,608 px) with at least 982 MiB free on every card against the 524 MiB floor (3.0.2.3 run, 2026-11-27).</sub>

**Other GPUs.** The engine also ships profiles for these; the Status column says how far each has been run:

| GPUs | Arch | Profile | Context fit | Status |
|---|---|---|---|---|
| 4× RTX 3090 Ti, RTX A5000, A10 (24 GB) | Ampere, sm_86 | `fn-quad-3090` | ~3 × 262K (as the 3090) | ⚫ Untested |
| 4× RTX 3090 without P2P | Ampere, sm_86 | `fn-quad-3090-nop2p` | ~3 × 262K | ⚫ Untested |
| 8× RTX 3090 | Ampere, sm_86 | `fn-octo-3090-tp2pp4` | ~17 × 262K | ⚫ Untested |
| 4× RTX 3080 20GB, RTX A4500 (20 GB) | Ampere, sm_86 | `fn-quad-20g-sm86` | ~1 × 262K | ⚫ Untested |
| 4× RTX 4000 Ada (20 GB) | Ada, sm_89 | `fn-quad-20g-sm89` | ~1 × 262K | ⚫ Untested |
| 4× RTX 4090 (24 GB) | Ada, sm_89 | `fn-quad-24g-sm89` | ~3 × 262K | 🟡 Testing |
| 4× RTX 4080 Super 32 GB (modified) | Ada, sm_89 | `fn-quad-32g-sm89` | ~10 × 262K | ⚫ Untested |
| 2 / 4× 48 GB: RTX A6000, A40 | Ampere, sm_86 | `fn-2x48g-pp2-sm86`, `fn-4x48g-tp2pp2-sm86` | ~5 / ~25 × 262K | ⚫ Untested |
| 2 / 4× 48 GB: RTX 6000 Ada, L40S, RTX 4090 48 GB (modified) | Ada, sm_89 | `fn-2x48g-pp2-sm89`, `fn-4x48g-tp2pp2-sm89` | ~5 / ~25 × 262K | ⚫ Untested |
| 4× 48 GB Ada (TP4; the named alternative layout) | Ada, sm_89 | `fn-4x48g-tp4-sm89` | ~11 × 262K | ⚫ Untested |
| 8× 48 GB: RTX 6000 Ada, L40S, RTX 4090 48 GB (modified) | Ada, sm_89 | `fn-8x48g-tp2pp4-sm89` | ~48 × 262K | ⚫ Untested |
| 4× A10G, L4 (cloud, 22.5 GiB as reported) | Ampere / Ada | `fn-quad-3090-nop2p`, `fn-quad-24g-sm89` | ~1 × 262K | ⚫ Untested |
| 1 / 2 / 4× A100 80 GB | Ampere, sm_80 | `fn-sm80-80g-x1`, `-x2-tp2`, `-x4-tp2pp2` | ~2 / ~21 / ~55 × 262K | ⚫ Untested |
| 4× A100 40 GB, CMP 170HX 40 GB | Ampere, sm_80 | `fn-sm80-40g-x4-pp4` | ~15 × 262K | ⚫ Untested |
| 3 / 4× CMP 170HX 32 GB | Ampere, sm_80 | `fn-sm80-32g-x3-pp3`, `fn-sm80-32g-x4-pp4` | ~3 / ~9 × 262K | ⚫ Untested |
| 4× A30 (24 GB) | Ampere, sm_80 | `fn-quad-24g-sm80` | ~3 × 262K | ⚫ Untested |
| 2× CMP 170HX 64 GB | Ampere, sm_80 | `fn-sm80-64g-x2-pp2` | ~13 × 262K | ⚫ Untested (FP8; the earlier BF16 runs were 🟡 Testing) |
| 4× CMP 170HX 64 GB | Ampere, sm_80 | `fn-sm80-64g-x4-pp4` | ~34 × 262K (8 at once) | ⚫ Untested (FP8; the earlier BF16 runs were 🟡 Testing) |

<sub>`merlin serve` and `./setup.sh` pick the profile from the GPUs they find. A `~` is the engine's estimate, not a measurement. "(8 at once)": the KV pool holds 34 full 262K conversations, and the server admits 8 requests at a time; the rest queue. On sm_80 cards (A100, A30, CMP 170HX) this checkpoint defaults to an FP8 KV cache since Merlin 3.0.2.3 (BF16 before); the pools are the engine's estimates, not measured on sm_80 cards, and the 2- and 4-card CMP 170HX 64 GB rows moved from 🟡 testing to ⚫ untested because their earlier runs used BF16 KV. The 48 GB Ada rows (new in Merlin 3.0.2.3) and the eight-card rows are estimates too: no 48 GB card has run them, and they default to P2P off. 🟢 measured by us · ⚫ a profile ships, not yet run by us (expected to work). Every profile: the engine's [hardware matrix](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/merlin/hardware-matrix.md). 🟡 Testing: full-model runs passed on cloud-hosted cards; not yet qualified against the reference host. The 20 GB rows (new in Merlin 3.0.2.1) keep the most-used half of the experts of five MoE layers on the GPU and read the rest from pinned host RAM (about 8 GiB more host RAM; `MERLIN_COLD_EXPERTS=0` turns it off); they were checked only by emulation on 24 GB cards (on Merlin 3.0.2.3, four RTX 3090s with 4 GiB held back per card: KV pool 265,888 tokens, one-stream decode 154 / 165 / 172 tok/s at 4K / 131K / 262K with thinking on, cold prefill 5,277 tok/s at 262K, GSM8K-200 198 / 200 in both thinking modes; [3.0.2.3 bench card](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/models/flash-next/benchmarks/2026-11-27/BENCH-CARD.md)), so real 20 GB cards are untested and cards with less memory bandwidth will decode slower; turn ECC off on the RTX A4500 and RTX 4000 Ada.</sub>

| Need | Details |
|---|---|
| Host RAM | 72 GiB tested minimum on four cards (startup is refused below about 69 GiB, plus the KV RAM cache size when it's on; with `--ple int6` about 60 GiB (estimated, not boot-tested)). 96 GiB is the reference allocation; the FP8 n-gram table alone takes about 47.7 GiB, which `--ple-store disk` (experimental) reads from NVMe instead. |
| Disk | About 115 GiB for the checkpoint, plus the engine environment and caches |
| Engine host | Linux x86-64 (glibc 2.34 or newer), NVIDIA driver R580 or later (CUDA 13), Python 3.13, GCC/G++ 11 or newer for the release wheel (below 13 is untested; 13 or newer to build from source), `/dev/shm` of at least 1 GB; GPUs headless with no other CUDA process. `merlin doctor` checks the host. |

## Use it

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine
./setup.sh --model flash-next
```

One command does the rest: after a small uv and Python bootstrap it checks the GPUs, driver, RAM and disk, shows the engine, package and checkpoint downloads with their sizes before fetching them, installs the prebuilt engine, downloads and verifies this checkpoint, and starts an OpenAI-compatible server on `127.0.0.1:8000`; requests name the model `flash-next-v2` (also `flash-next`). Enter takes the recommended answer at each question; `--yes` takes them all, `--dry-run` shows the plan. Run `./setup.sh` again to start the server, and `git pull && ./setup.sh` to update the engine without downloading the model again.

> [!IMPORTANT]
> This checkpoint needs the Merlin engine; stock vLLM was not tested with it.

<details>
<summary><b>Manual install</b></summary>

```bash
git clone --branch merlin-v3.0.2.4 --depth 1 https://github.com/halt95/merlin-engine.git && cd merlin-engine
curl -LO https://github.com/halt95/merlin-engine/releases/download/merlin-v3.0.2.4/vllm-0.33.0+merlin3.0.2.4.a322f0ac20-cp313-cp313-linux_x86_64.whl
MERLIN_WHEEL="$PWD/vllm-0.33.0+merlin3.0.2.4.a322f0ac20-cp313-cp313-linux_x86_64.whl" bash release/install-env.sh ./venv

venv/bin/hf download halt95/Qwen3.8-Flash-Next-W4A16-Merlin --revision cec53e9f90e5995b81691604ec0b32191debf797 \
  --local-dir ~/models/flash-next
(cd ~/models/flash-next && sha256sum -c "$OLDPWD/models/flash-next/checkpoint.sha256")
venv/bin/merlin serve ~/models/flash-next
```

`MERLIN_WHEEL` installs the prebuilt engine (sm_80, sm_86, sm_89; Merlin 3.0.2.4 on vLLM 0.33.0; this checkout refuses the 3.0.2.3 wheel, and the dependency lock is unchanged), checked against `release/merlin-wheel.sha256`; without it the installer compiles the engine instead, about 1.5 hours on 8 cores. `merlin serve` recognises the checkpoint, picks the largest tested layout for the GPUs it finds (or, with none, the largest untested one that fits, labelled as such) and serves on `127.0.0.1:8000`. Add `--dry-run` to print the resolved command without starting anything. The first start compiles kernels; the server is ready when `merlin: Ready: ...` prints.

</details>

**Recommended settings** (Qwen's, for this model):

| Mode | temperature | top_p | top_k | presence_penalty |
|---|---|---|---|---|
| Thinking (default) | 1.0 | 0.95 | 20 | 0.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 1.5 |

<sub>Qwen's recommendation for this model, with `min_p=0.0` and `repetition_penalty=1.0` in both modes. A `presence_penalty` between 0 and 2 reduces endless repetition; higher values can mix languages.</sub>

- Turn thinking off for a request with `"chat_template_kwargs": {"enable_thinking": false}`. With thinking on, a short `max_tokens` can end inside the reasoning with empty `content`.
- Reasoning effort: Merlin serves `medium` by default; pick another per request with `"chat_template_kwargs": {"reasoning_effort": "low"}` (`low` / `medium` / `xhigh`).
- Chat template: Merlin serves [Froggeric's fixed Qwen3.8 template](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) (v22.5) by default, not the file in this repository. It accepts system messages after the first turn, so coding agents' per-turn notes stay in place and the prefix cache keeps hitting. `CHAT_TEMPLATE=<path>` serves another template; `CHAT_TEMPLATE=` (empty) serves this repository's own.
- With Qwen's own template (`CHAT_TEMPLATE=`), earlier turns' reasoning is kept by default and `"chat_template_kwargs": {"preserve_thinking": false}` keeps only the latest.
- Images: up to 42 per request (the launcher's cap), 8 MP each; four 8 MP images in one prompt were checked on the Flash-Next checkpoint.
- Tool calls use the standard `tools` field, parsed with the Qwen3 coder tool parser.
- To reach it from other machines, answer `network` at setup's Access question (it generates an API key), or start `merlin serve` with `HOST=0.0.0.0` and `VLLM_API_KEY` set; put a TLS reverse proxy in front before opening it beyond your own network.

**New in Merlin 3.0.2.4, on by default on the four-card row** ([changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/CHANGELOG.md#merlin-3024)):

- **`fn-quad-3090` keeps a restore point every 16,384 tokens** (`--prefix-cache-retention-interval 16384`, set by the row; a `BLOCK_SIZE` that does not divide 16,384 drops it with a note). Measured on four RTX 3090 (one run): an edited turn at about 125K tokens answers in 2.09 s instead of 18.67 s, append turns are unchanged, no pool is lost (0.00 %) and the tokens are identical. The other Flash-Next rows do not set it.
- **This card's decode, prefill and session figures are Merlin 3.0.2.3's, carried into 3.0.2.4.** Flash-Next decode was not re-measured on 3.0.2.4. The 262K session figures stand; the capacity corrections in this release only lower 131K claims on sm_80 and 20 GB rows, which this card does not state.
- **The wheel changed.** Install the 3.0.2.4 wheel with the 3.0.2.4 tag, as below; a 3.0.2.4 checkout refuses the 3.0.2.3 wheel.

**New in Merlin 3.0.2.3, on by default** ([changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/CHANGELOG.md#merlin-3023)):

- **Four-card Flash-Next no longer kills the engine when 5 or 7 requests mix prefill and decode with MTP.** The four-card draft head unpads its batch when a padded CUDA graph falls back to eager. `fn-quad-3090` also turns on the four-card draft head by default (`VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=1`, `VLLM_MERLIN_DRAFT_HEAD_KERNEL=1`): the same tokens, unchanged draft acceptance and the same 924,993-token pool.
- **`--spec dflash2` boots on `fn-quad-3090` again.** The two four-card draft-head switches now apply under MTP only. The DFlash2 boot, its 815,203-token pool (3.11× at 262K), the 8 MP image floor and the 262K needle passed on 3.0.2.3; its decode speed was not measured on this release.
- **Linux wheels need glibc 2.34 or newer** (Ubuntu 22.04 and later); `./setup.sh` checks it before any download. The release wheel needs GCC/G++ 11 or newer (11 and 12 install with a warning).

**New in Merlin 3.0.2.2, on by default** ([changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/CHANGELOG.md#merlin-3022)):

- **Tool calls open only at the start of a line, and the parser no longer hangs.** On the Qwen3 parser a call quoted in inline code, a list, a blockquote or the middle of a sentence is returned as text, and the parser no longer stops answering when an output ends on a held tool-call opener with tools offered. `MERLIN_QWEN3_LITERAL_SPANS=0` restores the 3.0.2.1 behaviour.

**New in Merlin 3.0.2.1, on by default** ([changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/CHANGELOG.md#merlin-3021)):

- **Shared-prefix checkpoints (FGPC).** Sessions that open behind the same system prompt, covering at least one 4,096-token attention block, resume their first turn from a cached checkpoint instead of recomputing the prompt. With a ~9K shared prompt on Flash-Next's swarm launch, 43 of 87 and 41 of 85 first turns came from cache in two runs, against 0 of 82 with it off; speed, a long soak and output tokens stayed within their run-to-run bands. `merlin serve <model> -- --no-enable-mamba-shared-prefix-checkpoint` turns it off.
- **Long prompts hold running sessions back less (on by default).** A long cold prompt takes turns with the running sessions instead of sharing every step with them. In four runs on 4 × RTX 3090 with three sessions decoding through a cold prefill, those sessions kept 31–38 % of their decode speed during a 64K–128K prefill (14–16 % with 512-token slices alone). The costs: the cold prompt's own first token came 17–19 % later at 64K, 12–14 % at 128K and 19–24 % at 262K; the p99 gap between streamed tokens was 0.40 s in three runs and 0.58 s in one (0.23–0.35 s without the runs); and with no session decoding, three cold 64K prompts sent together reached their first token (p95) in 34.5–34.7 s against 28.3–28.9 s. A new prompt still waits for a free session slot when all are in use (`SEQS`). `PREFILL_RUNS=0` turns it off; `LPT=<n>` sets the 512-token slice used while no session decodes.
- **Quoted tool calls stay text.** On the Qwen3 parser a tool call inside a fenced code block, a tool block quoted in closed reasoning, or a call to a tool the request did not offer is returned as text. `MERLIN_QWEN3_LITERAL_SPANS=0` restores the 3.0.2 behaviour (the unoffered-name rule stays on).

**Optional Merlin features** (as in 3.0.2.2), all off by default ([flags and limits](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/how-to-serve.md#turn-on-the-merlin-features)):

- **KV RAM cache (experimental).** `--kv-ram-cache 24g` keeps conversation prefixes the GPU evicts in host RAM and restores them instead of recomputing them, with exactly the same output as a GPU cache hit. On Flash-Next a 262K restore took 1.2–1.4 s instead of about 45 s to recompute (measured on Merlin 3.0.1). It works with the MTP drafter only (not with `--spec dflash2`) and adds no context or sessions. Since Merlin 3.0.2.1 it keeps its decode speed once full: 122.3 tok/s one stream on a full cache against 72.6 on 3.0.2, on the reporter's thinking-off 800-token stress probe, with identical output.
- **More sessions with `--swarm` (experimental).** Raises the session cap on four RTX 3090s from 8 to 24, with a 48 GB KV RAM cache. Tested on this checkpoint with P2P; without P2P it uses the same cap untested (⚫, expected to work).
- **DFlash2 drafter.** `--spec dflash2` on four RTX 3090s with P2P decoded 5–18 % faster than the default MTP drafter across the Flash-Next family (measured on Merlin 3.0.1); the server then holds three 262K sessions instead of six 131K ones (KV pin 3,630,000,000 B, pool 815,203 tokens in 3.0.2.1, 3.0.2.2 and 3.0.2.3, so three 262K sessions still fit with the prefill runs on). Since Merlin 3.0.2.2 DFlash2 takes its own prefill-runs tick costs: sessions keep decoding during a long ingest, and a cold prompt's first token comes about 18 to 19 % later. `./setup.sh --spec dflash2` downloads the 1.2 GB drafter.
- **INT6 n-gram table.** `--ple int6` loads a smaller INT6 copy of the n-gram table and saves about 9 GiB of host RAM per server, with quality checks passed on this checkpoint and on Swift1.5. It is [one shared pack](https://huggingface.co/halt95/Qwen3.8-Flash-Next-PLE-INT6-Merlin) laid over the FP8 files you downloaded, which stay untouched; FP8 stays the default.
- **PLE table on NVMe (experimental).** `--ple-store disk` reads the n-gram table from the checkpoint's files on local NVMe instead of holding it in host RAM, which frees about 47.7 GiB (38.7 GiB with `--ple int6`). Output matched `ram` token for token; decode is about 2 % slower once the table is cached and 9–11 % slower on text whose rows are not cached yet, and the first request after a cold start waits longer for its first token. `ram` stays the default; other disks are untested (⚫). [Costs and limits](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/how-to-serve.md#the-ple-table-on-nvme-experimental).
- **Past 262K with YaRN.** No profile turns YaRN on by default. `--context SIZE` (experimental; `512k` = 524,288 tokens), or `--max-model-len` above 262,144, adds YaRN built from the checkpoint's config, and a size above the layout's KV pool is refused. The recipes were tested on the reference host at 393K and 524K (MTP and DFlash2) and 917K (MTP) on Merlin 3.0.1, not yet on 3.0.2, 3.0.2.1 or 3.0.2.2; 1M is untested. Details in [How to serve](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/how-to-serve.md#longer-context-with-yarn-flash-next).

## The base model

Qwen3.8-Flash-Next is Qwen's preview of the architecture behind Qwen4. What changed, in short:

- **Hybrid attention.** Three Gated DeltaNet (linear-attention) layers for every Qwen Sparse Attention layer. QSA attends over micro-blocks instead of single tokens, which keeps long-context latency down.
- **Sparse experts.** 512 experts per layer with 10 routed and 1 shared active per token: 6B of the 125B parameters do the work for each token.
- **N-gram embedding.** A 51B-parameter bigram/trigram table at layer 2 adds parameter capacity with less computation than adding experts would. Merlin keeps it in host RAM, so the VRAM goes to KV cache.
- **Gated residual.** Widened residual streams with a data-dependent read gate and a per-branch write gate.
- **Multi-token prediction.** One MTP layer, trained over several steps; Merlin uses it for speculative decoding.
- **Thinking by default**, with a non-thinking mode per request; Qwen's template keeps earlier turns' reasoning by default (preserved thinking).

| Property | Qwen3.8-Flash-Next |
|---|---|
| Type | Causal language model with a vision encoder (images and video) |
| Parameters | 125B total, 6B active, plus 51B n-gram embedding and 4B MTP |
| Layers | 48: 12 × (3 × Gated DeltaNet → MoE, then 1 × Qwen Sparse Attention → MoE) |
| Experts | 512 per layer; 10 routed + 1 shared active; expert width 640 |
| Attention | QSA: 24 query / 2 KV heads, head dim 256, budget 512 blocks or 2,048 tokens · Gated DeltaNet: 48 V / 16 QK heads, head dim 128 |
| Context | 262,144 tokens native (Qwen: extensible to 1M with YaRN). Merlin serves 262,144 by default and, with YaRN (`--context`), past that: tested at 393K, 524K and 917K on Merlin 3.0.1 (see Use it) |

<sub>Architecture as reported by Qwen on the [upstream card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).</sub>

## Other builds

| Checkpoint | Base | GPUs | Decode at 262K |
|---|---|---|---|
| **Flash-Next (this card)** | **Qwen3.8-Flash-Next, 125B MoE** | **4× 3090** | **204 tok/s** |
| [Swift1.5](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) | Flash-Next fine-tune | 4× 3090 | 182 tok/s |
| [Swift1.5-Huihui](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin) | Swift1.5, abliterated | 4× 3090 | 203 tok/s |
| [Qwen3.8-27B](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin) | Qwen3.8-27B, dense | 1×, 2× or 4× 3090 | 75 / 160 / 267 tok/s |
| [ThinkingCap](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin) | Qwen3.8-27B fine-tune | 2× or 4× 3090 | 163 / 274 tok/s |
| [Nemotron 3.5 Super VL](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) | Nemotron 3.5 Super VL, 120B-A12B MoE | 4× 3090 | 101 tok/s |
| [Ornith 1.5](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin) | Qwen3.5-122B-A10B fine-tune (ornith-ai), 122B MoE | 4× 3090 | 106 tok/s |
| [Hy4 Flash](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) | Tencent Hy4-flash, MoE | 4× 3090 | 109 tok/s |
| [Qwen4-35B-A3B](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) | Qwen4-35B-A3B, 35B MoE | 2× or 4× 3090 | not measured at 262K (4K: 192.6 / 178.3 tok/s) |

<sub>One stream, thinking on, 261,888 prompt tokens + 128 out, median of 3 sends, each a different text (with speculative decoding the rate varies with the text; the bench cards give the range). Flash-Next: Merlin 3.0.2.3, 2026-11-27 bench card; Qwen3.8-27B and ThinkingCap on four cards and Ornith 1.5: Merlin 3.0.2.2, 2026-11-21 bench cards; the other figures: Merlin 3.0.2.1, 2026-11-12 bench cards (runs of 2026-11-10 to 2026-11-12), carried forward after the 3.0.2.2 spot check; ThinkingCap's two-card figure is the median of 12 sends. Thinking on at reasoning effort `medium`, the server default, wherever the checkpoint has effort levels; the Nemotron and Ornith 1.5 templates have none, so those two ran at full thinking. Hy4 Flash: Merlin 3.0.2.3, 2026-11-27 bench card, thinking on at reasoning effort `high` and K=3 (its shipped default). Qwen4-35B-A3B: Merlin 3.0.2.4, decode at 4K only (four cards / two cards), single runs; 262K was not measured.</sub>

## Good to know

- Every figure we measured for this checkpoint comes from one setup: 4× RTX 3090 at 220 W, PCIe Gen4 x16 with P2P (the 3.0.1, 3.0.2, 3.0.2.1 and 3.0.2.3 figures also with the gpu-unlock host upgrade on), except the rented-host row under Other GPUs; upstream results and the Other builds rows use their stated setups. Hosts without P2P use the no-P2P profiles (see [What it fits on](#what-it-fits-on)).
- Only if you shrink the KV pool yourself: keep it larger than `--max-model-len` plus a few blocks. With the shipped settings this cannot occur.
- Coming from the `qwen38-flash-next-3090s` engine (v2.x or earlier)? It is replaced by the [Merlin engine](https://github.com/halt95/merlin-engine); this checkpoint's files are unchanged.

## Changes

| Date | Change to this repository |
|---|---|
| 2026-12-04 | Card updated for Merlin 3.0.2.4 (badge, install lines with the 3.0.2.4 tag and wheel, links, the Qwen4-35B-A3B row in Other builds, and a 3.0.2.4 note). The speed, prefill and session figures stay the 3.0.2.3 ones, carried forward; the 3.0.2.4 change is the restore point every 16,384 tokens on the four-card row. The weights are unchanged. |
| 2026-11-29 | Card updated for Merlin 3.0.2.3 (wheel and install lines; Flash-Next re-measured on 3.0.2.3 for the 4 × 24 GB and emulated 4 × 20 GB rows; the thinking-off 8-agent figure and the 4 × 24 GB GSM8K-200 are the 3.0.2.1 ones; new untested 48 GB Ada and eight-card rows). The weights are unchanged. |
| 2026-11-21 | Card updated for Merlin 3.0.2.2 (install lines; the speed figures are the 3.0.2.1 ones, carried forward after a spot check; the emulated 20 GB figures re-measured). The weights are unchanged. |
| 2026-11-12 | Card updated for Merlin 3.0.2.1 (speed figures, new defaults and install lines). The weights are unchanged. |
| 2026-11-05 | Card updated for Merlin 3.0.2 (speed figures, options and install lines). The weights are unchanged. |
| 2026-11-02 | Card updated for Merlin 3.0.1 (speed figures and options). The weights are unchanged. |
| 2026-10-06 | `tokenizer.json` replaced with the upstream file; re-fetch it if you downloaded earlier |
| 2026-09-18 | `config.json` gains `ple_embedding_dtype` in `text_config`, which the engine needs since v2; re-fetch it if you downloaded earlier |
| 2026-09-08 | Weights published; unchanged since |

<sub>Other card-only edits are not listed. Engine releases and their speed changes: the engine's [CHANGELOG](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.4/docs/CHANGELOG.md).</sub>

## Credits and licence

Qwen (model; Qwen Community License 1.0, see `LICENSE`), Intel (AutoRound experts), RadixArk (FP8 PLE table), DominikBucko (MTP packing recipe), [froggeric](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) (the fixed Qwen3.8 chat template the engine serves), the vLLM community PLE-offload work, aikitoria (peer-to-peer on consumer Ampere), [Neiko2002](https://huggingface.co/Neiko2002), [brandon-nuttall](https://github.com/brandon-nuttall) (YaRN past 262K report), [R-omk](https://github.com/R-omk) (YaRN past 262K crash report and recipes), and a community idle-power report (behind the v2.5.2 engine fix). Upstream fixes are credited in the engine repository.
