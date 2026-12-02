---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- flyx
- gguf
- speculative-decoding
---

<p align="center">
<a href="https://github.com/enwove/flyx"><img class="dark:hidden" src="./assets/banner-light.svg" width="100%" alt="FLYX: fast, lightweight local inference."><img class="hidden dark:block" src="./assets/banner-dark.svg" width="100%" alt="FLYX: fast, lightweight local inference."></a>
</p>

<p align="center">
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/license-Apache--2.0-2d6a4f" alt="Apache-2.0 License"></a>
  <a href="https://huggingface.co/Qwen/Qwen3.8-27B"><img src="https://img.shields.io/badge/base%20model-Qwen3.8--27B-555" alt="Base model: Qwen3.8-27B"></a>
  <img src="https://img.shields.io/badge/GPU-RTX%2030%20%7C%2040%20%7C%2050-2d6a4f" alt="NVIDIA RTX 30, 40 and 50 series">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555" alt="Windows and Linux">
</p>

# Qwen3.8-27B for flyx

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) packed for [flyx](https://github.com/enwove/flyx). There is one
`.flyx` file per quantization tier. Each file holds the GGUF's weights byte for byte, its MTP layer, and the drafters
it drafts with, in order. flyx drafts with the first drafter, or the next one where that gives a longer context.

<p align="center">
  <a href="#run">Run</a> ·
  <a href="#which-tier-for-your-card">Which tier for your card</a> ·
  <a href="#quality-and-context">Quality and context</a> ·
  <a href="#measurements">Measurements</a> ·
  <a href="#sources-and-license">Sources and license</a>
</p>

<p>
<img src="./assets/spec-light.svg" width="100%" alt="Model: Qwen3.8-27B. Tiers: 5. Cards: 12 GB and up. Context: up to 256K. Drafters: MTP, DFlash2.">
</p>

> [!NOTE]
> **Status:** the files are being packed and checked on real cards; this repository holds the README until they are
> uploaded. The tier for 24 GB cards and up, NVFP4, is still being measured.

## Run

```
flyx run Enwove/Qwen3.8-27B-flyx:UD-IQ3_S
```

Name the tier by its quantization, from [the table below](#which-tier-for-your-card). With `flyx-tiers.json` beside
the files and a flyx release that reads it, `flyx run Enwove/Qwen3.8-27B-flyx` will pick the tier for your graphics
card, monitor and RAM by itself. It takes the longest context by default, or `--prefer quality` for the best tier that
gets 32K.

flyx itself is one download from its [releases](https://github.com/enwove/flyx/releases/latest), for Windows and Linux.
It needs nothing else but an NVIDIA driver, 580 or later, and runs on RTX 30, 40 and 50 series cards.

## Which tier for your card

Two things decide it: how much memory your card has, and whether your monitor is plugged into it.

- **Desktop:** your monitor is plugged into this card. flyx leaves 2.5 GiB of it to Windows and your other programs.
- **Dedicated:** no monitor is plugged into this card: a second card, say, or a Linux machine with no desktop. flyx
  can use all of it.

Each card has two picks: **best quality**, the closest tier to the original that still gets 32K of context, and
**longest context**, the closest that gets the model's full 256K. Where one tier is both, there is one.

<p>
<img src="./assets/cards-light.svg" width="100%" alt="Which tier for your graphics card. 12 GB with your monitor on it: use Qwen3.5-9B-flyx. 12 GB dedicated: best quality UD-IQ3_XXS at 32K context, 306 tokens a second on an RTX 5090; longest context UD-IQ2_S at 256K, 181 tokens a second on an RTX 5070. 16 GB desktop: best quality UD-IQ3_S at 53K, 193 tokens a second; longest context UD-IQ3_XXS at 256K, 185. 16 GB dedicated: best quality UD-IQ4_XS at 225K, 169; longest context UD-IQ3_S at 256K, 227. The 16 GB speeds are an RTX 5070 Ti's. 24 GB or more: NVFP4, being measured.">
</p>

<!-- card-table:start (written by tools/make_assets.py from its DATA: edit that, then run it) -->
<table style="width:100%;border-collapse:collapse;font-size:14px;line-height:1.35">
<thead><tr style="border-bottom:2px solid rgba(128,128,128,0.4)">
<th style="padding:8px 9px;vertical-align:middle;text-align:left;white-space:nowrap">Your card</th>
<th style="padding:8px 9px;vertical-align:middle;text-align:left;white-space:nowrap">Setup</th>
<th style="padding:8px 9px;vertical-align:middle;text-align:left;white-space:nowrap">Tier</th>
<th style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap">Context</th>
<th style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap">KL ↓</th>
<th style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap">Speed</th>
</tr></thead><tbody>
<tr style="border-top:1.5px solid rgba(128,128,128,0.35)"><td rowspan="3" style="padding:8px 9px;vertical-align:middle;vertical-align:top;padding-top:11px;white-space:nowrap"><b>12 GB</b></td><td rowspan="1" style="padding:8px 9px;vertical-align:middle">Desktop</td><td colspan="4" style="padding:8px 9px;vertical-align:middle">27B needs more room: use <a href="https://huggingface.co/Enwove/Qwen3.5-9B-flyx"><code>Enwove/Qwen3.5-9B-flyx</code></a></td></tr>
<tr style="border-top:1px solid rgba(128,128,128,0.15)"><td rowspan="2" style="padding:8px 9px;vertical-align:middle">Dedicated</td><td style="padding:8px 9px;vertical-align:middle;background:rgba(0,129,79,0.09)"><code>UD-IQ3_XXS</code><span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">Best quality · MTP</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><b>32K</b></td><td style="padding:8px 9px;vertical-align:middle;text-align:right">0.061</td><td style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap"><b>306</b> tok/s<span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">RTX 5090 *</span></td></tr>
<tr style=""><td style="padding:8px 9px;vertical-align:middle;background:rgba(0,129,79,0.09)"><code>UD-IQ2_S</code><span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">Longest context · DFlash2</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><b>256K</b></td><td style="padding:8px 9px;vertical-align:middle;text-align:right">0.118</td><td style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap"><b>181</b> tok/s<span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">RTX 5070</span></td></tr>
<tr style="border-top:1.5px solid rgba(128,128,128,0.35)"><td rowspan="4" style="padding:8px 9px;vertical-align:middle;vertical-align:top;padding-top:11px;white-space:nowrap"><b>16 GB</b></td><td rowspan="2" style="padding:8px 9px;vertical-align:middle">Desktop</td><td style="padding:8px 9px;vertical-align:middle;background:rgba(0,129,79,0.09)"><code>UD-IQ3_S</code><span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">Best quality · MTP</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><b>53K</b></td><td style="padding:8px 9px;vertical-align:middle;text-align:right">0.045</td><td style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap"><b>193</b> tok/s<span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">RTX 5070 Ti</span></td></tr>
<tr style=""><td style="padding:8px 9px;vertical-align:middle;background:rgba(0,129,79,0.09)"><code>UD-IQ3_XXS</code><span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">Longest context · MTP</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><b>256K</b></td><td style="padding:8px 9px;vertical-align:middle;text-align:right">0.061</td><td style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap"><b>185</b> tok/s<span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">RTX 5070 Ti</span></td></tr>
<tr style="border-top:1px solid rgba(128,128,128,0.15)"><td rowspan="2" style="padding:8px 9px;vertical-align:middle">Dedicated</td><td style="padding:8px 9px;vertical-align:middle;background:rgba(0,129,79,0.09)"><code>UD-IQ4_XS</code><span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">Best quality · MTP</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><b>225K</b></td><td style="padding:8px 9px;vertical-align:middle;text-align:right">0.013</td><td style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap"><b>169</b> tok/s<span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">RTX 5070 Ti</span></td></tr>
<tr style=""><td style="padding:8px 9px;vertical-align:middle;background:rgba(0,129,79,0.09)"><code>UD-IQ3_S</code><span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">Longest context · DFlash2</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><b>256K</b></td><td style="padding:8px 9px;vertical-align:middle;text-align:right">0.045</td><td style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap"><b>227</b> tok/s<span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">RTX 5070 Ti</span></td></tr>
<tr style="border-top:1.5px solid rgba(128,128,128,0.35)"><td rowspan="2" style="padding:8px 9px;vertical-align:middle;vertical-align:top;padding-top:11px;white-space:nowrap"><b>24 GB or more</b></td><td rowspan="1" style="padding:8px 9px;vertical-align:middle">Desktop</td><td style="padding:8px 9px;vertical-align:middle;background:rgba(0,129,79,0.09)"><code>NVFP4</code><span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">Quality and context</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><span style="opacity:0.68">—</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><span style="opacity:0.68">—</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap"><i style="opacity:0.68">being measured</i></td></tr>
<tr style="border-top:1px solid rgba(128,128,128,0.15)"><td rowspan="1" style="padding:8px 9px;vertical-align:middle">Dedicated</td><td style="padding:8px 9px;vertical-align:middle;background:rgba(0,129,79,0.09)"><code>NVFP4</code><span style="display:block;opacity:0.68;font-size:12px;white-space:nowrap">Quality and context</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><span style="opacity:0.68">—</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right"><span style="opacity:0.68">—</span></td><td style="padding:8px 9px;vertical-align:middle;text-align:right;white-space:nowrap"><i style="opacity:0.68">being measured</i></td></tr>
</tbody></table>

<sub>* Timed on an RTX 5090: no 12 GB card timed this tier. Expect less on a 12 GB card.</sub><br>
<!-- card-table:end -->

**Notes:**
- **Context:** with 32 GB of RAM, half of it for flyx's K/V. With 16 GB of RAM some tiers get less.
- **Speed:** decode speed on the card named under it: an RTX 5070 for 12 GB, an RTX 5070 Ti for 16 GB. Another card
  with the same memory gets the same tier and context, at its own speed.
- **KL:** against the unquantized model over code, English and Chinese text (lower is better).
- **8 GB card, or 12 GB with your monitor on it:** use
  [Enwove/Qwen3.5-9B-flyx](https://huggingface.co/Enwove/Qwen3.5-9B-flyx).

## Quality and context

<p>
<img src="./assets/tradeoff-light.svg" width="100%" alt="Quality against context, per card. 12 GB dedicated: UD-IQ3_XXS at 32K context, KL 0.061, or UD-IQ2_S at 256K, KL 0.118. 16 GB desktop: UD-IQ3_S at 53K, KL 0.045, or UD-IQ3_XXS at 256K, KL 0.061. 16 GB dedicated: UD-IQ4_XS at 225K, KL 0.013, or UD-IQ3_S at 256K, KL 0.045. 24 GB or more: NVFP4, being measured.">
</p>

A smaller tier is further from the original, but it leaves more of the card for context. So on each card the two
picks are two tiers, and the line between them is what the full 256K costs on that card. The more memory flyx has,
the closer both ends sit to the original.

## Measurements

<details>
<summary>Cards, memory, speed and quality: how the figures above were measured</summary>

- **When:** 2026-11-30. The packed files and `flyx-tiers.json` will name the flyx commit they were measured with.
- **Cards:** each card size on a real card of that size: 12 GB on an RTX 5070, 16 GB on an RTX 5070 Ti. An RTX 5090
  timed every tier; where a size's own card did not time a tier, the table gives the 5090's speed and marks it.
- **Memory:** a desktop card holds back 2.5 GiB for Windows and other programs, a dedicated card nothing. The
  machine has 32 GB of RAM, half of it for flyx's K/V. The context is what `flyx run --ctx max` gives.
- **Speed:** decode speed with the drafter in the table, greedy: the geometric mean of four workloads, code, cache and
  list without thinking (512 new tokens each) and reasoning with thinking (2,048). Every drafted text was the same as
  plain decoding's, token for token.
- **Quality:** KL against the unquantized BF16 model, over fixed code, English and Chinese texts.
- **Procedure and scripts:** flyx's [`bench/tiers/`](https://github.com/enwove/flyx/tree/main/bench/tiers).

</details>

<!-- VERIFY before publishing: the 24 GB+ tier. Fill in NVFP4's KL, its context and speed per card, and the GPUs that
timed it, in tools/make_assets.py's DATA, then run it. Say in "Sources and license" whose NVFP4 file it is. -->

## Sources and license

- **Weights:** [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (UD quantizations, with the
  MTP layer) of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
- **Drafters:**
  - DFlash2: [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2);
  - DSpine: [tencent/Qwen3.8-27B-DSpine-b16](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16).
- **License:** all Apache-2.0, as is this repository.

<!-- VERIFY before publishing: no tier in the table drafts with DSpine since the 20 GB rows were dropped. Keep it above
only if a packed file still carries it in its drafter list. -->
