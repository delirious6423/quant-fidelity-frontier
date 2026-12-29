---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
language:
- en
tags:
- gguf
- mtp
- speculative-decoding
- qwen3.8
- q4_k_m
- q6_k
- strix-halo
- 1bit-engine
pipeline_tag: text-generation
---

# Qwen3.8-27B — Q4_K_M with the MTP block at Q6_K

<!-- 1bit-family:start -->
> **Family:** Qwen3.8 · [all families](https://huggingface.co/1bit-MONSTER#families) · [start here](https://huggingface.co/1bit-MONSTER#start-here)  
> **Runs on:** HRX GPU (llama.cpp GGUF route in the 1bit engine)  
> **Collection:** [Qwen3.8 variants - 1bit-MONSTER](https://huggingface.co/collections/1bit-MONSTER/qwen38-variants-1bit-monster-6b0efbb746440fc0c454e3f1)
<!-- 1bit-family:end -->

> **Below our quality bar.** This file measures **93.627 % same top-1** against BF16 (mean KLD 0.020742; bar 95 %; the
> ladders below, one shared BF16 reference). It is the speed pick for drafted decode and prefill, not a quality pick: for
> quality, take Unsloth's `UD-Q4_K_M` (95.980 %, 15.43 GiB, smaller than this file) or, among plain k-quants,
> `Q5_K_M` + MTP `Q6_K` (95.833 %, 18.23 GiB).

This is the recipe we actually ship for Qwen3.8-27B: a plain **Q4_K_M** quantisation of the
full model (MTP head included) with the small multi-token-prediction block — `blk.64`, fifteen
tensors of which eight are quantisable — kept at **Q6_K**. It costs 0.08 GiB over plain Q4_K_M
and buys nothing in quality (see the caveat below), but it is the configuration every speed
number we publish was measured on, so it is the one we ship rather than the bare Q4_K_M.

15.73 GiB on disk, decodes at **18.93 tok/s with the MTP head** on a Strix Halo iGPU,
**12.51 tok/s** without it.

> [!IMPORTANT]
> **Sweet spot, restated after the Unsloth Dynamic ladder.** This file is the pick **among plain k-quants** — the
> smallest rung that clears the floor and the fastest at both decode settings. It is **not** the quality-per-byte
> winner once `UD-*` files are in the comparison: `UD-Q4_K_M` is **0.31 GiB smaller**, **2.13× lower KLD**
> (0.009719 vs 0.020742) and **+2.35 pt** same-top-1, at **+0.30 tok/s** plain decode. What this file keeps is the
> **fastest drafted decode measured** (19.18 vs 14.17 tok/s) and **+62 % prefill** (609 vs 376 pp512) — because a
> uniform Q4_K trunk verifies four draft positions far more cheaply than a mixed i-quant trunk.
> Pick this file for drafted decode and prefill; pick `UD-Q4_K_M` when bytes and fidelity matter more.
> The k-quant ladder is [below](#the-k-quant-ladder); the Unsloth Dynamic ladder is
> [below that](#unsloth-dynamic-is-a-different-scheme-and-it-wins-the-downloaders-question).

## Quality

Measured with `llama-perplexity`'s KL-divergence mode against a BF16 reference:

| metric | value |
|---|---|
| Mean KLD | **0.020742 ± 0.000743** |
| Same top-1 token | **93.627 ± 0.382 %** |
| PPL(Q) / PPL(base) | 1.007025 ± 0.003702 |
| Mean PPL(Q) | 7.510092 ± 0.296156 |
| Mean PPL(base) | 7.457703 ± 0.293709 |
| Cor(ln PPL(Q), ln PPL(base)) | 99.56 % |
| RMS Δp | 3.592 ± 0.144 % |

**Instrument.** `llama-perplexity` 0.8.0-dev (build 2, commit `8a263c4fa`), **CPU only**
(`-ngl 0`, 16 threads), over `wiki.test.raw`:

```
llama-perplexity -m Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf -f wiki.test.raw \
  -c 512 -b 2048 -ub 512 -t 16 -ngl 0 --chunks 16 \
  --kl-divergence-base base-bf16.kld --kl-divergence
```

16 chunks × 512 = 4,080 scored positions (the count our ladder rows use for this
instrument), scored against the **full 248,320-token vocabulary** every position — no
top-k truncation, so the KLD is not flattered by ignoring the tail.

**Reference.** `base-bf16.kld` (sha256 `22ab9aac8b374b42f28ef3159e4eb9410c4c1a86a6418af280bf46ae2e33215a`,
1.89 GiB) is the all-logits dump produced by running the *same* `llama-perplexity`, on the
*same* corpus and the *same* 16 × 512 chunks, against the unquantised BF16 source we quantised
from (`Qwen3.8-27B-BF16-merged.gguf`, sha256 `37dbec17…` below), with `--kl-divergence-base`
/ save-all-logits enabled. That run reports PPL 7.4619 ± 0.29427 over 16 chunks, `n_ctx=512`,
`batch_size=2048`, `n_seq=4` — the `PPL(base)` row above — and its tensors are BF16 sizes
(`blk.64.attn_q` = 125,829,120 B), i.e. the dump is of the unquantised source, not of a
third-party file. So the reference is the source's own logits.

## Speed

| test | result | MTP state |
|---|---|---|
| pp512 (prefill) | 560.3 ± 65.5 tok/s | n/a — prefill, no drafter involved |
| decode, plain | **12.51 tok/s** | **off** — no drafter on the server |
| decode with drafting | **18.93 tok/s** | **on** — `--spec-type draft-mtp --spec-draft-n-max 3` (the in-file `blk.64` head) |
| draft acceptance | 335 / 885 = **37.85 %** | **on** — the server's own `draft acceptance` counter |

**Instrument.** Strix Halo (Radeon 8060S iGPU, gfx1151), same `8a263c4fa` build. Decode:
`llama-server -ngl 99 -c 4096 -np 1 -fa on`, 461-token prompt, 128 greedy tokens, 5
repetitions, **max of the 5** (the box is shared, so a low sample is contamination and the max
is the least-contaminated estimate). Acceptance is the server's own `draft acceptance` counter.
pp512 is `llama-bench -p 512 -n 8 -r 3`; the plain Q4_K_M control measures 563.8 ± 79.2 on the
same protocol, so the MTP block's extra 0.08 GiB is inside prefill noise.

**Known blind spot at these rows.** `llama-perplexity` logs `unused tensor blk.64.*` fifteen times on this file: the
perplexity path never loads the MTP block, so **the KLD column cannot see `blk.64` at all**. Pinning the head at
Q6_K moves bytes and draft behaviour only, never the KLD column — which is why the KLD is identical across the
ladder rungs. A reader who sees one KLD repeated should read that as "the instrument does not load this tensor",
not as a copy-paste.

## The k-quant ladder

The row above is not alone: this whole ladder was measured on the **same reference** (`base-bf16.kld`, sha256
`22ab9aac…`, 16 × 512 = 4,080 scored positions), with the **same instrument** (`llama-perplexity` 0.8.0-dev,
`8a263c4fa`, CPU only, `-ngl 0`), with the **MTP block held at Q6_K throughout** so only the trunk rung moves.
The control — plain Q4_K_M + MTP Q6_K, i.e. this file — reproduced the published row to the digit
(**0.020742 / 93.627 %**), which is what makes the rest of the column comparable rather than a fresh experiment.

| rung | KLD mean | same-top-1 | bytes | decode plain | decode MTP | acceptance | pp512 |
|---|---|---|---|---|---|---|---|
| **Q4_K_M + MTP Q6_K (this file)** | **0.020742** | **93.627 %** | **15.74 GiB** | **12.47** | **19.15** | 37.85 % | **620.66** |
| Q5_K_M + MTP Q6_K | 0.007944 | 95.833 ± 0.313 % naive (chunk-clustered SE 0.384 % over 16 chunks; 95.833 − 0.384 = 95.449 ≥ 95; clears the bar) | 18.23 GiB | 11.04 | 15.92 | 54.55 % | 476.78 |
| Q6_K uniform | 0.004031 | 96.471 % | 20.89 GiB | 9.01 | 14.54 | 45.28 % | 509.35 |

**Selection rule, with the arithmetic named.** The policy floor is mean KLD ≤ 0.0210 against the same reference.
This file scores 0.020742, i.e. **1.2 % under the floor** (`(0.0210 − 0.020742) / 0.0210 = 1.23 %`). Among the rungs
that clear the floor it wins every leg that costs the user something: **+12.9 % plain decode** (12.47 vs 11.04),
**+20.3 % decode with the MTP head** (19.15 vs 15.92), **+30.2 % prefill** (620.66 vs 476.78 pp512) and **13.7 % fewer
bytes** (15.74 vs 18.23 GiB) than the next rung up. No tie-break was reached and none was needed.

**Q4_K_XL does not exist in this quantizer** — `llama-quantize` answers `invalid ftype Q4_K_XL`; only Q4_K_S and
Q4_K_M exist in the 4-bit k-quant rung. So Q4_K_M *is* the 4-bit rung here, and no substitute was invented to fill
a slot in the ladder.

Two caveats belong on the card, not only in the commit that measured them:

1. **The floor is cleared by 1.2 %.** Any future trunk change touching prefill or attention must re-measure KLD on
   this reference before shipping, because a 1.2 % margin is inside what a kernel change can move.
2. **Acceptance is not monotone in size** (37.85 % → 54.55 % → 45.28 %). The 19.15 tok/s MTP figure is therefore a
   property of this exact (Q4_K_M trunk, Q6_K head) pair, not of k-quants in general — Q5_K_M drafts *more* often and
   still decodes slower.

## Unsloth Dynamic is a different scheme — and it wins the downloader's question

`UD-*` is what most people actually download, so it belongs in the ladder. **Everything below was measured in one
session against the same `base-bf16.kld`** (sha256 `22ab9aac…`, 16×512 = 4,080 positions, full 248,320-token
vocabulary, CPU `llama-perplexity` at `8a263c4fa`), and the control — this file — re-measured to 0.020742 / 93.627 %
/PPL 1.007025 and 12.49 plain / 19.18 MTP / 37.85 % acceptance, reproducing the published row.

| arm | MTP head in file | KLD mean | same-top-1 | bytes | GiB | bpw | decode plain | decode +MTP | acceptance | pp512 |
|---|---|---|---|---|---|---|---|---|---|---|
| Q4_K_M + blk.64 Q6_K (**this file**) | yes, 8×Q6_K | 0.020742 ± 0.000743 | 93.627 ± 0.382 % | 16,895,871,744 | 15.74 | 4.947 | 12.49 | **19.18** | 37.85 % | **609.34** |
| **UD-Q4_K_M** (Unsloth's upstream file, sha256 `1bce504d…`, 16,564,259,744 B) | yes, 6×Q6_K + attn k/v Q8_0 | **0.009449** ± 0.000165 (80 ch) | **95.706** ± 0.142 % naive over 80 chunks (chunk-clustered SE 0.164 %; 95.706 − 0.164 = 95.542 ≥ 95; clears the bar) | **16,564,259,744** | **15.43** | 4.850 | **12.79** | 14.17 | 51.68 % | 376.38 |
| UD-Q4_K_XL | yes, 6×Q6_K + attn k/v Q8_0 | 0.006559 ± 0.000299 | 96.078 ± 0.304 % | 17,659,407,264 | 16.45 | 5.171 | 12.04 | 14.70 | 53.10 % | 431.85 |
| UD-Q5_K_XL | yes, 6×Q6_K + attn k/v Q8_0 | 0.003652 ± 0.000269 | 97.353 ± 0.251 % | 20,976,962,464 | 19.54 | 6.142 | 10.29 | 14.01 | 51.33 % | 392.67 |
| UD-Q6_K_XL | yes, 6×Q6_K + attn k/v Q8_0 | 0.001661 ± 0.000198 | 98.015 ± 0.218 % | 25,299,061,664 | 23.56 | 7.408 | 8.48 | 12.93 | 43.64 % | 274.55 |
| UD-IQ4_XS | yes, 6×Q6_K + attn k/v Q8_0 | 0.018954 ± 0.000914 | 93.431 ± 0.388 % | 14,352,911,264 | 13.37 | 4.203 | 11.96 | 14.60 | 60.45 % | 64.87 |
| UD-Q4_K_XL, bytes in our sibling repo | yes, 6×Q6_K + attn k/v Q8_0 | 0.006792 ± 0.000330 | 95.784 ± 0.315 % | 17,559,178,144 | 16.35 | 5.142 | 12.11 | 14.37 | 49.34 % | 410.37 |

**80-chunk settling run on UD-Q4_K_M (2026-12-20).** The 16-chunk ladder put UD-Q4_K_M at 95.980 % ± 0.308 % (within 1.5 points of the 95 % bar, and the chunk rates scatter ~1.4 %), so a longer run was made on the same instrument (`llama-perplexity --kl-divergence`, `wiki.test.raw`, `-c 512 --chunks 80 -b 512 -ub 512 -ngl 0 -t 4`, CPU) against Unsloth's BF16 reference (`Qwen3.8-27B-BF16-00001/2-of-00002.gguf`, 54.66 GB; BF16 PPL 6.7042 ± 0.11525): **same top-1 95.706 ± 0.142 % naive, sd(chunk) 1.463 %, chunk-clustered SE 0.164 % over 80 chunks → 95.706 − 0.164 = 95.542 ≥ 95, clears the bar**; mean KLD 0.009449 ± 0.000165. **The file that clears the bar is ours:** [1bit-MONSTER/Qwen3.8-27B-Q5_K_M-MTP-Q6K-GGUF](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-Q5_K_M-MTP-Q6K-GGUF) — our own Q5_K_M + MTP Q6_K build, 19,579,570,944 B (18.23 GiB), sha256 `6b564986d2b09728895ba4661f4c2d1715e8985d83fc6bf9bdd03943441d70a6`, 80-chunk settling run 95.848 ± 0.140 % naive (chunk-clustered SE 0.152 %; 95.848 − 0.152 = 95.696 ≥ 95) and 16-chunk ladder 95.833 ± 0.313 % naive. The package in THIS repo is unchanged (Q4_K_M + MTP Q6_K, 93.627 %) and so is the warning.

**By the published criterion** (highest decode at KLD ≤ 0.0210, then smallest bytes, then prefill) **every arm clears
the floor, so plain decode decides — and `UD-Q4_K_M` takes it**, on a file that is also smaller and 2.13× more
faithful. No tie-break is reached. That is a correction to what this card said before UD was measured, not a
defence of it.

**Why the faster trunk loses the drafted row.** `UD-Q4_K_M` accepts *more* drafts than this file (51.68 % vs
37.85 %) and still decodes slower with the head (14.17 vs 19.18 tok/s). The cost is not the head, it is the
**4-position verification batch**, and it shows in prefill: 376 vs 609 pp512, collapsing to **64.87** for the
IQ4_XS-majority file. A uniform Q4_K trunk has one fast, well-trodden WMMA path; a per-tensor mix of Q5_K / IQ4_XS /
Q6_K / IQ4_NL costs lookup-heavy kernels per matmul, and drafting multiplies that cost by the verify width. So the
MTP advantage here is a property of **this trunk**, not of the Q6_K head — which is exactly what the two caveats
below already said.

**The two schemes are not two rungs of one ladder.** A k-quant rung is one type across the trunk (`Q4_K_M` = Q4_K
everywhere except what `llama-quantize` keeps at Q6_K), chosen from the quantizer's ftype table. A `UD-*` file is a
per-tensor mix picked from Unsloth's own importance matrix, and `Q4_K_XL` **is not an ftype `llama-quantize` can
emit** — XL rungs exist only as prebuilt files. The tensor tables say it plainly (866 tensors, 27.3 B params):

| arm | type mix (share of bytes) |
|---|---|
| this file | Q4_K 71.5 % (433 tensors) · Q6_K 28.4 % (73) · F32 0.06 % (360 norms) |
| UD-Q4_K_M | IQ4_XS 34.4 % · Q5_K 31.6 % · Q4_K 19.0 % · Q6_K 10.9 % · IQ4_NL 2.6 % · Q8_0 0.5 % |
| UD-Q4_K_XL | Q5_K 47.7 % · IQ4_XS 22.0 % · Q6_K 15.9 % · Q4_K 10.5 % · IQ4_NL 2.4 % · Q8_0 1.2 % |
| UD-Q5_K_XL | Q6_K 42.5 % · Q5_K 40.9 % · **Q8_0 12.8 %** (ssm_alpha, ssm_beta, attn_k, attn_v) · IQ4_XS 2.8 % |
| UD-Q6_K_XL | Q8_0 53.5 % · Q6_K 42.2 % · Q5_K 4.2 % |
| UD-IQ4_XS | IQ4_XS 56.2 % · Q5_K 14.5 % · IQ3_S 9.0 % · Q4_K 6.8 % · Q3_K 4.6 % · IQ3_XXS 4.4 % · Q6_K 2.5 % · IQ2_S 1.0 % |

Two things that follow, and neither is what the marketing implies. **The UD scheme does not protect the head or the
embedding** — `output.weight` is Q6_K and `token_embd` is Q4_K in *every* arm, the same two choices made here; it
spends its bits elsewhere. And **438 of 866 tensors change type** between this file and `UD-Q4_K_M` (down:
Q4_K→IQ4_XS ×125, Q6_K→IQ4_XS ×17; up: Q4_K→Q5_K ×119, Q4_K→Q6_K ×19, Q4_K→Q8_0 ×101 of which 96 are
`ssm_alpha`/`ssm_beta`), so its edge comes from moving the FFN block down on early layers and up on late ones while
carrying the SSM gate parameters at 8 bits — a different hypothesis about where damage lives, not a finer version
of the same one.

**Provenance correction.** The sibling `Qwen3.8-27B-UD-Q4_K_XL-MTP` file in this org is byte-identical to unsloth
revision `43f522df5910` (2026-11-10), **not** an unrecorded hand modification as an earlier audit reported; hub main
superseded four of the five files at `4af51b35`. Both revisions were measured in the same session and land on the
same rung (0.006792 / 95.784 % / 16.35 GiB / 12.11 plain vs 0.006559 / 96.078 % / 16.45 GiB / 12.04), so the
revision gap does not move any conclusion — but the two files are not identical.

**The honest summary:** if you want the highest fidelity per byte, take `UD-Q4_K_M` (or `UD-Q5_K_XL` for a
quality-first build). If you want CPU drafted decode or prefill throughput, this file is still the fastest thing
measured on this reference — 19.18 tok/s with the head, 609 pp512 — and it is fully reproducible from BF16 with the
recipe above.

## Why the MTP block is Q6_K — and what this card does *not* claim

`blk.64` (the `nextn` block, `nextn.eh_proj` plus a full attention/FFN layer) is only used by
the speculative-decoding path. On the perplexity path llama.cpp logs it as *unused* and ignores
it, so **KLD is blind to `blk.64` by construction**. The KLD above therefore reproduces the
plain Q4_K_M control to the digit (0.020742 / 93.627 %) — that agreement is the check that the
tensor-type override hit *only* `blk.64` and touched no other tensor, not a coincidence and not
evidence that Q6_K on the MTP block improved quality.

What the block *does* affect is drafting, and we measured that too: at Q4_K, Q6_K and F16 the
block drafts **the same 335 of 885 tokens, zero flips** — draft acceptance is a property of the
(Q4_K_M body, Q6_K head) pair, not of `blk.64`'s precision. So the honest statement is: Q6_K on
`blk.64` is a neutral-cost choice that neither helps nor hurts; we ship it because it is the
configuration the speed numbers were taken on.

## Provenance

| | |
|---|---|
| Source | Local merge of the BF16 weights with the MTP head (BF16, 54,657,735,488 B, 866 tensors); its own metadata records `general.base_model.0 = Qwen/Qwen3.8-27B` and `general.license = apache-2.0` |
| Source sha256 | `37dbec17e5b27d28f904ec38335cd7e4ce6692d7b3ac3030ea16405b01a9032c` |
| Quantizer | `llama-quantize`, 0.8.0-dev (build 2, commit `8a263c4fa`), 24 threads |
| Command | `llama-quantize --tensor-type-file mtp-q6k.tensors Qwen3.8-27B-BF16-merged.gguf Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf Q4_K_M 24` |
| Overrides applied | 8 (`blk.64.attn_q/k/v/output`, `ffn_gate/up/down`, `nextn.eh_proj` — `q4_K → q6_K`), logged by the quantizer itself |
| Size | **16,895,871,744 B = 15.73 GiB** |
| sha256 | `d4f1837bff92b9461e58c6dea401c71acc70a5f1a5202e933e6ad4bcf68ba131` |

`mtp-q6k.tensors` — the complete tensor-type file, verbatim. The eight weight tensors above are
the ones the quantizer actually re-typed; the seven `_norm` / `nextn.*norm` entries are inert
(1-D tensors, which `llama-quantize` never quantises — naming them costs nothing and keeps the
file a literal statement of "the whole of blk.64 at Q6_K"):

```
blk.64.nextn.eh_proj.weight=q6_K
blk.64.attn_q.weight=q6_K
blk.64.attn_k.weight=q6_K
blk.64.attn_v.weight=q6_K
blk.64.attn_output.weight=q6_K
blk.64.ffn_gate.weight=q6_K
blk.64.ffn_up.weight=q6_K
blk.64.ffn_down.weight=q6_K
blk.64.attn_norm.weight=q6_K
blk.64.post_attention_norm.weight=q6_K
blk.64.attn_q_norm.weight=q6_K
blk.64.attn_k_norm.weight=q6_K
blk.64.nextn.enorm.weight=q6_K
blk.64.nextn.hnorm.weight=q6_K
blk.64.nextn.shared_head_norm.weight=q6_K
```

The file uploaded here was built from the source above, then **scored before upload**: the KLD
row in the table is the uploaded file's own re-measurement, not a row carried over from the
experiment that found the recipe.

## Running it

```bash
# plain
llama-server -m Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf -ngl 99 -c 4096 -fa on --jinja

# with the MTP head (the 18.93 tok/s row)
llama-server -m Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf -ngl 99 -c 4096 -fa on --jinja \
  --spec-type draft-mtp --spec-draft-n-max 3
```

## Against our NVFP4 arms

We spent a ladder on NVFP4 (4-bit float weights with per-16 E4M3 scales) for this model. This
Q4_K_M file wins, and here is the whole comparison so you can check it rather than take it:

| arm | KLD | same top-1 | size | decode | +MTP |
|---|---|---|---|---|---|
| **this file (Q4_K_M + blk.64 Q6_K)** | **0.020742** | **93.627 %** | **15.73 GiB** | **12.51** | **18.93** |
| NVFP4, attn+head+embd F16 (best NVFP4 quality) | 0.033189 | 91.789 % | 27.56 GiB | 5.48 | 9.54 |
| NVFP4, attn F16 + head Q6_K | 0.033971 | 91.005 % | 24.46 GiB | 6.38 | 13.23 |
| NVFP4, six loud attention layers F16 (best NVFP4 speed) | 0.046782 | 90.123 % | 15.53 GiB | 7.70 | 13.58 |
| NVFP4, all-NVFP4 body + head F16 | 0.049918 | 90.098 % | 16.02 GiB | 7.62 | 11.26 |

**The claim, stated precisely:** this file beats **every** NVFP4 arm we measured on quality
(lowest KLD, highest top-1 agreement) and on speed (both plain and with MTP). On bytes it is
beaten by exactly one arm — the fastest NVFP4 one, 15.53 GiB, 0.20 GiB smaller — which costs
2.26× the KLD and 3.5 points of top-1 to get there. Aggressive NVFP4 on this hybrid
GDN/full-attention model loses to plain k-quant at every size we tried; that is the finding, and
this file is the consequence.

## Acknowledgments

Each technique this file relies on, and the source it came from:

- **Trunk at Q4_K_M, MTP block re-typed to Q6_K by a tensor-type override** (`--tensor-type-file`), so the recipe is
  a literal list rather than a hand edit — [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)'s
  `llama-quantize`; the base weights and the MTP head are [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
- **The quality instrument**: `llama-perplexity --kl-divergence` against a full-vocabulary reference dump, run on
  the CPU so the number is not read through the GPU stack —
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp); the audit that set the floor and the vocabulary rule is
  [engine#3333](https://github.com/1bit-MONSTER/engine/issues/3333).
- **The k-quant ladder and its policy floor** (mean KLD ≤ 0.0210 on one reference, both neighbours shown) —
  [engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723), the publishing-gate audit.
- **The Hadamard-rotated NVFP4 arms this file is compared against** load only because the fold was narrowed to the
  trunk: `blk.64` *is* the MTP layer (`block_count 65`, `nextn_predict_layers 1`), `ssm_alpha`/`ssm_beta` are not on
  the loader's `--prism` foldable list, and the head stays unrotated —
  [1bit-MONSTER/engine#3704](https://github.com/1bit-MONSTER/engine/pull/3704).

## Raw runs

The literal commands behind the rows above. Paths are the ones the rows were measured with; the reference is the
same dump for every row, so the columns are comparable.

```
# quality (the KLD / same-top-1 / PPL rows), CPU only, 16 chunks x 512 = 4,080 scored positions
llama-perplexity -m Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf -f wiki.test.raw \
  -c 512 -b 2048 -ub 512 -t 16 -ngl 0 --chunks 16 \
  --kl-divergence-base base-bf16.kld --kl-divergence
#   reference: base-bf16.kld, sha256 22ab9aac8b374b42f28ef3159e4eb9410c4c1a86a6418af280bf46ae2e33215a, 1.89 GiB,
#   produced by the same command on the unquantised BF16 source (Qwen3.8-27B-BF16-merged.gguf, sha256 37dbec17…)
#   instrument: llama-perplexity 0.8.0-dev (build 2, commit 8a263c4fa)

# the quantisation itself (the eight live blk.64 weight tensors, q4_K -> q6_K)
llama-quantize --tensor-type-file mtp-q6k.tensors \
  Qwen3.8-27B-BF16-merged.gguf Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf Q4_K_M 24

# decode, plain and with the MTP head (Strix Halo, gfx1151, same build; 461-token prompt, 128 greedy tokens, 5 reps)
llama-server -m Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf -ngl 99 -c 4096 -fa on --jinja
llama-server -m Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf -ngl 99 -c 4096 -fa on --jinja \
  --spec-type draft-mtp --spec-draft-n-max 3

# prefill (pp512) for the ladder rows
llama-bench -m Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf -p 512 -n 8 -r 3 -ngl 99
```

**No 4-stream row is published for this file.** It is a single-stream ship (MTP head, `-np 1`); the concurrency
numbers on our other Qwen3.8 cards are Loom/card rows, not this one, and none is claimed here.

**Gates.** This repo ships a GGUF and no Loom programs, so there is no `devices.<name>.gates` block to pin: a gate
matrix is anchored to the `programs_sha256` of a program set, and this file has none. The Loom sibling cards
(`1bit-MONSTER/*-loom`) carry that matrix; the checks that do apply here are the two boxes below and the quality
and speed rows above.

## Reproduce one row

The KLD row, from a clean box — one command, one reference, no GPU:

```bash
set -euo pipefail
BASE=base-bf16.kld                    # 22ab9aac…, 1.89 GiB: the BF16 source's own logits
[ -f "$BASE" ] || { echo "need $BASE (see 'Raw runs')" >&2; exit 1; }
llama-perplexity -m Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf -f wiki.test.raw \
  -c 512 -b 2048 -ub 512 -t 16 -ngl 0 --chunks 16 \
  --kl-divergence-base "$BASE" --kl-divergence 2>&1 | tee kld.log
grep -E "Mean    KLD|Same top p|Mean PPL\(Q\)" kld.log
# expect: Mean KLD 0.020742 ± 0.000743, Same top p 93.627 ± 0.382 %
```

Swap `Qwen3.8-27B-Q4_K_M-MTP-Q6K.gguf` for a Q5_K_M or Q6_K build of the same source and the same command gives the
neighbour rows — that is the whole ladder, and it is why the columns are comparable.

## Licence

**apache-2.0**, inherited unchanged from the base. The base model, `Qwen/Qwen3.8-27B`
(https://huggingface.co/Qwen/Qwen3.8-27B), is released by Qwen under **Apache License 2.0**;
the BF16 source we quantised from carries `general.license = apache-2.0` in its own GGUF
metadata. No licence terms were added, removed or narrowed by this quantisation. (Note: the
separate `Qwen3.8-Flash-Next` family, which is a different model, ships under
`qwen-community-1.0`, not apache-2.0 — that does not apply here.)

## Family

One of the [1bit-MONSTER Qwen3.8 variants](https://huggingface.co/collections/1bit-MONSTER/qwen38-variants-1bit-monster-6b0efbb746440fc0c454e3f1),
mirroring Qwen's own [Qwen3.8](https://huggingface.co/collections/Qwen/qwen38) collection.

---

`gate:` **licence** pass - **base_model** pass - **GGUF+recipe** pass - **Loom card** pass ([1bit-MONSTER/Qwen3.8-27B-GGUF-loom](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-GGUF-loom) @ `4e402206`, gates 7/7 measured on Strix Halo) - **measured** pass - **sweet spot** pass (the k-quant ladder above names the pick against both neighbours on one reference). 6/6 on 2026-12-05, `tools/hf_release_check.py`.

## Loom card

The family's Loom card is [1bit-MONSTER/Qwen3.8-27B-GGUF-loom](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-GGUF-loom) @ `4e4022063b8b`, a `loom-card/3` package (`model.json` + `model.json.lock`) for the same model: its lock pins unsloth's `Qwen3.8-27B-UD-Q4_K_XL.gguf` (sha256 `2a5f3565f39c…`), another quant of the checkpoint this file comes from. Its correctness gates were measured on the device: `spec`, `golden`, `compare`, `consistency`, `agent`, `agent_think_off` and `sampling` all pass (loom-benchmark `gates.sh`, LEVEL=quick, loom-serve 0.3.0 / hrx-system `e2c41a7`, llama.cpp ROCm b1395 as the reference, Strix Halo, 2026-12-05). Its speed rows (decode short / 2k / 32k, prefill 1k to 32k, 4-stream, MTP state per row) are on the card. Until then this box was waived (no qwen35 card existed), tracked in engine#3730.

## Publishing decisions

Recorded in [engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723) (the publishing-gate audit, 2026-12-15).

`gate-waived: measured -- the published file measures 93.6 % same top-1, under our 95 % bar; it stays published with that number shown on this card -- #3723`

<!-- 1bit-links 2026-12-28 -->
## Run it on AMD Strix Halo with the 1bit engine

- [Strix Halo guide](https://1bit.gg/strix-halo.html): local LLMs on the Ryzen AI MAX+ 395 (Radeon 8060S GPU and XDNA 2 NPU) on Linux
- [Models measured](https://1bit.gg/models.html) and [how we measure](https://1bit.gg/bench.html)
- [Weekly lab notes on Hugging Face](https://huggingface.co/spaces/1bit-MONSTER/weekly-milestones), with the raw results as CSV
- [Engine source on GitHub](https://github.com/1bit-MONSTER/engine) (Apache-2.0)
