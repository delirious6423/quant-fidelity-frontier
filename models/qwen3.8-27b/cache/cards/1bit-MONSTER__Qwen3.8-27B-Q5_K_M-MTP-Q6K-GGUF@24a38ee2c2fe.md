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
- q5_k_m
- q6_k
- strix-halo
- 1bit-engine
pipeline_tag: text-generation
---

# Qwen3.8-27B — Q5_K_M with the MTP block at Q6_K

<!-- 1bit-family:start -->
> **Family:** Qwen3.8 · [all families](https://huggingface.co/1bit-MONSTER#families) · [start here](https://huggingface.co/1bit-MONSTER#start-here)  
> **Runs on:** HRX GPU (llama.cpp GGUF route in the 1bit engine)  
> **Collection:** [Qwen3.8 variants - 1bit-MONSTER](https://huggingface.co/collections/1bit-MONSTER/qwen38-variants-1bit-monster-6b0efbb746440fc0c454e3f1)
<!-- 1bit-family:end -->

**The quality pick of the plain k-quants for Qwen3.8-27B.** A plain **Q5_K_M** quantisation of
the full model (MTP head included) with the small multi-token-prediction block — `blk.64`,
fifteen tensors of which eight are quantisable — kept at **Q6_K**. It **clears our 95 %
same-top-1 bar**: 95.848 ± 0.140 % on the 80-chunk settling run (chunk-clustered SE 0.152 %,
95.848 − 0.152 = 95.696 ≥ 95); the 16-chunk ladder row is 95.833 ± 0.313 %.

18.23 GiB on disk, decodes at **15.92 tok/s with the MTP head**, **11.04 tok/s** without it.
The smaller, faster Q4_K_M + MTP Q6_K file has its own card
([1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF))
and keeps its below-95 % warning (93.627 %); this is the file to pick when quality matters.

## Quality

Measured with `llama-perplexity`'s KL-divergence mode against the same BF16 reference:

| metric | 16-chunk ladder | 80-chunk settling run |
|---|---|---|
| Mean KLD | **0.007944 ± 0.000439** | **0.009380 ± 0.000222** |
| Same top-1 token | 95.833 ± 0.313 % naive — sd 1.536 %, chunk-clustered SE 0.384 % over 16 chunks (95.833 − 0.384 = 95.449 ≥ 95) | **95.848 ± 0.140 % naive — sd 1.358 %, chunk-clustered SE 0.152 % over 80 chunks (95.848 − 0.152 = 95.696 ≥ 95; clears the bar)** |
| PPL(Q) / PPL(base) | 1.000911 ± 0.002358 | 1.007325 ± 0.001239 |
| Mean PPL(Q) | 7.464497 ± 0.293428 | 6.750670 ± 0.116225 |
| Mean PPL(base) | 7.457703 ± 0.293709 | 6.701580 ± 0.115092 |
| Cor(ln PPL(Q), ln PPL(base)) | 99.82 % | 99.74 % |
| RMS Δp | 2.278 ± 0.111 % | 2.725 ± 0.063 % |

**Instrument (16-chunk ladder).** `llama-perplexity` 0.8.0-dev (build 2, commit `8a263c4fa`),
**CPU only** (`-ngl 0`, 16 threads), over `wiki.test.raw`:

```
llama-perplexity -m Qwen3.8-27B-Q5_K_M-MTP-Q6K.gguf -f wiki.test.raw \
  -c 512 -b 2048 -ub 512 -t 16 -ngl 0 --chunks 16 \
  --kl-divergence-base base-bf16.kld --kl-divergence
```

16 chunks × 512 = 4,080 scored positions, scored against the **full 248,320-token vocabulary**
every position — no top-k truncation, so the KLD is not flattered by ignoring the tail.

**Instrument (80-chunk settling run, 2026-12-20).** The 16-chunk row sits within 1.5 points of
the 95 % bar and the chunk rates scatter ~1.4 %, so a longer run was made on the same corpus
and the same reference source: `llama-perplexity` (same fork, build `a685a04e`), CPU only
(`-ngl 0`, 4 threads), `wiki.test.raw`, 80 chunks × 512 = 40,960 scored positions:

```
llama-perplexity -m Qwen3.8-27B-Q5_K_M-MTP-Q6K.gguf -f wiki.test.raw \
  -c 512 --chunks 80 -b 512 -ub 512 -ngl 0 -t 4 \
  --kl-divergence-base ref-c80.kld --kl-divergence
```

**Reference.** Both rows are scored against the **unquantised BF16 source** of this file, the
upstream BF16 GGUF of Qwen3.8-27B with its MTP head:
`Qwen3.8-27B-BF16-00001-of-00002.gguf` (sha256 `b9966e82b7a4d87028b5eae061d578ee826305ebf8baea5bfc6e09bad0ba191f`)
+ `Qwen3.8-27B-BF16-00002-of-00002.gguf` (sha256 `92e3943c4f9bd6292a7bef82369f65fed9bfed088b9df0fb2fa2ce17c9edfa02`),
54.66 GB, 866 tensors; merged it is 54,657,735,488 B, sha256
`37dbec17e5b27d28f904ec38335cd7e4ce6692d7b3ac3030ea16405b01a9032c` — the same source the
Q4_K_M card names. The ladder's dump is `base-bf16.kld` (sha256
`22ab9aac8b374b42f28ef3159e4eb9410c4c1a86a6418af280bf46ae2e33215a`, 1.89 GiB, PPL
7.4619 ± 0.29427 over 16 chunks); the 80-chunk dump is `ref-c80.kld` from the same source
(BF16 PPL 6.7042 ± 0.11525 over 80 chunks).

**Chunk-clustered SE.** The per-chunk rates are read from the running totals in the
`llama-perplexity` log and the standard error is the scatter of the chunk rates divided by √n
(16 or 80) — the naive binomial ± that `llama-perplexity` prints ignores token correlation and
is shown beside it. Selection rule (sweet spot): the smallest measured rung whose same-top-1 minus one
chunk-clustered SE is ≥ 95 %.

## Speed

| test | result | MTP state |
|---|---|---|
| pp512 (prefill) | 476.78 ± 0.87 tok/s | n/a — prefill, no drafter involved |
| decode, plain | **11.04 tok/s** | **off** — no drafter on the server |
| decode with drafting | **15.92 tok/s** | **on** — `--spec-type draft-mtp --spec-draft-n-max 3` (the in-file `blk.64` head) |
| draft acceptance | 390 / 715 = **54.55 %** | **on** — the server's own `draft acceptance` counter |

**Instrument.** Strix Halo (Radeon 8060S iGPU, gfx1151), same `8a263c4fa` build. Decode:
`llama-server -ngl 99 -c 4096 -np 1 -fa on`, 461-token prompt, 128 greedy tokens, 5
repetitions, **max of the 5** (the box is shared, so a low sample is contamination and the max
is the least-contaminated estimate). Acceptance is the server's own `draft acceptance` counter.
pp512 is `llama-bench -p 512 -n 8 -r 3`. The rows were taken in the same session as the ladder
and the Q4_K_M control on the same protocol, so they are comparable to that card's speed table.

**Known blind spot at these rows.** `llama-perplexity` logs `unused tensor blk.64.*` fifteen
times on this file: the perplexity path never loads the MTP block, so **the KLD column cannot
see `blk.64` at all**. Pinning the head at Q6_K moves bytes and draft behaviour only, never the
KLD column.

## The k-quant ladder

All three rungs from the same BF16 source, with the MTP block held at Q6_K throughout, on one
reference (`base-bf16.kld`) and one instrument (`llama-perplexity` 0.8.0-dev `8a263c4fa`, CPU):

| rung | KLD mean | same-top-1 | bytes | GiB | decode plain | decode MTP | acceptance | pp512 |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M + MTP Q6_K (its own card, below-bar warning) | 0.020742 | 93.627 % | 16,895,871,744 | 15.74 | 12.47 | 19.15 | 37.85 % | 620.66 |
| **Q5_K_M + MTP Q6_K (this file)** | **0.007944** | **95.833 ± 0.313 % naive over 16 chunks** (clustered SE 0.384 %; 95.449 ≥ 95) — **80-chunk settling run 95.848 ± 0.140 % naive, clustered SE 0.152 % (95.696 ≥ 95)** | **19,579,570,944** | **18.23** | **11.04** | **15.92** | **54.55 %** | **476.78** |
| Q6_K uniform | 0.004031 | 96.471 ± 0.289 % | 22,431,001,344 | 20.89 | 9.01 | 14.54 | 45.28 % | 509.35 |

Q4_K_XL does not exist in this quantizer (`llama-quantize` answers `invalid ftype Q4_K_XL`);
only Q4_K_S and Q4_K_M exist in the 4-bit k-quant rung.

Acceptance is not monotone in size (37.85 % → 54.55 % → 45.28 %): the MTP figures are
properties of each exact (trunk, Q6_K head) pair, not of k-quants in general. The policy floor
used by the ladder is mean KLD ≤ 0.0210 on one reference; the Q4_K_M rung clears that floor by
1.2 % and is the speed pick, while this Q5_K_M rung is the smallest plain k-quant that clears
the 95 % same-top-1 bar and is the quality pick.

## Why the MTP block is Q6_K — and what this card does *not* claim

`blk.64` (the `nextn` block, `nextn.eh_proj` plus a full attention/FFN layer) is only used by
the speculative-decoding path. On the perplexity path llama.cpp logs it as *unused* and ignores
it, so **KLD is blind to `blk.64` by construction**. The KLD is therefore identical whichever
precision the head is held at; pinning it at Q6_K is a neutral-cost choice on quality that
moves bytes and draft behaviour only, and it is the configuration our speed rows were taken
on.

## Provenance

| | |
|---|---|
| Source | Unsloth's BF16 GGUF of Qwen3.8-27B with the MTP head, `Qwen3.8-27B-BF16-00001/2-of-00002.gguf` (sha256 `b9966e82…` / `92e3943c…`, 54.66 GB), merged to one file: 54,657,735,488 B, 866 tensors, sha256 `37dbec17e5b27d28f904ec38335cd7e4ce6692d7b3ac3030ea16405b01a9032c`; its metadata records `general.base_model.0 = Qwen/Qwen3.8-27B` and `general.license = apache-2.0` |
| Source sha256 | `37dbec17e5b27d28f904ec38335cd7e4ce6692d7b3ac3030ea16405b01a9032c` (the merged BF16 source, 54,657,735,488 B) |
| Quantizer | `llama-quantize`, 0.8.0-dev (build 2, commit `8a263c4fa`) |
| Command | `llama-quantize --tensor-type-file mtp-q6k.tensors Qwen3.8-27B-BF16-merged.gguf Qwen3.8-27B-Q5_K_M-MTP-Q6K.gguf Q5_K_M 4` |
| Overrides applied | 8 (`blk.64.attn_q/k/v/output`, `ffn_gate/up/down`, `nextn.eh_proj` — `q5_K → q6_K`), logged by the quantizer itself |
| Size | **19,579,570,944 B = 18.23 GiB** |
| sha256 | `6b564986d2b09728895ba4661f4c2d1715e8985d83fc6bf9bdd03943441d70a6` |

`mtp-q6k.tensors` — the complete tensor-type file, verbatim (the same recipe as already public on
the Q4_K_M card; the eight weight tensors are the ones the quantizer actually re-types, the
seven `_norm` / `nextn.*norm` entries are inert 1-D tensors named so that the file is a literal
statement of "the whole of blk.64 at Q6_K"):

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

The file uploaded here was built from the source above and **scored before upload**: both
quality rows (16-chunk and 80-chunk) are this file's own measurements.

## Running it

```bash
# plain
llama-server -m Qwen3.8-27B-Q5_K_M-MTP-Q6K.gguf -ngl 99 -c 4096 -fa on --jinja

# with the MTP head (the 15.92 tok/s row)
llama-server -m Qwen3.8-27B-Q5_K_M-MTP-Q6K.gguf -ngl 99 -c 4096 -fa on --jinja \
  --spec-type draft-mtp --spec-draft-n-max 3
```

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

## Publishing decisions

Recorded in [engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723) (the
publishing-gate audit, 2026-12-15): this is our own quantization of the BF16 source above with
the MTP-head recipe; the 16-chunk ladder row and the 80-chunk settling run both clear the 95 %
same-top-1 bar (rule value 95.696 ≥ 95), so no measured waiver applies to this file.

## Acknowledgments

Each technique this file relies on, and the source it came from:

- **Trunk at Q5_K_M, MTP block re-typed to Q6_K by a tensor-type override** (`--tensor-type-file`),
  so the recipe is a literal list rather than a hand edit — [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)'s
  `llama-quantize`; the base weights and the MTP head are [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
  the BF16 GGUF is [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF).
- **The quality instrument**: `llama-perplexity --kl-divergence` against a full-vocabulary reference dump, run on
  the CPU so the number is not read through the GPU stack —
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp); the audit that set the floor and the vocabulary rule is
  [engine#3333](https://github.com/1bit-MONSTER/engine/issues/3333).
- **The k-quant ladder and its policy floor** (mean KLD ≤ 0.0210 on one reference, both neighbours shown) —
  [engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723), the publishing-gate audit.

<!-- 1bit-links 2026-12-28 -->
## Run it on AMD Strix Halo with the 1bit engine

- [Strix Halo guide](https://1bit.gg/strix-halo.html): local LLMs on the Ryzen AI MAX+ 395 (Radeon 8060S GPU and XDNA 2 NPU) on Linux
- [Models measured](https://1bit.gg/models.html) and [how we measure](https://1bit.gg/bench.html)
- [Weekly lab notes on Hugging Face](https://huggingface.co/spaces/1bit-MONSTER/weekly-milestones), with the raw results as CSV
- [Engine source on GitHub](https://github.com/1bit-MONSTER/engine) (Apache-2.0)
