---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
- unsloth/Qwen3.8-27B-GGUF
base_model_relation: quantized
tags:
- gguf
- mtp
- speculative-decoding
- qwen3.8
---

# Qwen3.8-27B — UD-Q4_K_XL + MTP

> classified `declined`: a superseded bundle, not a current release. Its base file's provenance is unrecorded (see
> Provenance below) and we will not invent a recipe for it. The Qwen3.8-27B release that passes all five
> publishing-gate boxes is [Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF).
> The files here stay for reference ([engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723)).

<!-- 1bit-family:start -->
> **Family:** Qwen3.8 · [all families](https://huggingface.co/1bit-MONSTER#families) · [start here](https://huggingface.co/1bit-MONSTER#start-here)  
> **Runs on:** HRX GPU (llama.cpp GGUF route in the 1bit engine)  
> **Collection:** [Qwen3.8 variants - 1bit-MONSTER](https://huggingface.co/collections/1bit-MONSTER/qwen38-variants-1bit-monster-6b0efbb746440fc0c454e3f1)
<!-- 1bit-family:end -->

A ready-to-run bundle of the quantization/draft-head combination we measured as the
speed/quality "sweet spot" for Qwen3.8-27B on consumer AMD hardware (Strix Halo iGPU,
Vulkan): Unsloth's `UD-Q4_K_XL` dynamic quant paired with its matching MTP (multi-token
prediction) draft head, used together via speculative decoding.

This repo doesn't introduce new weights — it packages two files Unsloth already
publishes separately (`unsloth/Qwen3.8-27B-GGUF`) as one bundle, documented with the
specific combination and flags we measured to work best together.

## Contents

- `Qwen3.8-27B-UD-Q4_K_XL.gguf` — the base model, Unsloth's Dynamic 2.0 Q4_K_XL quant.
- `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` — the matching MTP draft head, same base model.

## Provenance: what made these bytes, and what we could not establish

| file | size | sha256 (this repo) | what produced it |
|---|---|---|---|
| `Qwen3.8-27B-UD-Q4_K_XL.gguf` | 17,559,178,144 B | `3f227079003add25…` | **`provenance-unrecorded`.** The file's own GGUF metadata says `general.quantized_by = Unsloth` and `general.base_model.0.repo_url = https://huggingface.co/Qwen/Qwen3.8-27B`; but no quantiser command line exists in any record on the box, and **no revision of `unsloth/Qwen3.8-27B-GGUF` publishes these exact bytes** (checked 2026-12-01: 50 commits touch that path; current main is 17,659,407,264 B, sha256 `2a5f3565…`). So we claim no recipe, no per-tensor map and no source hash for this file. |
| `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | 1,369,590,656 B | `50d9ce5a6da381bb…` | **Byte-identical to `unsloth/Qwen3.8-27B-GGUF` @ `4af51b35`, `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`, sha256 `50d9ce5a6da381bb…`** — a verbatim re-host; we ran no quantiser on it. Match verified by comparing the two repos' published size and LFS sha256 on 2026-12-01. |

No new weights were created by this repo: it re-hosts two files and documents the combination. If you need a
recipe you can re-run, use `Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF`, whose provenance block records the exact quantiser
invocation, the per-tensor type map and the BF16 source hash.

## Quality

| row | mean KLD | same top-1 | reference | instrument |
|---|---|---|---|---|
| this repo's `Qwen3.8-27B-UD-Q4_K_XL.gguf` (sha256 `3f227079…`) — the September ladder | 0.0081 | 95.3 % | **reference-unrecorded** (the ladder's reference file and the run's command line were not kept) | `llama-perplexity --kl-divergence`, Strix Halo, Vulkan build |
| unsloth's current rebuild of the same quant (sha256 `2a5f3565…`, 17.66 GB) — **not the bytes in this repo** | 0.00524 | 96.94 % | `base-bf16.kld`, sha256 `22ab9aac8b374b42f28ef3159e4eb9410c4c1a86a6418af280bf46ae2e33215a`, 16 × 512 = 4,080 positions, full 248,320-token vocabulary | `llama-perplexity --kl-divergence`, GPU, build `5776842df` |

**Two sources, and they disagree.** 0.0081 and 0.00524 are not two measurements of one file: ours is 17.56 GB and
Unsloth's current rebuild is 17.66 GB, measured months apart on different builds. We keep both and attribute each
instead of picking the kinder number. The consequence is stated plainly: **the only quality row we have for the
bytes in this repo has an unrecorded reference**, so treat this file as
`quality-row-reference-unrecorded` until it is re-scored against `base-bf16.kld`.

## Why this combination

Measured on Strix Halo (Vulkan backend), across the UD quant ladder (IQ4_XS through
Q8_0) with and without MTP speculative decoding:

- **UD-Q4_K_XL** was the accuracy/speed sweet spot: KLD 0.0081 and 95.3% top-1 agreement
  against the reference, with IQ4_XS matching its speed at 2.3x the KLD, and Q5/Q8
  costing meaningfully more for little accuracy gain. (That ladder is prose, not rows: the
  per-rung KLD/size table was not kept, so this card does not present it as a measured ladder —
  the gate records it as `sweet-spot-unmeasured`.)
- Pairing it with the **MTP draft head** (`--spec-type draft-mtp -md MTP/mtp-Qwen3.8-27B-Q4_0.gguf`,
  default max draft length of 3) took decode from ~12 tok/s to 29–36 tok/s in raw
  `llama.cpp`, and 35.0 / 28.3 / 28.9 tok/s (code / prose / short prompts) through our
  own engine's `1bit serve --mtp`, vs 12.2 tok/s without it. Vulkan was consistently the
  better backend for this pairing over ROCm.

## Speed

| test | result | MTP state |
|---|---|---|
| decode, `llama.cpp` Vulkan, Strix Halo | 29-36 tok/s | **on** — `--spec-type draft-mtp -md MTP/mtp-Qwen3.8-27B-Q4_0.gguf`, draft n-max 3 |
| decode via `1bit serve --mtp`, code / prose / short | 35.0 / 28.3 / 28.9 tok/s | **on** — same head, engine default draft length 3 |
| decode via `1bit serve`, no head | 12.2 tok/s | **off** |
| prefill | **unmeasured** | no prefill row was measured for this bundle; do not infer one from the decode rows |

## Running it

With plain `llama.cpp` (`llama-server`, Vulkan build):

```bash
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --spec-type draft-mtp -md MTP/mtp-Qwen3.8-27B-Q4_0.gguf \
  -ngl 99 --jinja
```

With the [1bit engine](https://github.com/1bit-MONSTER/engine) (`1bit serve`):

```bash
1bit serve -m Qwen3.8-27B-UD-Q4_K_XL.gguf --device hrx \
  --mtp MTP/mtp-Qwen3.8-27B-Q4_0.gguf
```

`--spec-draft-n-max` (or the engine's default) controls the draft length; 3 was the
measured best for this model — 5 was slower.

## DFlash2 drafter (alternative to the MTP head)

The same target file also runs with the DFlash2 block drafter, converted in
[1bit-MONSTER/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-DFlash2-GGUF)
(Q8_0 and Q4_K). On the 1bit engine's HRX route:

```bash
1bit serve -m Qwen3.8-27B-UD-Q4_K_XL.gguf --device hrx --dflash Qwen3.8-27B-DFlash2-q8_0.gguf
```

`--mtp` and `--dflash` are exclusive. DFlash2 drafts longer blocks, so it pays most on code and
structured output; the MTP head above stays the better default for short chat turns.

## Attribution

- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache 2.0).
- Quantization and MTP draft head: [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
  (Unsloth Dynamic 2.0 GGUFs). All credit for the actual weights goes to the Qwen team
  and Unsloth — this repo only documents and bundles a specific combination we found
  and measured.
- License: Apache 2.0, inherited from the base model and the upstream GGUF repo.

---

`gate:` **licence** pass - **base_model** pass - **GGUF+recipe** fail (`provenance-unrecorded` for the body: no revision of the upstream repo publishes these bytes, so we claim neither a command nor a source hash) - **Loom card** waived (`no-loom-yet: qwen35` — no Loom card exists for this family at our pin; the port is tracked in engine#3730) - **measured** pass on the checker's text, but the row on these bytes has an unrecorded reference and there is no prompt-throughput row: see the Quality table, and re-score against `base-bf16.kld` - **sweet spot** fail (prose ladder only). 2026-12-02, `tools/hf_release_check.py`.

<!-- 1bit-links 2026-12-28 -->
## Run it on AMD Strix Halo with the 1bit engine

- [Strix Halo guide](https://1bit.gg/strix-halo.html): local LLMs on the Ryzen AI MAX+ 395 (Radeon 8060S GPU and XDNA 2 NPU) on Linux
- [Models measured](https://1bit.gg/models.html) and [how we measure](https://1bit.gg/bench.html)
- [Weekly lab notes on Hugging Face](https://huggingface.co/spaces/1bit-MONSTER/weekly-milestones), with the raw results as CSV
- [Engine source on GitHub](https://github.com/1bit-MONSTER/engine) (Apache-2.0)
