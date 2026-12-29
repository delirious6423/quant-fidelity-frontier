---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
- unsloth/Qwen3.8-Flash-Next-GGUF
base_model_relation: quantized
tags:
- gguf
- mtp
- speculative-decoding
- qwen3.8
- moe
---

# Qwen3.8 Flash-Next — UD-Q4_K_XL + MTP

> [!WARNING]
> Same top-p is **92.64 %** against unsloth's Q8_0, below our 95 % bar. Median token is unaffected (−0.003 %); the
> divergence is in the bottom ~5 % of tokens. Measured vs Q8_0, not BF16 — no BF16 GGUF exists and the 335 GiB
> full-precision reference does not fit on the measurement machine, so no same-top-1 number against it can be produced here. Numbers in [Measured](#measured); tracked in
> [engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723#issuecomment-7453823125).

<!-- 1bit-family:start -->
> **Family:** Qwen3.8 · [all families](https://huggingface.co/1bit-MONSTER#families) · [start here](https://huggingface.co/1bit-MONSTER#start-here)  
> **Runs on:** HRX GPU (llama.cpp GGUF route in the 1bit engine)  
> **Collection:** [Qwen3.8 variants - 1bit-MONSTER](https://huggingface.co/collections/1bit-MONSTER/qwen38-variants-1bit-monster-6b0efbb746440fc0c454e3f1)
<!-- 1bit-family:end -->

A ready-to-run bundle of the quantization/draft-head combination we measured as the
speed sweet spot for Qwen3.8 Flash-Next (the ~175B, 512-expert top-10 MoE variant of
Qwen3.8) on consumer AMD hardware (Strix Halo iGPU): Unsloth's `UD-Q4_K_XL` dynamic
quant paired with its matching MTP (multi-token prediction) draft head.

This repo doesn't introduce new weights — it packages files Unsloth already publishes
separately (`unsloth/Qwen3.8-Flash-Next-GGUF`) as one bundle, documented with the
specific combination and flags we measured to work best together.

## Contents

- `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-*-of-00004.gguf` — the base model
  (4 shards), Unsloth's Dynamic 2.0 Q4_K_XL quant.
- `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` — the matching MTP draft head.

## Provenance: `provenance-unrecorded`

| file | size | sha256 (this repo) |
|---|---|---|
| `UD-Q4_K_XL/…-00001-of-00004.gguf` | 10,946,624 B | `4448186216b3af4c…` |
| `UD-Q4_K_XL/…-00002-of-00004.gguf` | 49,859,583,136 B | `3f342f1c1580473f…` |
| `UD-Q4_K_XL/…-00003-of-00004.gguf` | 49,376,141,504 B | `56758f40269cad5c…` |
| `UD-Q4_K_XL/…-00004-of-00004.gguf` | 12,087,983,520 B | `753bda48b98ba4f1…` |
| `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | 4,137,429,120 B | `cd87e5d1a4dadaee…` |

**We cannot state a quantiser command or a source sha256 for any of these five files, and we will not invent one.**
The bundle was assembled in the 26 September batch that predates any recipe record on the box. What the evidence
does say: the GGUF metadata of shard 1 names `general.name = Qwen3.8 Flash Next` and `general.architecture =
qwen4exp` but carries **no** `general.quantized_by` field; and **no revision of `unsloth/Qwen3.8-Flash-Next-GGUF`
publishes these exact bytes** — checked 2026-12-01 against all 42 commits that touch the UD-Q4_K_XL path: current
main's shard 1 is 10,946,618 B (six bytes shorter) and shards 2-4 are 49,720,539,552 / 32,803,030,176 /
28,800,138,432 B, none matching. So the files are *some* Unsloth Dynamic 2.0 export or a local re-shard of one, and
the exact parent revision is `provenance-unrecorded`. Treat the per-file sha256 above as the only anchor we have.

## Why this combination, and a caveat

Measured on Strix Halo, resident UD-Q4_K_XL decodes at ~26 tok/s. Pairing it with the
MTP draft head (`--spec-type draft-mtp -md MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf -ngld 99
--spec-draft-n-max 3`) took that to **40–49 tok/s** — the largest speedup we measured
across the Qwen3.8 family (`--spec-draft-n-max 5` was slower than 3).

| test | result | MTP state |
|---|---|---|
| decode, resident UD-Q4_K_XL | ~26 tok/s | **off** — no drafter |
| decode, with the MTP head | 40-49 tok/s | **on** — `--spec-type draft-mtp -md MTP/…`, draft n-max 3 |
| decode, `-ot per_layer_token_embd=CPU` (frees ~27 GB) | 17-23 tok/s | off |
| decode, `--cpu-moe` | 10-17 tok/s | off |
| prefill | **unmeasured** | no prefill row was measured for this bundle |
| quality (KLD / same top-1) | KLD 0.00672, same top-1 **92.641 %** — below the 95 % bar | vs unsloth Q8_0, not BF16; see [Measured](#measured) ([engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723)) |

**Caveat, as of the last time we measured this (2026-09-24):** upstream `llama.cpp` at
the time couldn't load the standalone `qwen4exp` MTP head on its own
(`check_tensor_dims: output_hc_norm.weight not found`) — we had to build from Unsloth's
`danielhanchen/llama.cpp` branch `qwen4exp/mtp` to get the numbers above. Our own
engine merged the upstream fix for this (`ggml-org#28243`) in engine PR #110, so
`1bit serve --mtp` should work directly, but we have not re-run the benchmark against
that build (it needs the full ~109 GB resident, and we didn't want to risk another OOM
on a shared box mid-measurement). Numbers above are real and reproducible with the
`qwen4exp/mtp` branch; treat the engine-native path as *should work, not yet
re-verified*.

If you have the RAM headroom to spare (this needs on the order of 110 GB resident for
weights alone), `-ot per_layer_token_embd=CPU` frees about 27 GB at a cost of dropping
to 17–23 tok/s, and `--cpu-moe` further trades speed for memory (10–17 tok/s).

## Measured

| quantity | value | against |
|---|---|---|
| PPL | **3.3346 ± 0.0547** | unsloth `Qwen3.8-Flash-Next-GGUF` **Q8_0** @ `f5d175de` (base PPL 3.3139 ± 0.054) |
| Mean KLD | **0.00672 ± 0.00312** | same base |
| RMS Δp | **7.795 ± 0.152 %** | same base |
| Same top-p | **92.641 ± 0.204 %** | same base |
| Median Δp | −0.003 % (1 % tail −27.7 %, 0.1 % tail −60.0 %, min −85.8 %) | same base |

Measured 2026-12-06, `-c 512 -b 512 --chunks 64`, `-ngl 0 --no-repack`, CPU, 64/64 chunks.

The full-precision BF16 reference (335 GiB safetensors) does not fit the measurement box, so this
row is against Q8_0, not BF16. `Qwen/Qwen3.8-Flash-Next` publishes no GGUF, so there is no
full-precision GGUF to compare against at any size.

| quant | PPL | Mean KLD | Same top-1 |
|---|---|---|---|
| UD-Q4_K_XL (this repo) | 3.3346 | 0.00672 | 92.641 % |

## Running it

With `llama.cpp` built from Unsloth's `qwen4exp/mtp` branch (known-good, per above):

```bash
llama-server -m UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --spec-type draft-mtp -md MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf -ngld 99 \
  --spec-draft-n-max 3 -ngl 99 --jinja
```

With the [1bit engine](https://github.com/1bit-MONSTER/engine) (`1bit serve`, not yet
re-benchmarked with MTP on this model — see caveat above):

```bash
1bit serve -m UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --device hrx --mtp MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
```

## Attribution

- Base model: Qwen3.8 Flash-Next (Qwen team).
- Quantization and MTP draft head: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)
  (Unsloth Dynamic 2.0 GGUFs). All credit for the actual weights goes to the Qwen team
  and Unsloth — this repo only documents and bundles a specific combination we found
  and measured.
- **License: [Qwen Community License 1.0](LICENSE)**, not Apache 2.0 — this model uses a
  different license than most of the Qwen3.8 family. It's permissive for most use
  (including commercial), with two carve-outs: prominent model-name attribution once a
  product built on it crosses 100M MAU / $20M monthly revenue, and a separate license
  required for "Model as a Service" or "AI Work Assistant" businesses. Read the full
  text in `LICENSE` before commercial use.

---

`gate:` **licence** pass - **base_model** pass - **GGUF+recipe** fail (`provenance-unrecorded`: no quantiser command and no matching upstream revision) - **Loom card** waived (`no-loom-yet: qwen35` — no Loom card and no port can be produced on this machine: the full-precision BF16 reference (335 GiB safetensors) does not fit on the measurement machine; recorded in #3723) (the family match by the token `flash` hits `GLM-4.7-Flash-GGUF-loom`, which is not this family - engine#3723) - **measured** fail (no KLD: the BF16 reference does not fit the box; no prompt-throughput row) - **sweet spot** fail (unmeasured). 2026-12-02, `tools/hf_release_check.py`.

## Publishing decisions

Recorded in [engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723) (the publishing-gate audit, 2026-12-15).

`gate-waived: measured, sweet_spot -- the full-precision reference does not fit on the measurement machine (335 GiB BF16 safetensors), so no same-top-1 number against it can be produced here; the published file measures 92.64 % same top-1 against unsloth's Q8_0, under our 95 % bar, and stays published with the below-bar warning on this card -- #3723`

`gate-waived: gguf -- the quantiser recipe was not recorded and re-quantising needs a full-precision source of over 200 GB, beyond our build box; the Provenance section above records what is known of the source and the sha256 of every file -- #3723`

<!-- 1bit-links 2026-12-28 -->
## Run it on AMD Strix Halo with the 1bit engine

- [Strix Halo guide](https://1bit.gg/strix-halo.html): local LLMs on the Ryzen AI MAX+ 395 (Radeon 8060S GPU and XDNA 2 NPU) on Linux
- [Models measured](https://1bit.gg/models.html) and [how we measure](https://1bit.gg/bench.html)
- [Weekly lab notes on Hugging Face](https://huggingface.co/spaces/1bit-MONSTER/weekly-milestones), with the raw results as CSV
- [Engine source on GitHub](https://github.com/1bit-MONSTER/engine) (Apache-2.0)
