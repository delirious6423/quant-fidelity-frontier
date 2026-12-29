---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- gguf
- 1bit-engine
- strix-halo
- rocm
- hadamard
- w4a4
pipeline_tag: text-generation
---

# Qwen3.8-27B Q4_0-H32 (Hadamard-rotated) for the 1bit engine

> [!WARNING]
> **The 1bit engine dropped this format.** `1bit serve` refuses H32 files (Hadamard-rotated Q4_0, stamped
> `onebit.hadamard_q4_0 = 32`) on every device, per the engine's [`docs/serve.md`](https://github.com/1bit-MONSTER/engine/blob/main/docs/serve.md): "the format is dropped; use the
> model's UD-Q4_K_XL or another standard GGUF". The lean ROCm W4A4 route that ran it, and `tools/hadamard_q4_0.py`
> that made it, are removed. A llama.cpp build without that route loads the file but computes garbage: the engine fork's
> CPU build (`f50b2dac6`) measured mean KLD 11.57 and 0.000 % same top-1 against BF16 (2026-11-29, wikitext-2
> 40 x 512). Nothing current runs this file; it is kept for the
> record. **To run Qwen3.8-27B, see [Run Qwen3.8-27B instead](#run-qwen38-27b-instead).**
>
> **Below our 95 % same-top-1 bar.** Measured **89.3 % same top-1** against BF16 (mean KLD 0.055, PPL 6.096) with
> `llama-perplexity --kl-divergence` over wikitext-2, 40 x 512 positions, 2026-09-28, with the engine build of that
> date ([table below](#measured-strix-halo-2026-09-28); the BF16 reference file's sha256 was not recorded).

<!-- 1bit-family:start -->
> **Family:** Qwen3.8 · [all families](https://huggingface.co/1bit-MONSTER#families) · [start here](https://huggingface.co/1bit-MONSTER#start-here)  
> **Runs on:** nothing current: the 1bit engine dropped the H32 format (see the warning above)  
> **Collection:** [Qwen3.8 variants - 1bit-MONSTER](https://huggingface.co/collections/1bit-MONSTER/qwen38-variants-1bit-monster-6b0efbb746440fc0c454e3f1)
<!-- 1bit-family:end -->

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) as a Q4_0 GGUF whose matmul weights
are rotated by a 32-point Walsh-Hadamard transform. It is made for the prompt-processing route of
the [1bit engine](https://github.com/1bit-MONSTER/engine) on AMD Strix Halo (Ryzen AI Max+ 395,
Radeon 8060S): 4-bit weights times 4-bit activations on the GPU's matrix units, with the rotation
keeping the 4-bit activations close to the full model.

**It only ever ran correctly on the 1bit engine's former lean ROCm build**, which has since been removed. Its weights
are rotated, so the activations must be rotated the same way, and only that build did it. Stock llama.cpp loads the
file but computes garbage, and current `1bit serve` refuses it by name (it carries `onebit.hadamard_q4_0 = 32`).

## Run Qwen3.8-27B instead

Use a standard GGUF of the same model; the 1bit engine serves these on its HRX route:

```sh
# Unsloth's UD-Q4_K_XL (unsloth/Qwen3.8-27B-GGUF): the file serve's own H32 refusal points to
1bit serve -m Qwen3.8-27B-UD-Q4_K_XL.gguf --device hrx
```

| file | same top-1 vs BF16 | size | where |
|---|---|---|---|
| Unsloth `UD-Q4_K_XL` | 95.784 % (KLD 0.006792) | 16.35 GiB | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF); measured on the [Q4_K_M-MTP-Q6K card](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF)'s shared reference (`base-bf16.kld`, 16 x 512) |
| Unsloth `UD-Q4_K_M` | 95.980 % (KLD 0.009719) | 15.43 GiB | same repo and reference |

On the same model there is also a Loom package for the engine's Loom route:
[1bit-MONSTER/Qwen3.8-27B-GGUF-loom](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-GGUF-loom) (UD-Q4_K_XL, correctness
gates 7/7 measured on Strix Halo).

## Measured (Strix Halo, 2026-09-28)

KLD against BF16 over wikitext-2 (40 x 512); pp512 from llama-bench (ub 512):

| Qwen3.8-27B | pp512 | PPL | Mean KLD | Same top token |
|---|---|---|---|---|
| Q4_0, exact int8 | ~400 | 6.021 | 0.029 | 91.9% |
| Q4_0, W4A4 without rotation | 461-488 | 6.241 | 0.084 | 87.4% |
| **this file, W4A4** | **509** | **6.096** | **0.055** | **89.3%** |

**Reference and instrument.** The KLD rows were measured with `llama-perplexity --kl-divergence` on the CPU
against a BF16 GGUF of the same model, over wikitext-2 at **40 x 512 positions**; pp512 is `llama-bench -p 512`
(`ub` 512) on the same box, 2026-09-28. Two honest caveats: the **reference file's sha256 was not recorded**
(`reference-unrecorded`), and these 40 x 512 rows are **not directly comparable** with the 27B family's current
reference — `base-bf16.kld` (sha256 `22ab9aac8b374b42f28ef3159e4eb9410c4c1a86a6418af280bf46ae2e33215a`,
16 x 512 = 4,080 positions) — whose rows carry a different chunk count and are quoted on the MTP cards.

**Historical (2026-09-28, before the format was dropped; current `1bit serve` refuses this file).** Through `1bit serve` then: a 1,838-token prompt at 440-470 tok/s. Decode on this route is about
11 tok/s with **no drafter** (MTP is off: this file's route does not speculative-decode); for decode-heavy work run
Unsloth's Qwen3.8-27B GGUF on the engine's Vulkan route with the DFlash2 drafter
(`1bit serve --device hrx --dflash ...`, 45.7 tok/s on code, **drafter on**).

The two historical `1bit serve` figures above, as rows (this file, Strix Halo gfx1151, HRX route, 2026-09-28; not reproducible on today's engine):

| route | test | result | MTP / drafter |
|---|---|---|---|
| `1bit serve --device hrx`, this file | prefill, 1,838-token prompt | 440-470 tok/s | off (no drafter) |
| `1bit serve --device hrx`, this file | decode | ~11 tok/s | off (no drafter) |

## How it was made

```sh
tools/hadamard_q4_0.py Qwen3.8-27B-Q8_0.gguf Qwen3.8-27B-Q4_0-H32.gguf --imatrix imatrix_unsloth.gguf
```

That script runs, in order: a 32-point Walsh-Hadamard rotation of the 456 matmul weights, the same rotation of the
imatrix (`imatrix_unsloth.gguf`), and then

```sh
llama-quantize --allow-requantize --override-kv onebit.hadamard_q4_0=int:32 \
  --imatrix <rotated imatrix> <rotated source>.gguf Qwen3.8-27B-Q4_0-H32.gguf Q4_0
```

— i.e. `llama-quantize` writes `Q4_0` for exactly the rotated tensors and a non-`Q4_0` type for every other matmul
weight, and stamps `onebit.hadamard_q4_0 = 32` so the lean ROCm build applies the same rotation to the activations.

From [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)'s Q8_0 and its
imatrix. Rotated and Q4_0: the attention, FFN and delta-net alpha/beta projections (456 tensors).
`ssm_out` is Q5_K, the output head Q6_K, the MTP projection Q8_0, norms and convolutions F32.
15,182 MiB (4.66 bits per weight).

**Source.** `unsloth/Qwen3.8-27B-GGUF` `Qwen3.8-27B-Q8_0.gguf`, **source sha256
`a680f44a06920e5d689774823782006aa3acc8db95750323373b24139b67e348`** (29,047,086,048 B, as published at
revision `4af51b35`; the file in this repo records `general.quantized_by = Unsloth` in its own metadata, which
matches that parent). We did not hash the local copy at build time, so the hash above is the upstream file's, not a
recorded hash of the copy used on 2026-09-28 — if Unsloth re-quantises that file the hash will move and this row
will need re-checking.

sha256 `fd61323dd0f78deeb65f7af5a5b2dcd8468af1edb531a9cd37d156bf49e37df4`

## Licence

Apache-2.0, as the base model ([LICENSE](LICENSE)). Qwen3.8 by the Qwen team. Quantization
source and imatrix by Unsloth.

---

`gate:` **licence** pass - **base_model** pass - **GGUF+recipe** pass (`llama-quantize` under `tools/hadamard_q4_0.py`, source sha256 of the unsloth Q8_0) - **Loom card** waived (`no-loom-yet: qwen35` — no Loom card exists for this family at our pin; the port is tracked in engine#3730) - **measured** pass (KLD instrument + `llama-bench` pp512 named; the reference file's hash is unrecorded) - **sweet spot** pass (declared speed-first: below our quality bar). 2026-12-02, `tools/hf_release_check.py`.

<!-- 1bit-links 2026-12-28 -->
## Run it on AMD Strix Halo with the 1bit engine

- [Strix Halo guide](https://1bit.gg/strix-halo.html): local LLMs on the Ryzen AI MAX+ 395 (Radeon 8060S GPU and XDNA 2 NPU) on Linux
- [Models measured](https://1bit.gg/models.html) and [how we measure](https://1bit.gg/bench.html)
- [Weekly lab notes on Hugging Face](https://huggingface.co/spaces/1bit-MONSTER/weekly-milestones), with the raw results as CSV
- [Engine source on GitHub](https://github.com/1bit-MONSTER/engine) (Apache-2.0)
