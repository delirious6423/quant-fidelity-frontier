---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
- z-lab/Qwen3.8-27B-DFlash2
base_model_relation: quantized
tags:
- gguf
- dflash2
- speculative-decoding
- draft-model
- qwen3.8
---

# Qwen3.8-27B DFlash2 drafters — GGUF

> classified **`declined`**: the boxes a release would need (a KLD row, a decode row, a sweet-spot pick) are answered by the target card this drafter serves; scored here they would be a second, weaker copy of that evidence. **Not used on its own.**

<!-- 1bit-family:start -->
> **Family:** Qwen3.8 · [all families](https://huggingface.co/1bit-MONSTER#families) · [start here](https://huggingface.co/1bit-MONSTER#start-here)  
> **Runs on:** HRX GPU (llama.cpp GGUF route in the 1bit engine)  
> **Collection:** [Qwen3.8 variants - 1bit-MONSTER](https://huggingface.co/collections/1bit-MONSTER/qwen38-variants-1bit-monster-6b0efbb746440fc0c454e3f1)
<!-- 1bit-family:end -->

GGUF conversions of the DFlash 2 draft model for `Qwen/Qwen3.8-27B`
([z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2), Apache-2.0,
a mirror of `incoai/Qwen3.8-27B-DFlash2`). This is not a standalone language model: it drafts
blocks of tokens that a Qwen3.8-27B target verifies, so it only runs inside a speculative-decoding
server next to a Qwen3.8-27B GGUF. The weights are the original drafter's, converted and quantized;
nothing was retrained.

## Contents

| file | type | size |
|---|---|---|
| `Qwen3.8-27B-DFlash2-q8_0.gguf` | Q8_0 | 2.06 GB |
| `Qwen3.8-27B-DFlash2-q4k.gguf` | Q4_K | 1.21 GB |

Both carry the drafter's metadata: `dflash.block_size = 8` (seven drafted tokens per verify step)
and `dflash.selector_top_k = 16`. The Q8_0 file is what the drafter's own README recommends over
BF16; the Q4_K file is the smaller alternative.

## How they were made

```bash
hf download Qwen/Qwen3.8-27B --include "*.json" "*.jinja" "merges.txt" "vocab.json" --local-dir Qwen3.8-27B-hf
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir DFlash2
python convert_hf_to_gguf.py DFlash2 --target-model-dir Qwen3.8-27B-hf --outtype bf16 --outfile Qwen3.8-27B-DFlash2-bf16.gguf
llama-quantize Qwen3.8-27B-DFlash2-bf16.gguf Qwen3.8-27B-DFlash2-q8_0.gguf Q8_0
llama-quantize Qwen3.8-27B-DFlash2-bf16.gguf Qwen3.8-27B-DFlash2-q4k.gguf Q4_K
```

with the [1bit-MONSTER/llama.cpp](https://github.com/1bit-MONSTER/llama.cpp) fork (branch
`1bit/hrx-vulkan-patched`), whose DFlash2 support is the upstream port
(`ggml-org/llama.cpp#27816`) plus the fork's HRX runtime changes.

**Source sha256.** `convert_hf_to_gguf.py` read `z-lab/Qwen3.8-27B-DFlash2` @ revision `50307d4c4cde`,
`model.safetensors`, **source sha256 `67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c`**
(3,848,817,896 B) — the bytes the recipe starts from. The intermediate `Qwen3.8-27B-DFlash2-bf16.gguf`, which is
what `llama-quantize` actually read, was deleted after conversion and its own sha256 was **not recorded**
(`provenance-unrecorded` for that one hop). The chain is therefore: source safetensors (hash above) → bf16 GGUF
(hash unrecorded) → the two files here (sha256 `6f939962045a3cbe…` Q8_0, `d0bdda550dd18dd7…` Q4_K).

## Measured: what a drafter can and cannot be scored on

A drafter has no quality or speed row of its own — the numbers that matter are the *target's* decode rate and the
drafter's acceptance rate, and both belong to the target card that runs it. That is why this repo carries none:

| row | result |
|---|---|
| quality (KLD / same top-1) | **unmeasured** — a drafter is verified by the target, not scored against a reference |
| decode speed | **unmeasured** here; on a Qwen3.8-27B target the DFlash2 path measures 45.7 tok/s on code (Qwen3.8-27B-Q4_0-H32 card) |
| speculative acceptance | **unmeasured** here; recorded per target card and per prompt class |

## Running it

With the [1bit engine](https://github.com/1bit-MONSTER/engine) (`1bit serve`), next to any
Qwen3.8-27B GGUF, for example the
[`UD-Q4_K_XL` bundle](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-UD-Q4_K_XL-MTP):

```bash
1bit serve -m Qwen3.8-27B-UD-Q4_K_XL.gguf --device hrx --dflash Qwen3.8-27B-DFlash2-q8_0.gguf
```

`--mtp` and `--dflash` are exclusive. The engine keeps the drafter's whole 8-token blocks
(`--spec-draft-p-min 0`, set by its built-in recipe for this model); raising the threshold throws
blocks away and slows prose. With plain `llama.cpp` (`llama-server`) use the fork and
`--spec-type draft-dflash -md Qwen3.8-27B-DFlash2-q8_0.gguf`.

When to pick it over the in-file MTP head: DFlash2 drafts longer blocks, so it pays most on
code and structured output; the MTP head (`--mtp`) stays the better default for short chat
turns. A drafted token is kept only when the target model agrees, so the output is the target's own.

## License

Apache-2.0, as the drafter it converts (see `LICENSE`). Qwen3.8-27B itself is Apache-2.0.

---

`gate:` **licence** pass - **base_model** pass - **GGUF+recipe** pass (conversion + `llama-quantize` commands, source sha256 of the z-lab safetensors; the intermediate bf16 GGUF's hash is unrecorded) - **Loom card** waived (`no-loom-yet: qwen35` — no Loom card exists for this family at our pin; the port is tracked in engine#3730) - **measured** fail (a drafter has no KLD or decode row of its own: those belong to the target card) - **sweet spot** fail (no pick to make). 2026-12-02, `tools/hf_release_check.py`.

<!-- 1bit-links 2026-12-28 -->
## Run it on AMD Strix Halo with the 1bit engine

- [Strix Halo guide](https://1bit.gg/strix-halo.html): local LLMs on the Ryzen AI MAX+ 395 (Radeon 8060S GPU and XDNA 2 NPU) on Linux
- [Models measured](https://1bit.gg/models.html) and [how we measure](https://1bit.gg/bench.html)
- [Weekly lab notes on Hugging Face](https://huggingface.co/spaces/1bit-MONSTER/weekly-milestones), with the raw results as CSV
- [Engine source on GitHub](https://github.com/1bit-MONSTER/engine) (Apache-2.0)
