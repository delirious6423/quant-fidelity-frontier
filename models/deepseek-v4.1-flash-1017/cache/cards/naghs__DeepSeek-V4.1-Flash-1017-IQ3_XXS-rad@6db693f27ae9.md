---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- deepseek
- radiance
- rad
- iq3_xxs
- quantized
- text-generation
---

# DeepSeek-V4.1-Flash-1017 IQ3_XXS (.rad for Radiance)

A 3-bit, text-only [Radiance](https://codeberg.org/StillDeadcode/radiance) `.rad` of
[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017),
converted from the official release. It is my
[IQ2_XXS build](https://huggingface.co/naghs/DeepSeek-V4.1-Flash-1017-IQ2_XXS-rad) with the routed experts at
`iq3_xxs` instead of `iq2_xxs` and the same recipe otherwise. There is also an
[IQ4_NL build](https://huggingface.co/naghs/DeepSeek-V4.1-Flash-1017-IQ4_NL-rad).

> **Quality has not been measured.** The routed experts are `iq3_xxs` (about 3.06 bits a weight),
> quantized from DeepSeek's shipped MXFP4 with an importance matrix. No perplexity or benchmark
> comparison of this file against the release or against the IQ2_XXS build exists.

## What's inside

| Part | Type |
|---|---|
| Routed experts, layers 0-39 (`gate_up` and `down`) | `iq3_xxs`, from the release's MXFP4, with an importance matrix (below) |
| DSpark drafter experts (blocks 40-42) | `iq4_nl` |
| Attention | `q6_K` or `q5_K` by layer, as in Radiance's `deepseek41-ud-iq1s` recipe |
| Shared experts | `q6_K` or `q8_0` by layer, as in the same recipe |
| `engram_kv`, `token_embd`, `output` | `q6_K` |
| Engram table (`per_layer_token_embd`) | `iq4_nl` |
| Norms, routers, compressors, drafter linears | f32 or bf16 (not quantized) |
| Vision tower | **not included** (text only) |
| DSpark drafter | included; I don't use it |

- File size: 345,507,889,408 bytes (321.78 GiB), split into 8 parts below 50 GB for upload.

## Measured

On 3 x AMD Radeon AI PRO R9700 (32 GB each; two on PCIe 5.0 x8, one on PCIe 5.0 x4), 256 GB DDR5,
tensor parallel across the three cards, the config below, no speculation:

| | Stock Radiance 2.9.0 | My build |
|---|---|---|
| Decode, one chat (one ~3,000-token answer) | not measured | 51.4 tok/s |
| Decode, 8 chats at once | not measured | 92.6 tok/s in total |
| Prefill, 17.8K-token prompt | 1,058 tok/s | 1,000 tok/s |
| Prefill, 62K-token prompt | 1,288 tok/s | 1,201 tok/s |

"My build" is Radiance 2.9.0 plus speed changes of mine that aren't upstream yet. Its output is
byte-identical to stock 2.9.0 on this file with this config (checked on six fixed prompts and on both long
prompts). Stock 2.9.0 loads the file as is.

Work in progress, not a release: with further unmerged changes, a different split (`148,148,88`) and an
expert-to-card map, my research build runs this file at 59.4 tok/s for one chat and 123.9 for 8 chats
(1M context). A different split or map changes the last bits of the output, as any split change does.

## Memory needed

- **About 176 GiB of pinned host memory** (`host-pool-mib: 180224`) plus three 32 GB GPUs. The routed
  experts that don't fit in VRAM stream from that pool; the Engram table stays on disk. On my 256 GB box
  about 45 GiB of RAM stayed free with it loaded.
- Less RAM or fewer GPUs: not tested with this config.

## Running

The config the numbers above come from (the paths are yours to fill in):

```yaml
server:
  host: 127.0.0.1
  port: 8080
  api-key-env: RADIANCE_API_KEY
cards: [0, 1, 2]
memory:
  gpu-headroom-mib: 96
models:
  deepseek-v4.1-flash-1017-iq3xxs:
    model: /path/to/deepseek-v4.1-flash-1017-iq3xxs.rad
    tp: 3
    expert-split: "140,140,104"   # ranks 0, 1, 2: put rank 2 on the card with the slowest PCIe link
    tp-wire: exact
    p2p: off
    max-num-seqs: 8
    max-model-len: 65536
    placement: expert_tiered
    host-pool-mib: 180224
    weights-disk-tier: true
    ngram-placement: disk
    kv-cache-dtype: fp8
    prefix-cache-mib: 2048
    num-speculative-tokens: 0
    max-num-batched-tokens: 8192
    checkpoint-interval: 8192
    expert-pin-top: 0.20
    chat-template-kwargs: {"enable_thinking": true}
```

Radiance 2.9.0 gives the ranks to the cards in the order the GPU runtime lists them. Ranks 0 and 1 stream
the most experts from host memory, so they want the widest links: I start it with `ROCR_VISIBLE_DEVICES=0,2,1`,
which puts my x4 card (second in PCI order) last.

My runs also set `expert-profile` (an expert-use profile recorded from code prompts), `expert-stats` and
`override-chat-template` from my own setup. The config without those lines has not been tested.

## Download and join

```bash
hf download naghs/DeepSeek-V4.1-Flash-1017-IQ3_XXS-rad --local-dir ds41-iq3xxs
cd ds41-iq3xxs
sha256sum -c SHA256SUMS
cat deepseek-v4.1-flash-1017-iq3xxs.rad.part-* > deepseek-v4.1-flash-1017-iq3xxs.rad
sha256sum -c deepseek-v4.1-flash-1017-iq3xxs.rad.sha256
```

Joining needs another ~346 GB of free disk; delete the parts afterwards.

## How it was made

`convert.sh` has the full command. In short, with `rad-convert` from my Radiance 2.9.0 build on
2026-12-13 (CPU only, 3 h 2 min):

- Source: the official release at revision `08c8657f02291e11b6f6b63e0e16014f8e748518`.
- Recipe: `deepseek41-iq3xxs.recipe` in this repo: the IQ2_XXS build's recipe with its 80 routed-expert rules
  for layers 0-39 (`gate_up` and `down`) changed from `iq2_xxs` to `iq3_xxs`, nothing else changed. The
  `.rad` carries the same rules (`rad-info --recipe` prints them).
- Importance matrix: Unsloth's `imatrix_unsloth.gguf_file` from
  [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF),
  with the fused `gate_up` entries added by Radiance's `imatrix_merge.py` (the same merged file as the
  IQ2_XXS build, made with Radiance 2.4.1's copy of the script).
- Engram tables: `engram_tables.py`'s output, reshaped to one row per Engram layer by
  `engram_tables_2d.py` (in this repo), which the converter wants.
  Radiance 2.9.0 ships `scripts/engram_tables.py`; I haven't checked that its output matches the tables in
  this file byte for byte.
- Vision skipped with `--set vision_config.patch_size=0`.
- I used my own build's `rad-convert`, not stock 2.9.0's; I haven't checked that stock 2.9.0's converter
  writes this file byte for byte.

## License

MIT, the same as the base model. See `LICENSE` (copied from the DeepSeek release).
