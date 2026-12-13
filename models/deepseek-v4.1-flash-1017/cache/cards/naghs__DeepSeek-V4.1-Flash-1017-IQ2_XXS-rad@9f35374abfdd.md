---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- deepseek
- radiance
- rad
- iq2_xxs
- quantized
- text-generation
---

# DeepSeek-V4.1-Flash-1017 IQ2_XXS (.rad for Radiance)

A 2-bit, text-only [Radiance](https://codeberg.org/StillDeadcode/radiance) `.rad` of
[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017),
converted from the official release. It's the build I serve every day on 3 x 32 GB GPUs with 256 GB of
system RAM (numbers below).

> **Quality has not been measured.** The routed experts are `iq2_xxs` (about 2.06 bits a weight),
> quantized from DeepSeek's shipped MXFP4 with an importance matrix. No perplexity or benchmark
> comparison of this file against the release exists.

## What's inside

| Part | Type |
|---|---|
| Routed experts, layers 0-39 | `iq2_xxs`, from the release's MXFP4, with an importance matrix (below) |
| DSpark drafter experts (blocks 40-42) | `iq4_nl` |
| Attention | `q6_K` or `q5_K` by layer, as in Radiance's `deepseek41-ud-iq1s` recipe |
| Shared experts | `q6_K` or `q8_0` by layer, as in the same recipe |
| `engram_kv`, `token_embd`, `output` | `q6_K` |
| Engram table (`per_layer_token_embd`) | `iq4_nl` |
| Norms, routers, compressors, drafter linears | f32 or bf16 (not quantized) |
| Vision tower | **not included** (text only) |
| DSpark drafter | included; I don't use it (speculation was slower on my setup) |

- File size: 277,623,079,168 bytes (258.56 GiB), split into 6 parts below 50 GB for upload.

## Measured

On 3 x AMD Radeon AI PRO R9700 (32 GB each; two on PCIe 5.0 x8, one on PCIe 5.0 x4), 256 GB DDR5,
tensor parallel across the three cards, config below, no speculation:

| | Speed |
|---|---|
| Decode, one chat (one ~3,000-token answer) | 72.6 tok/s |
| Decode, 8 chats at once (~22,500 tokens in all) | 181.6 tok/s in total |
| Prefill, 17.8K-token prompt | 2,047 tok/s |
| Prefill, 62K-token prompt | 1,943 tok/s |

These are from my own Radiance build: 2.9.0 plus speed changes of mine that aren't upstream yet. Its
output is byte-identical to stock Radiance 2.9.0 on the same config (checked on six fixed prompts and on
both long prompts, top-5 logprobs included). Stock 2.9.0 loads this file as is; on an earlier split
(`156,156,72`) it ran 63.6 tok/s for one chat and 155.9 for 8 chats, where my build ran 69.6 and 170.6.
A 196K-token prompt was answered correctly with `max-model-len: 1048576`.

## Memory needed

- **About 104 GiB of pinned host memory** (`host-pool-mib: 106496`) plus three 32 GB GPUs. The routed
  experts that don't fit in VRAM stream from that pool; the Engram table stays on disk.
- Less RAM or fewer GPUs: not tested with this config.

## Running

My config (the paths are yours to fill in):

```yaml
server:
  host: 127.0.0.1
  port: 8080
  api-key-env: RADIANCE_API_KEY
cards: [0, 1, 2]
memory:
  gpu-headroom-mib: 96
models:
  deepseek-v4.1-flash-1017-iq2xxs:
    model: /path/to/deepseek-v4.1-flash-1017-iq2xxs.rad
    tp: 3
    expert-split: "140,140,104"   # ranks 0, 1, 2: put rank 2 on the card with the slowest PCIe link
    tp-wire: exact
    p2p: off
    max-num-seqs: 8
    max-model-len: 1048576
    placement: expert_tiered
    host-pool-mib: 106496
    weights-disk-tier: true
    ngram-placement: disk
    kv-cache-dtype: fp8
    prefix-cache-mib: 2048
    num-speculative-tokens: 0
    max-num-batched-tokens: 12288
    checkpoint-interval: 6144
    prefill-span: 2
    prefill-span-min: 0
    expert-pin-top: 0.20
    chat-template-kwargs: {"enable_thinking": true}
```

Radiance 2.9.0 gives the ranks to the cards in the order the GPU runtime lists them. Ranks 0 and 1 stream
experts from host memory, so they want the widest links: I start it with `ROCR_VISIBLE_DEVICES=0,2,1`,
which puts my x4 card (second in PCI order) last.

My runs also set `expert-profile` (an expert-use profile recorded from code prompts), `expert-stats` and
`override-chat-template` from my own setup. The config without those lines has not been tested.

## Download and join

```bash
hf download naghs/DeepSeek-V4.1-Flash-1017-IQ2_XXS-rad --local-dir ds41-iq2xxs
cd ds41-iq2xxs
sha256sum -c SHA256SUMS
cat deepseek-v4.1-flash-1017-iq2xxs.rad.part-* > deepseek-v4.1-flash-1017-iq2xxs.rad
sha256sum -c deepseek-v4.1-flash-1017-iq2xxs.rad.sha256
```

Joining needs another ~278 GB of free disk; delete the parts afterwards.

## How it was made

`convert.sh` has the full command. In short, with Radiance 2.4.1's `rad-convert` on 2026-12-03 (CPU only,
3 h 10 min):

- Source: the official release at revision `08c8657f02291e11b6f6b63e0e16014f8e748518`.
- Recipe: `deepseek41-iq2xxs.recipe` in this repo: Radiance 2.4.1's `deepseek41-ud-iq1s.recipe` with
  every routed-expert `iq1_s` rule changed to `iq2_xxs`, and the DSpark drafter experts at `iq4_nl`.
  The `.rad` carries the same rules (`rad-info --recipe` prints them).
- Importance matrix: Unsloth's `imatrix_unsloth.gguf_file` from
  [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF),
  with the fused `gate_up` entries added by Radiance's `imatrix_merge.py`.
- Engram tables: `engram_tables.py`'s output, reshaped to one row per Engram layer by
  `engram_tables_2d.py` (in this repo), which the converter wants. Radiance 2.9.0 ships
  `scripts/engram_tables.py`; I haven't checked that its output matches the tables in this file byte
  for byte.
- Vision skipped with `--set vision_config.patch_size=0`.

## License

MIT, the same as the base model. See `LICENSE` (copied from the DeepSeek release).
