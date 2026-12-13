---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- deepseek
- radiance
- rad
- iq4_nl
- quantized
- text-generation
---

# DeepSeek-V4.1-Flash-1017 IQ4_NL (.rad for Radiance 2.9)

A 4-bit, text-only [Radiance](https://codeberg.org/StillDeadcode/radiance) `.rad` of
[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
It runs on **unmodified Radiance 2.9.0**: tested on 3 x 32 GB GPUs with 256 GB of system RAM (numbers below).

> **Quality has not been measured.** The routed experts are re-quantized from DeepSeek's shipped MXFP4
> to `iq4_nl`, so they are close to the release but not identical to it. No perplexity or benchmark
> comparison against the release exists yet.

## Why this build exists

DeepSeek ships the routed experts in MXFP4 and the rest in block FP8. Radiance 2.9.0's `deepseek41`
architecture refuses MXFP4 expert weights, so a `.rad` that keeps the shipped experts as they are does not
load on a stock Radiance release (the native-MXFP4 `.rad` at
[aselzer/DeepSeek-V4.1-Flash-1017-radiance](https://huggingface.co/aselzer/DeepSeek-V4.1-Flash-1017-radiance)
targets the BatchSeek fork). This build re-encodes those weights into types the stock kernels serve:
`iq4_nl` experts and `q8_0` dense weights.

## What's inside

| Part | Type |
|---|---|
| Routed experts (all layers, plus DSpark drafter blocks 40-42) | `iq4_nl`, from the release's MXFP4, with an importance matrix (below) |
| Attention, shared experts, `engram_kv`, `token_embd`, `output` | `q8_0` |
| Engram table (`per_layer_token_embd`) | `iq4_nl` |
| Norms, routers, indexer, drafter bf16 linears | kept as in the release (f32 / bf16) |
| Vision tower | **not included** (text only) |
| DSpark drafter | included; not used in the measurements below |

- File size: 434,652,840,192 bytes (434.65 GB), split into 9 parts below 50 GB for upload.
- Conversion error against the release weights (mean relative error per weight, from `rad-convert`):
  routed experts about 7.3e-2, `q8_0` weights about 5.5e-3. The experts go MXFP4 to `iq4_nl`: a
  re-quantization of an already 4-bit source, not a lossless copy.

## Measured

Setup: Radiance 2.9.0 built from source, no changes. 3 x AMD Radeon AI PRO R9700 (32 GB each), two on
PCIe 5.0 x8 and one on PCIe 4.0 x4 through the chipset, peer-to-peer off. 256 GB DDR5-5600, nothing else
running. The config below, tensor parallel 3. Two separate loads, requests sent one at a time.

| Decode | Load 1 | Load 2 |
|---|---|---|
| One chat | 29.03 tok/s | 29.15 tok/s |
| 8 chats (total) | 46.2 tok/s | 46.19 tok/s |

- Prefill (one load): 395.6 tok/s on a 17.8K-token prompt, 406.0 tok/s on a 62K-token prompt.
- Both loads gave byte-identical outputs on the same prompts (greedy decoding).
- From start to serving: 64 to 95 s.
- Decode is bound by expert misses over PCIe: each of the two attention cards keeps about 1,350 of its
  7,040 expert-layers in VRAM, and about 20 missed experts a token come from system RAM. Prefill is
  bound by RAM: the 103 GiB Engram table stays on disk (`ngram-placement: disk`) with under 9 GiB of RAM
  left to cache it.
- Tested at a 64K context (`max-model-len: 65536`). Longer contexts need more KV memory; not tested.

## Memory needed

- **About 226.5 GiB of pinned host memory** (`host-pool-mib: 231929`) plus three 32 GB GPUs. On a
  256 GB machine that means stopping everything else that holds RAM.
- Every routed expert must be in VRAM or the pinned host pool; the Engram table can stay on disk.
- Less RAM or fewer GPUs: not tested.

## Running

The tested config (the paths are yours to fill in):

```yaml
server:
  host: 127.0.0.1
  port: 8080
  api-key-env: RADIANCE_API_KEY
cards: [0, 1, 2]
memory:
  gpu-headroom-mib: 96
models:
  deepseek-v4.1-flash-1017-iq4nl:
    model: /path/to/deepseek-v4.1-flash-1017-iq4nl.rad
    tp: 3
    expert-split: "176,176,32"   # the third card (on the x4 link) holds fewer experts, all in its VRAM
    tp-wire: exact
    p2p: off
    max-num-seqs: 8
    max-model-len: 65536
    placement: expert_tiered
    host-pool-mib: 231929
    weights-disk-tier: true
    ngram-placement: disk
    kv-cache-dtype: fp8
    prefix-cache-mib: 2048
    num-speculative-tokens: 0
    max-num-batched-tokens: 8192
    checkpoint-interval: 8192
    expert-pin-top: 0.05
    chat-template-kwargs: {"enable_thinking": true}
```

Our runs also set `expert-profile` (an expert-use profile recorded from code prompts) and
`override-chat-template` from our own setup. The config without those two lines has not been tested.

## Download and join

```bash
hf download naghs/DeepSeek-V4.1-Flash-1017-IQ4_NL-rad --local-dir ds41-iq4nl
cd ds41-iq4nl
sha256sum -c SHA256SUMS
cat deepseek-v4.1-flash-1017-iq4nl.rad.part-* > deepseek-v4.1-flash-1017-iq4nl.rad
sha256sum -c deepseek-v4.1-flash-1017-iq4nl.rad.sha256
```

Joining needs another ~435 GB of free disk; delete the parts afterwards.

## How it was made

`convert.sh` has the full command. In short, with Radiance 2.9.0's `rad-convert` (CPU only, 2 h 24 min):

- Source: the official release at revision `08c8657f02291e11b6f6b63e0e16014f8e748518`.
- Recipe: `deepseek41-iq4nl.recipe` in this repo, derived from Radiance's `deepseek41-ud-iq1s.recipe`.
- Importance matrix: Unsloth's `imatrix_unsloth.gguf_file` from
  [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF),
  with the fused `gate_up` entries added by Radiance's `scripts/imatrix_merge.py`.
- Engram tables: Radiance 2.9.0's `scripts/engram_tables.py` writes them flat, and its converter wants
  one row per Engram layer, so `engram_tables_2d.py` (in this repo) reshapes the header before converting.
- Vision skipped with `--set vision_config.patch_size=0`.

## License

MIT, the same as the base model. See `LICENSE` (copied from the DeepSeek release).
