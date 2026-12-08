---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
language:
  - en
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: vllm
tags:
  - qwen3.8
  - flash-next
  - merlin
  - ple
  - per-layer-embedding
  - ngram-embedding
  - int6
  - host-ram
  - long-context
  - rtx-3090
  - ampere
  - sm86
---

<div align="center">
<p>
<a href="https://huggingface.co/Qwen/Qwen3.8-Flash-Next"><img src="https://img.shields.io/badge/base-Qwen3.8--Flash--Next-615ced" alt="Base model: Qwen3.8-Flash-Next"></a>
<a href="#the-checkpoint"><img src="https://img.shields.io/badge/quant-INT6_g32-3987e5" alt="Quant: INT6, groups of 32"></a>
<a href="#what-it-fits-on"><img src="https://img.shields.io/badge/works_with-Flash--Next_%C2%B7_Swift1.5-ffb000" alt="Works with Flash-Next and Swift1.5"></a>
<a href="https://github.com/halt95/merlin-engine"><img src="https://img.shields.io/badge/runs_on-Merlin_3.0.2.5-a78bfa" alt="Runs on Merlin 3.0.2.5"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-Qwen_Community_1.0-lightgrey" alt="Licence: Qwen Community 1.0"></a>
</p>
</div>

<img src="assets/hero.png" alt="Qwen3.8-Flash-Next-PLE-INT6-Merlin, runs on Merlin 3.0.2.5. 38.74 GiB host RAM, INT6 table on INT6, groups of 32; 47.68 GiB host RAM, FP8 table on in the checkpoint; ~9 GiB less host RAM per server on Flash-Next · Swift1.5; 1 pack for both models on not a model on its own." width="100%">

# Qwen3.8-Flash-Next-PLE-INT6-Merlin

An INT6 copy of the n-gram (PLE) table of [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), for the [Merlin engine](https://github.com/halt95/merlin-engine)'s `--ple int6`: 38.74 GiB of host RAM instead of 47.68 GiB, about 9 GiB less per server. **Not a model on its own:** Merlin lays it over the Flash-Next or Swift1.5 checkpoint you already have.

## Quick start

```bash
git clone --branch merlin-v3.0.2.5 --depth 1 https://github.com/halt95/merlin-engine.git && cd merlin-engine
./setup.sh --model flash-next --ple int6
```

Setup downloads and verifies the checkpoint and this pack, builds an overlay folder beside the checkpoint, and starts the server on `127.0.0.1:8000`. Use `--model swift1.5` for Swift1.5. FP8 stays the default; `--ple fp8` goes back to it.

## Performance

| N-gram table in host RAM | Flash-Next, Swift1.5 |
|---|---|
| FP8 (in the checkpoint) | 47.68 GiB |
| INT6 (this pack) | 38.74 GiB |

Only host RAM changes: the KV pool, sessions and GPU profiles are the same as with FP8. Quality checks passed on Flash-Next and Swift1.5 ([changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.5/docs/CHANGELOG.md)).

## What it fits on

| Checkpoint | With this pack |
|---|---|
| [Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) | Supported |
| [Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) | Supported |
| [Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin) | Refused; serve with `--ple fp8` |

Hardware: as the checkpoint ([hardware matrix](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.5/docs/merlin/hardware-matrix.md)).

## The checkpoint

| Part | Format |
|---|---|
| N-gram table (128 shards of 2,500,012 × 160), 8 files | INT6, symmetric, groups of 32, one FP16 scale per group |
| Everything else: experts, attention, MTP layer, vision, tokenizer, KV scales | Not in this pack: taken unchanged from your FP8 checkpoint |

## Requirements

- **Host RAM:** 38.74 GiB for the table instead of 47.68 GiB. The Flash-Next floor with INT6 is about 60 GiB (an estimate, not boot-tested); 96 GiB is the reference.
- **Disk:** about 41.6 GB for the pack, on top of the FP8 checkpoint, which stays in place.
- **Engine:** Merlin 3.0.1 or later; stock vLLM does not read it.

## Links

[Merlin engine](https://github.com/halt95/merlin-engine) · [Changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.5/docs/CHANGELOG.md) · [Flash-Next](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) · [Swift1.5](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) · [Base model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Licence](LICENSE) (Qwen Community 1.0)
