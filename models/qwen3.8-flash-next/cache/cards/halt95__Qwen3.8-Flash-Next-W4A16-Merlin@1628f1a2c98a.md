---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
language:
  - en
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
tags:
  - qwen3.8
  - flash-next
  - merlin
  - w4a16
  - autoround
  - mtp
  - speculative-decoding
  - fp8-kv
  - long-context
  - vision
  - rtx-3090
  - ampere
  - sm86
---

<div align="center">
<p>
<a href="https://huggingface.co/Qwen/Qwen3.8-Flash-Next"><img src="https://img.shields.io/badge/base-Qwen3.8--Flash--Next-615ced" alt="Base model: Qwen3.8-Flash-Next"></a>
<a href="#the-checkpoint"><img src="https://img.shields.io/badge/quant-W4A16-3987e5" alt="Quant: W4A16"></a>
<a href="#what-it-fits-on"><img src="https://img.shields.io/badge/context-262K-ffb000" alt="Context: 262K"></a>
<a href="https://github.com/halt95/merlin-engine"><img src="https://img.shields.io/badge/runs_on-Merlin_3.0.3.4-a78bfa" alt="Runs on Merlin 3.0.3.4"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-Qwen_Community_1.0-lightgrey" alt="Licence: Qwen Community 1.0"></a>
</p>
</div>

<img src="assets/hero.png" alt="Qwen3.8-Flash-Next-W4A16-Merlin, runs on Merlin 3.0.3.4. 197 / 177 tok/s, one stream on 4× RTX 3090; 712 tok/s, 8 agents on 4× RTX 3090; 8,646 tok/s prefill, 100K prompt on 4× RTX 3090; 980K KV pool tokens on 4× RTX 3090." width="100%">

# Qwen3.8-Flash-Next-W4A16-Merlin

Qwen3.8-Flash-Next (125B mixture-of-experts, 6B active per token, with vision) with INT4 experts: 115 GiB, the full 262,144-token context on four 24 GB GPUs, served by the [Merlin engine](https://github.com/halt95/merlin-engine).

## Quick start

```bash
git clone --branch merlin-v3.0.3.4 --depth 1 https://github.com/halt95/merlin-engine.git && cd merlin-engine
./setup.sh --model flash-next
```

Setup checks the machine, downloads and verifies this checkpoint, and starts an OpenAI-compatible server on `127.0.0.1:8000`.

## Performance

| GPUs | Decode, one stream (4K / 262K) | 8 at once | Prefill (100K prompt) | Max context |
|---|---|---|---|---|
| 4× RTX 3090 | 197 / 177 tok/s | 712 tok/s | 8,646 tok/s | 262K |

Thinking on, medium effort. 8 at once is the summed decode of eight concurrent requests (eight 16K conversations). Decode figures at 262K shown here before were read too high, on Flash-Next by about 14 %, and don't compare with these. [Bench card](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.4/benchmarks/2026-12-30/Flash-Next-BENCH-CARD.md).

## What it fits on

| GPUs | Context | Status |
|---|---|---|
| 4× RTX 3090 (24 GB) | 262K, 980,346-token KV pool, three sessions at once | Tested |
| 4× RTX 4090 (24 GB) | 262K | Untested on 3.0.3.4 |

Other cards: [hardware matrix](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.4/docs/merlin/hardware-matrix.md).

## The checkpoint

| Part | Format |
|---|---|
| Routed experts (512 per layer, 123B params) | INT4 g128 ([Intel AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)) |
| MTP layer routed experts | INT4 g128 |
| Gated DeltaNet QKV/Z and output projections (36 of 48 layers) | INT8 per channel |
| N-gram embedding table (51B params) | FP8, in host RAM when serving ([RadixArk](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)) |
| Full-attention (QSA) layers, shared experts, routers, embeddings, lm_head (also the draft head), norms, vision tower, other MTP layers | BF16 |
| KV cache | FP8 |

## Requirements

- **Host RAM:** 96 GiB (the n-gram table stays in host RAM).
- **Disk:** about 115 GiB, plus the engine and caches.

## Links

[Merlin engine](https://github.com/halt95/merlin-engine) · [Bench card](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.4/benchmarks/2026-12-30/Flash-Next-BENCH-CARD.md) · [Changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.4/docs/CHANGELOG.md) · [Base model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Licence](LICENSE) (Qwen Community 1.0)
