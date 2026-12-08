---
license: apache-2.0
license_link: LICENSE
language:
  - en
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
tags:
  - qwen3.8
  - merlin
  - w4a16
  - awq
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
<a href="https://huggingface.co/Qwen/Qwen3.8-27B"><img src="https://img.shields.io/badge/base-Qwen3.8--27B-615ced" alt="Base model: Qwen3.8-27B"></a>
<a href="#the-checkpoint"><img src="https://img.shields.io/badge/quant-W4A16-3987e5" alt="Quant: W4A16"></a>
<a href="#what-it-fits-on"><img src="https://img.shields.io/badge/context-262K-ffb000" alt="Context: 262K"></a>
<a href="https://github.com/halt95/merlin-engine"><img src="https://img.shields.io/badge/runs_on-Merlin_3.0.2.5-a78bfa" alt="Runs on Merlin 3.0.2.5"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache_2.0-lightgrey" alt="Licence: Apache-2.0"></a>
</p>
</div>

<img src="assets/hero.png" alt="Qwen3.8-27B-W4A16-Merlin, runs on Merlin 3.0.2.5. 316 / 267 tok/s, one stream on 4× RTX 3090; 1,012 tok/s, 8 at once on 4× RTX 3090; 3,023 tok/s prefill, 100K prompt on 4× RTX 3090; 262K max context on 1× / 2× / 4× RTX 3090." width="100%">

# Qwen3.8-27B-W4A16-Merlin

Qwen3.8-27B (dense, with vision) in INT4: 16 GiB instead of 52 GiB, the full 262,144-token context on one, two or four 24 GB GPUs, served by the [Merlin engine](https://github.com/halt95/merlin-engine).

## Quick start

```bash
git clone --branch merlin-v3.0.2.5 --depth 1 https://github.com/halt95/merlin-engine.git && cd merlin-engine
./setup.sh --model 27b
```

Setup checks the machine, downloads and verifies this checkpoint, and starts an OpenAI-compatible server on `127.0.0.1:8100`.

## Performance

| GPUs | Decode, one stream (4K / 262K) | 8 at once | Prefill (100K prompt) | Max context |
|---|---|---|---|---|
| 4× RTX 3090 | 316 / 267 tok/s | 1,012 tok/s | 3,023 tok/s | 262K |
| 2× RTX 3090 | 248 / 160 tok/s | 740 tok/s | 1,687 tok/s | 262K |
| 1× RTX 3090 | 131 / 75 tok/s | not run | 891 tok/s | 262K |

Thinking on, medium effort. 8 at once is the summed decode of eight concurrent requests (eight 16K conversations). [Bench card](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.5/models/qwen38-27b/benchmarks/2026-11-21/BENCH-CARD.md).

## What it fits on

| GPUs | Context | Status |
|---|---|---|
| 4× RTX 3090 (24 GB) | 262K, seven sessions at once | Tested |
| 2× RTX 3090 (24 GB) | 262K, three sessions at once | Tested |
| 1× RTX 3090 (24 GB) | 262K, one session; 4 MP images | Tested |
| 2× / 4× RTX 4090 (24 GB) | 262K | In testing |

Other cards: [hardware matrix](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.5/docs/merlin/hardware-matrix.md).

## The checkpoint

| Part | Format |
|---|---|
| Feed-forward (64 layers), full attention (16 layers), Gated DeltaNet QKV/Z and output projections (48 layers) | INT4 g128, asymmetric (AWQ) |
| `lm_head` (also the draft head: the MTP layer has no head of its own) | INT4 g128, asymmetric (GPTQ) |
| MTP layer (projections, attention, feed-forward) | INT4 g128, asymmetric |
| Embeddings, DeltaNet a/b, conv, norms, vision tower | BF16 |
| KV cache | FP8 E4M3, static per-layer scales |

## Requirements

- **Host RAM:** not measured.
- **Disk:** about 16 GiB, plus the engine and caches.
- The tested two- and four-card rows use P2P.

## Links

[Merlin engine](https://github.com/halt95/merlin-engine) · [Bench card](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.5/models/qwen38-27b/benchmarks/2026-11-21/BENCH-CARD.md) · [Changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.2.5/docs/CHANGELOG.md) · [Base model](https://huggingface.co/Qwen/Qwen3.8-27B) · [Licence](LICENSE) (Apache-2.0)
