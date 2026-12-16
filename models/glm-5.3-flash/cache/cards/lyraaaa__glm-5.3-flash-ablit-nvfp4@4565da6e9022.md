---
license: mit
base_model: zai-org/GLM-5.3-Flash
tags:
  - glm
  - abliterated
  - nvfp4
  - modelopt
  - vllm
library_name: vllm
---

# glm-5.3-flash-ablit-nvfp4

An abliterated GLM-5.3-Flash (refusal direction removed), quantized for NVIDIA Blackwell (tested on 4x GB10 / DGX Spark-class boxes).

Mixed precision, ModelOpt `MIXED_PRECISION` format:

| part | precision |
|---|---|
| routed experts, layers 3-44 | NVFP4 weight-only (W4A16, group 16) |
| gate/up global scale per expert | tied (one shared scalar for w1/w3) |
| dense layers 0-2, shared experts, MLA q_b and output projections | FP8 per-block, weight-only (group 128) |
| MTP layer 45 experts | FP8 per-block (kept, so MTP speculative decoding works) |
| KDA projections and lm_head | FP8 per output channel |
| MLA q_a and kv_a projections | original block FP8 with inverse scales |
| embeddings, router, norms | unchanged |

About 190 GB (177 GiB) on disk.

## How it was made

- Layerwise GPTQ on the routed experts (damping 0.1, Hessians weighted by router probability squared, per-group scale search).
- Calibration: ~550 web documents plus ~450 of the model's own reasoning rollouts (synthetic prompts, competition math, Codeforces, LeetCode hard), rendered through the chat template.
- We tied the gate and up projections to one global scale per expert during quantization. Our fused w1/w3 kernel used a single scale for both, so we optimized for that constraint up front.
- MTP layer kept and quantized, not dropped.

## Quality (vs the FP8 source)

Teacher-forced on 70 held-out documents (59k tokens: AIME, HMMT, Codeforces/LeetCode test solutions, web text) and 8 held-out reasoning rollouts (16k tokens):

| | FP8 vs FP8 (rerun noise floor) | FP8 vs this NVFP4 |
|---|---|---|
| perplexity, held-out docs | 5.567 / 5.532 | 5.567 / 5.637 (+1.2%) |
| top-1 agreement, held-out docs | 0.983 | 0.927 |
| approx. KL (top-k), held-out docs | 0.014 | 0.044 |
| perplexity, reasoning rollouts | | 4.573 / 4.617 (+1.0%) |
| top-1 agreement, rollouts | | 0.893 |

## Speed

4x GB10, TP2 x PP2 over a 200G RoCE ring, MTP 1 draft token, eager prefill and `FULL_DECODE_ONLY` CUDA graphs:

- single stream decode: ~22 tok/s
- prefill: ~1,350 tok/s (14k-token prompt)
- aggregate: ~40 tok/s at 4 concurrent, ~45-48 tok/s at 8 concurrent
- context: served at 1M tokens

## What sped up inference on our four GB10s

We benchmarked a customized vLLM 0.32 setup. These are observations from that build and network topology. We haven't tested which changes a current stock build would need.

### Profile attention after quantizing the experts

In an eight-layer profile, BF16 matrix-vector multiplies took 62% of CUDA time. The MoE kernels took only 12%. We kept the MLA query expansion and output projections in block FP8 and used per-channel FP8 for KDA because the fused projection shards didn't all align to 128-element blocks. We also made sure the runtime picked up the quantization settings for the **fused** projection name, `in_proj_qkvbfg_a`. With four pipeline stages, the attention changes alone took single-stream decode from 8.5 to 11 tokens/s.

### Map the parallel groups onto the physical links

On our four-node ring, we paired nodes 1-2 and 4-3 for tensor parallelism and used links 1-4 and 2-3 between pipeline stages. We pinned Ray rank order so every pair communicated over a direct link. A custom NCCL transport selected the RoCE interface per peer. Adding receiver credits cut two-rank p90 latency from 540 to 45 microseconds with little change to the median.

### Align prefill chunks with the hybrid cache

Our KDA cache block was 4,352 tokens. With speculative decoding and 2,048-token prefill chunks, we saw zero prefix-cache hits. Setting `--max-num-batched-tokens 8704` (two blocks) gave a 42.7% hit rate and cut follow-up latency from 15.7 to 6.2 seconds. One block gave us the same cached prefix and slower cold prefill. Check the block size on your setup before copying that value.

### Tune speculation at the temperature you actually use

Two MTP draft tokens reached 28-32 tokens/s at temperature 0, but at 0.7 the second draft token was accepted only 35% of the time and throughput fell to 15.6 tokens/s. We kept one draft token for interactive use. With TP2 x PP2, FP8 attention, RoCE and one draft token, we measured 21-24 tokens/s on a single stream.

## Notes

This model has had its refusal behavior removed. It will follow instructions that the original model would refuse. You are responsible for how you use it.
