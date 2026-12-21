---
base_model: Qwen/Qwen3.8-Flash-Next
quantization: gptq
tags:
  - int3
  - w4a16
  - gptq
  - intel-arc
  - intel-xpu
  - battlemage
  - code
pipeline_tag: text-generation
---

# Qwen3.8-Flash-Next (int3 routed experts, int4 everything else, group 64)

A smaller quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) for two
Intel Arc Pro B70 (Battlemage) cards with the
[intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server) engine. The routed experts, most
of the model's weights, are 3-bit; everything else is
[urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ](https://huggingface.co/urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ),
byte for byte. At 3 bits all the weights take about 27 GB a card on two cards (`--parallel tp`), so at shorter
contexts every expert stays in VRAM and none is read from system RAM.

## Quantization

| Part | Form |
| --- | --- |
| Routed experts | int3, group 64 along the input, symmetric, f16 scales; GPTQ per expert matrix, each matrix's input rotated by a block-diagonal Hadamard-128 |
| Dense linears, shared experts | int4 g64, symmetric (Auto-Round, the int4 export's tensors) |
| Routers, hyper-connections, norms, embedding, `lm_head`, vision tower, the per-layer embedding (PLE) table | bf16, the source's tensors |
| MTP head | the int4 export's (its routed experts RTN int4 g64) |
| Calibration (experts) | 2.0M tokens: `nvidia/OpenCodeInstruct` (1.5M) and `NousResearch/hermes-function-calling-v1` (0.5M), 2,048-token rows |

The rotation: each expert matrix stores W' = W R for an orthonormal block-diagonal Hadamard R (blocks of 128 along
the input; gate/up input 2,560, down input 640), and the engine applies R to the activations, so W' (R x) = W x.
`quantization_config.json` records it (`expert_rotation`) beside the experts' `extra_config` entry at 3 bits.

## Quality

The next-token distributions against the bf16 original, computed in f32 over 6 contexts (prose and tool calls,
1,006 positions):

| Export | KL divergence, mean | KL divergence, median | Top-1 agreement |
| --- | ---: | ---: | ---: |
| int4 (W4A16 export) | 0.271 | 0.0021 | 87.4 % |
| this export (int3 experts) | 0.295 | 0.0044 | 88.1 % |

## Files

About 112 GB, only what the engine reads: the n-gram (PLE) table ships as int8 rows with per-row scales in
`ple-int8/`, without the original bf16 copy

## Running on two Intel Arc Pro B70

Needs intel-arc-inference-server 1.12.0 or newer: on 1.11.0 and older, MTP and DFlash 2 write wrong tokens on this
model.

```bash
hf download urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ
docker run --rm --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
    -v ~/.cache/huggingface:/root/.cache/huggingface -p 8000:8000 \
    urakozz/intel-arc-inference-server:1.12.0 urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ --parallel tp
```

The n-gram table is read from the drive by default (`--n-gram-location ssd`), so the model directory belongs on an
NVMe. Setup and flags: the [intel-arc-inference-server README](https://github.com/urakozz/intel-arc-inference-server)

## Provenance

- source: `Qwen/Qwen3.8-Flash-Next` at `812d96e10a0dd82b69d749e68693698cf6c36daa`; every tensor but the routed
  experts from `urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ` at `c58c7f630fe8c1668dea67f4cc7db55dc6d55471`
- tool: `tools/quantize/qwen4exp/gptq_experts.py` (`tools/quantize/quantize_qwen4exp.sh int3`) at
  `83b1ec795986e9dc8b022a4774e1713f0787d250`
- checked by `tools/quantize/qwen4exp/gptq_experts.py check`: every non-expert tensor bitwise the int4 export's, the
  int3 experts' packing and scales, `tools/quantize/qwen4exp/check.py`
