---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
pipeline_tag: text-generation
language:
  - en
tags:
  - tileward
  - compression
  - quantized
  - moe
model-index:
  - name: Tileward-GLM-5.3-Flash
    results:
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: "DeepSWE v1.1 (113 tasks)"
          type: datacurve/deep-swe
        metrics:
          - type: resolved
            value: 64.6
            name: "tasks solved % (Z.ai reports 63.4 for the original from its own run; not side by side)"
            verified: false
        source:
          name: "Tileward research R-012"
          url: https://tileward.com/research/a-smaller-coding-agent/
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: "Next-word agreement with the 16-bit original (Tileward test)"
          type: tileward-next-word-agreement
        metrics:
          - type: agreement
            value: 88.8
            name: "same next word as the original %"
            verified: false
        source:
          name: "tileward.com/evals"
          url: https://tileward.com/evals/
---

# Tileward-GLM-5.3-Flash

[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), compressed by
[Tileward](https://tileward.com) to 68% smaller (3.1x) than the original and 38% smaller (1.6x)
than Z.ai's own FP8 release, in line with the original on DeepSWE.

![Weights on disk for GLM-5.3-Flash in 16 bits, Z.ai's FP8 release and Tileward GLM-5.3-Flash](results.png)

| | Size | DeepSWE v1.1 (113 tasks) |
|---|---|---|
| GLM-5.3-Flash (original) | 642.65 GB | 63.4% (Z.ai's report) |
| GLM-5.3-Flash FP8 (Z.ai's release) | 328.3 GB | – |
| **Tileward-GLM-5.3-Flash** | **204.45 GB** | **64.6%** |

| | Tileward-GLM-5.3-Flash |
|---|---|
| Next-word agreement with the 16-bit original | 88.8% |
| Cards it runs on, with every weight on the cards | 2 |

## Research

- [We shrank GLM-5.3-Flash by 68%, in line with the original on DeepSWE](https://tileward.com/research/a-smaller-coding-agent/)
- [How each figure was measured, on tileward.com/evals](https://tileward.com/evals/#compressed-model-glm)
- [All of Tileward's research](https://tileward.com/research/)

## Try it

- **[app.tileward.com](https://app.tileward.com/?join=explore)**: create an account and an API
  key. Every account starts with $25 of credit and needs no card. The API is OpenAI-compatible
  at `https://api.tileward.com/v1`.

## Availability

Weights are not published here. This model is available on request:
[book 30 minutes with an engineer](https://calendar.app.google/hg2DzFTxKJgwFWm19).

Base model: [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by
Z.ai, MIT.
