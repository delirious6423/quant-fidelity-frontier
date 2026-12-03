---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
library_name: mlx
pipeline_tag: image-text-to-text
tags:
  - mlx
---

# GLM-5.3-Flash MLX 164.8 GB, distilled

[zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) in MLX affine format, mixed 3/4/6/8-bit. After GPTQ, the
per-group scales and biases were distilled against the teacher; the integer codes are unchanged. 

Size: 59 shards, 164,787,937,872 bytes (153.5 GiB). The MTP layer (45) is not included, see xikron/GLM-5.3-Flash-MTP-TVD-MLX for the heads aligned with this checkpoint.

## Widths

| Modules | Layers | Bits | Group size |
|---|---|---:|---:|
| Routed experts `gate_proj`, `up_proj` | 3-14 | 3 | 64 |
| Routed experts `gate_proj`, `up_proj` | 15-44 | 4 | 128 |
| Routed experts `down_proj` | 3-44 | 4 | 128 |
| Shared expert `gate_proj`, `up_proj`, `down_proj` | 3-44 | 6 | 64 |
| Dense MLP `gate_proj`, `up_proj`, `down_proj` | 0-2 | 6 | 64 |
| Linear attention (KDA) `q_proj`, `k_proj`, `v_proj`, `b_proj`, `g_a_proj`, `g_b_proj`, `forget_gate.f_a_proj`, `forget_gate.f_b_proj` | the other 34 layers | 6 | 64 |
| Sparse attention `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `embed_q`, `unembed_out` | 3, 7, 11, ..., 43 (11 layers) | 6 | 64 |
| Indexer `wq_b`, `wk`, `weights_proj` | 3, 7, 11, ..., 43 | 8 | 64 |
| `o_proj` | 0-44 | 6 | 64 |
| `embed_tokens`, `lm_head` | | 6 | 64 |
| Router, mHC `fn`, norms, `conv1d`, indexer `k_norm` and `index_kpool_compress_*`, vision tower | all | bf16 | |
| `A_log`, `dt_bias`, mHC `base` and `scale`, `e_score_correction_bias` | all | fp32 | |

`embed_q` and `unembed_out` are the key and value halves of `kv_b_proj`, split per head.

## Build

1. GPTQ from the bf16 weights ([RedHatAI/GLM-5.3-Flash-BF16](https://huggingface.co/RedHatAI/GLM-5.3-Flash-BF16))
2. Distillation with the integer codes frozen. The scales and biases of 635 modules (all but the 33 8-bit indexer
   modules) were trained in fp32 to minimize KL(teacher ‖ student) over the full vocabulary: learning rate 1e-6,
   120 steps of 131,072 tokens, drawn from 34.4M tokens of teacher generations (chat, code and tool use, Chinese,
   math, prose, document QA, spreadsheets, multi-hop QA)
3. Export with bf16 scales and biases
   
## Divergence from the teacher

KL(teacher ‖ build) and NLL per token on 703 teacher generations (1,061,864 scored tokens)

| File | Size | KL, all | Chat and tools | Chinese | Math | NLL |
|---|---|---:|---:|---:|---:|---:|
| 164.8 GB, distilled (this model) | 164.8 GB | 0.0212 | 0.0244 | 0.0251 | 0.0113 | 0.3347 |
| 164.8 GB, before distillation | 164.8 GB | 0.0224 | 0.0257 | 0.0265 | 0.0120 | 0.3354 |
| 170.2 GB, distilled | 170.2 GB | **0.0188** | **0.0215** | **0.0222** | **0.0104** | **0.3322** |
| 170.2 GB, before distillation | 170.2 GB | 0.0196 | 0.0225 | 0.0231 | 0.0110 | 0.3326 |
| mlx-community/GLM-5.3-Flash-4bit | 204.0 GB | 0.0254 | 0.0287 | 0.0290 | 0.0158 | 0.3382 |

Perplexity on the same tokens

| build | size | perplexity | ΔNLL/token vs 8-bit |
|---|---|---:|---:|
| [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (FP8, reference) | 328.3 GB | 1.3767 | 0 |
| [mlx-community/GLM-5.3-Flash-4bit](https://huggingface.co/mlx-community/GLM-5.3-Flash-4bit) | 204.0 GB | 1.4025 | +0.0185 |
| 170.2 GB, before distillation | 170.2 GB | 1.3945 | +0.0129 |
| 170.2 GB, distilled | 170.2 GB | **1.3940** | **+0.0124** |
| 164.8 GB, before distillation | 164.8 GB | 1.3985 | +0.0157 |
| 164.8 GB, distilled (this model) | 164.8 GB | 1.3975 | +0.0150 |

## Benchmarks

Each MLX build was dequantized to bf16 and served with SGLang on 4 GPUs; the FP8 model ran with the same flags.
Sampled runs use the generation config (temperature 1.0, top-p 0.95)

| Set | FP8 model | mlx-community 4-bit, 204.0 GB | 170.2 GB, distilled | 164.8 GB, distilled (this model) | 164.8 GB, before distillation |
|---|---|---|---|---|---|
| GSM8K test, greedy (1,319) | 97.50% | 97.65% (+0.15, -0.36 to +0.67) | 97.65% (+0.15, -0.32 to +0.62) | 97.57% (+0.08, -0.46 to +0.61) | **97.88%** (+0.38, -0.07 to +0.82) |
| GSM8K-Platinum, greedy (1,209) | 99.50% | 99.42% | **99.59%** (+0.08, -0.08 to +0.24) | 99.42% (-0.08, -0.36 to +0.20) | 99.50% (0.00, -0.23 to +0.23) |
| MATH-500, greedy (500) | 91.80% | **92.20%** (+0.40, -1.07 to +1.87) | **92.20%** (+0.40, -1.44 to +2.24) | **92.20%** (+0.40, -1.35 to +2.15) | **92.20%** (+0.40, -1.17 to +1.97) |
| MATH-500, sampled (500 x 3) | 92.07% | 91.80% (-0.27, -1.28 to +0.75) | 92.40% (+0.33, -0.72 to +1.39) | 92.27% (+0.20, -1.02 to +1.42) | **92.93%** (+0.87, -0.05 to +1.78) |
| Qasper test, answer F1 (1,432) | **24.84** | 22.77 (-2.08, -2.96 to -1.19) | 23.05 (-1.79, -2.76 to -0.87) | 23.36 (-1.48, -2.39 to -0.59) | 22.77 (-2.07, -2.97 to -1.22) |
| GPQA Diamond (198 x 5) | **85.66%** | 84.65% (-1.01, -3.09 to +1.07) | 84.55% (-1.11, -2.65 to +0.43) | 85.35% (-0.30, -1.97 to +1.37) | 85.56% (-0.10, -1.84 to +1.64) |
| tool-eval-bench 3.1.0, mean score (104 scenarios x 5) | **92.0** | 91.8 (-0.0, -1.9 to +2.0) | 91.2 (-0.7, -1.8 to +0.5) | **92.0** (-0.1, -2.0 to +1.7) | 90.4 (-1.4, -3.7 to +0.6) |
| AutomationBench 1.0.6, single-rollout pass (240 public tasks x 5) | **50.8%** | 49.9% (-0.8, -3.3 to +1.6) | 49.9% (-0.8, -3.5 to +1.8) | 48.8% (-1.9, -4.5 to +0.7) | 49.5% (-1.3, -3.8 to +1.2) |
| AutomationBench 1.0.6, solved in at least 1 of 5 rollouts | 66.7% | **70.0%** (+3.3, -1.3 to +7.9) | 68.3% (+1.7, -2.5 to +5.8) | 67.5% (+0.8, -3.8 to +5.0) | 67.1% (+0.4, -3.3 to +4.2) |
| SpreadsheetBench Verified, 1,800 s limit, single-attempt pass (40 tasks x 5) | 0.83 | 0.85 (+0.03, -0.01 to +0.07) | 0.84 (+0.01, -0.04 to +0.07) | 0.83 (0.00, -0.05 to +0.04) | **0.87** (+0.04, -0.01 to +0.09) |
| SpreadsheetBench Verified, 600 s limit as shipped, single-attempt pass (30 tasks x 5) | **0.83** | 0.71 (-0.12, -0.22 to -0.03) | 0.69 (-0.14, -0.25 to -0.03) | 0.61 (-0.22, -0.33 to -0.11) | 0.70 (-0.13, -0.21 to -0.06) |
| Terminal-Bench 2.1 at equal serving speed, pass@1 | 54.3% to 58.3% | 56.7% vs 54.3% (+2.4, -3.7 to +8.6) | **58.4%** vs 56.0% (+2.3, -1.6 to +6.3) | 56.6% vs 58.3% (-1.7, -7.1 to +3.7) | 56.3% vs 56.7% (-0.3, -5.7 to +5.0) |

- Terminal-Bench 2.1: each build against FP8 at about the same decode speed per request, on the tasks both finished
  with 5 attempts (49 to 86 tasks, so the FP8 score differs by column). The agent and timeouts differ from the
  leaderboard's
- SpreadsheetBench at 600 s: the bf16-served builds decoded slower per request than the FP8 server, so this row mixes
  serving speed with weights

## License

MIT, the same as the base model.
