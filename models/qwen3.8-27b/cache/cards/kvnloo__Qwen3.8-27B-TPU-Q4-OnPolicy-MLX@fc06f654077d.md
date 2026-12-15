---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - quantization
  - gptq
  - mlx
  - tpu-optimized
---

# kvnloo/Qwen3.8-27B-TPU-Q4-OnPolicy-MLX

Durable off-credit TPU-optimized quantization release (`mlx_packed_affine`, `17.55 GiB`).

- **Parent model:** `Qwen/Qwen3.8-27B` (`37561816e66b`)
- **Recipe:** Transfer C 27B Champion (Arm B): 4-chip sharded TPU GPTQ-affine Q4 g64 (400/400 language_model linears, native MLX 0.32.5) calibrated on 50% BF16 Qwen/Qwen3.8-27B on-policy <think> & </think> closure rollouts + 50% v2_med_corpus
- **Calibration:** v2_med_corpus_qwen38_onpolicy_cot (320 zero-overlap procedural math/code/IFEval/science/clinical BF16 <think> rollouts blended 50/50 with v2_med_corpus; 1,288,979 shingles checked, 0 overlap; zero lockbox / zero PLE competition data)
- **Air-gap certification:** Strictly air-gapped from any competition data (public benchmarks & licensed calibration corpora only).

## Measured Evaluation Receipt

```json
{
  "benchmark_suite": "4-benchmark public suite (1,403 items: GPQA 198, HumanEval 164, IFEval 541, MATH-500 500; frozen score_arm1.py)",
  "ifeval_cutoffs": 23,
  "ifeval_unclosed_think": 20,
  "length_cutoffs": 97,
  "lenient_macro_avg_pct": 87.24,
  "mlx_packed_gib": 17.53,
  "per_bench_strict_pct": {
    "gpqa": 74.24,
    "humaneval": 97.56,
    "ifeval": 87.43,
    "math500": 86.0
  },
  "search_a_kl": 0.02542,
  "search_b_kl": 0.02502,
  "search_b_top1": 0.9463,
  "strict_macro_avg_pct": 86.31,
  "total_gen_tokens_m": 2.41,
  "unclosed_think": 87,
  "vs_bf16_lenient_pp": -0.14,
  "vs_bf16_strict_pp": -0.46,
  "vs_generic_gptq_strict_pp": 0.59
}
```


## Checksums & Provenance

Full per-file SHA-256 checksums, `quant_inventory.json`, and independent restore receipts are committed in `release_manifest.json`.
