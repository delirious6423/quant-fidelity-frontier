---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - quantization
  - gptq
  - mlx
  - tpu-optimized
---

# kvnloo/Qwen3.8-27B-TPU-Q4-MLX

Durable off-credit TPU-optimized quantization release (`mlx_packed_affine`, `17.55 GiB`).

- **Parent model:** `Qwen/Qwen3.8-27B` (`37561816e66b`)
- **Recipe:** 4-chip sharded TPU GPTQ-affine Q4 g64 (400/400 language_model linears, 0 OOMs, native MLX 0.32.5)
- **Calibration:** v2_med_corpus (source-disjoint clinical + medwiki + general + code + math; zero lockbox / zero PLE competition data)
- **Air-gap certification:** Strictly air-gapped from any competition data (public benchmarks & licensed calibration corpora only).

## Measured Evaluation Receipt

```json
{
  "gate0_max_abs_dlogit": 0.001029,
  "gate0_top1": 1.0,
  "mlx_packed_gib": 17.53,
  "search_a_kl": 0.02328,
  "search_a_kl_vs_rtn_pct": -35.8,
  "search_a_ppl": 4.338,
  "search_a_rtn_kl": 0.03629,
  "search_a_top1": 0.9471,
  "search_b_kl": 0.02294,
  "search_b_kl_vs_rtn_pct": -32.5,
  "search_b_ppl": 4.277,
  "search_b_rtn_kl": 0.03397,
  "search_b_top1": 0.9491,
  "teacher_search_a_ppl": 4.281
}
```


## Checksums & Provenance

Full per-file SHA-256 checksums, `quant_inventory.json`, and independent restore receipts are committed in `release_manifest.json`.
