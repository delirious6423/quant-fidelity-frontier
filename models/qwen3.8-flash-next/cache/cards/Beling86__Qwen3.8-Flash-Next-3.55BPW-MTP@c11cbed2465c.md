---
base_model: Qwen/Qwen3.8-Flash-Next
library_name: transformers
pipeline_tag: text-generation
tags: [autoround, int4, int3, mixed-precision, moe, vllm, fp8]
---

Mixed-precision **AutoRound** quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) for vLLM. **3.55 bits per weight** average across packed weights, scales, zero points and BF16 parts. Includes packed `W4 g128 sym` MTP speculative-decoding head (+1.3 GiB; `W8 g128` QSA + `fc_*`).

- **Non-PLE backbone (GPU):** **52.0 GiB**
- The 51.2 B-parameter per-layer embedding (PLE) is Qwen's official FP8 table with its global scale (~47.7 GiB, offloaded to host memory by vLLM).

Precision layout
----------------

| Component | Format |
|---|---|
| Routed experts, layers 46, 47 | W4A16, group 128, symmetric |
| Routed experts, 11 layers (1, 3, 37, 38, 39, 40, 41, 42, 43, 44, 45) | W3A16, group 64, symmetric |
| Routed experts, remaining 35 layers | W3A16, group 128, symmetric |
| GDN linear attention, QSA self-attention (incl. `indexer.index_qk_proj`) | W8A16, group 128, symmetric |
| Routed shared experts (`mlp.shared_expert`) | W8A16, group 128, symmetric |
| `mlp.gate`, `shared_expert_gate`, `in_proj_a/b`, hyper-connections, `ple.(key\|value)_proj`, embeddings, LM head, norms | BF16 |
| Per-layer embedding (PLE) | FP8 E4M3 + global scale (official Qwen tensors) |
| MTP head (`mtp.layers.0`) | Experts W4A16 g128 sym; `self_attn` (incl. `index_qk_proj`) & `fc_*` W8A16 g128 sym; gate/shared/HC/norms BF16 |

AutoRound 0.16.1 (SignRound), 192 x 2,048-token (0.39M tokens) balanced 5-domain (chat / code / math / long-context / prose) calibration set with the Qwen ChatML template. Format `auto_round:auto_gptq`.

Fidelity vs. BF16
-----------------

Teacher-forced **full-vocabulary** KL(P_bf16 ‖ Q_quant) on a held-out set (24 × 1,024 tokens; sources and splits disjoint from calibration). Both BF16 teacher and quantized candidate run with **PLE active** (SSD-streamed BF16 PLE vs. official FP8 PLE).

| Domain | Positions | Mean KL | Median KL | P99 KL | Top-1 agreement | PPL (BF16 → Quant) |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 24552 | **0.107** | 0.0085 | **1.77** | **91.7%** | 3.486 → 3.408 |
| **Chat** | 10230 | 0.106 | 0.026 | 1.44 | 88.7% | 7.668 → 6.898 |
| **Code** | 5115 | 0.089 | 0.0003 | 1.70 | 95.6% | 1.810 → 1.830 |
| **Math** | 5115 | 0.060 | 0.0026 | 1.19 | 94.8% | 2.317 → 2.388 |
| **Prose** | 4092 | 0.192 | 0.0062 | 2.67 | 90.4% | 1.837 → 1.986 |

P99.9 KL 4.8578, max 14.022.

Serving (vLLM)
--------------

The checkpoint ships the official FP8 per-layer-embedding (PLE) shards with their global scale (`ple-*.safetensors`), `ple_embedding_dtype: float8_e4m3fn` in `config.json`, and uniform `W8A16` QSA fusion (`q_proj`, `k_proj`, `v_proj`, `indexer.index_qk_proj`).

```bash
python vllm-patch.py              # run with the python of your vLLM environment (patches INC RoutedExperts bit-width lookup)
vllm serve Beling86/Qwen3.8-Flash-Next-3.55BPW-MTP --trust-remote-code --dtype bfloat16 --engram-config '{"cpu_offload": true, "use_thp": true}'
```
