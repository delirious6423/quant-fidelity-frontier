---
base_model: Qwen/Qwen3.8-Flash-Next
library_name: transformers
pipeline_tag: text-generation
tags: [autoround, int4, int3, mixed-precision, moe, vllm, fp8, mtp]
---

Mixed-precision **AutoRound** quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) for vLLM. **3.43 bits per weight** average across packed weights, scales, zero points and BF16 parts. Zero W2 layers. Designed to run on 64 GiB GPUs with limited KV cache headroom.

- **Non-PLE backbone (GPU):** **50.2 GiB**
- **Embedded MTP speculative-decoding head (GPU):** **+1.0 GiB** (`W3 g128 sym` experts; `W8 g128` QSA + `fc_*`) → **51.3 GiB total GPU weights**
- The 51.2 B-parameter per-layer embedding (PLE) is Qwen's official FP8 table with its global scale (~47.7 GiB, offloaded to host memory by vLLM).

Precision layout
----------------

| Component | Format |
|---|---|
| Routed experts, all 48 MoE layers (L0–L47) | W3A16, group 128, symmetric (zero W2) |
| GDN linear attention (`in_proj_qkv/z`) | W4A16, group 64, symmetric |
| GDN linear attention (`out_proj`) | W8A16, group 128, symmetric |
| QSA self-attention (`q/k/v/o_proj`, `indexer.index_qk_proj`) | W8A16, group 128, symmetric |
| Routed shared experts (`mlp.shared_expert`) | W8A16, group 128, symmetric |
| `mlp.gate`, `shared_expert_gate`, `in_proj_a/b`, hyper-connections, `ple.(key\|value)_proj`, embeddings, LM head, norms | BF16 |
| Per-layer embedding (PLE) | FP8 E4M3 + global scale (official Qwen tensors) |
| MTP head (`mtp.layers.0`, `+1.03 GiB`) | Experts W3A16 g128 sym; `self_attn` (incl. `index_qk_proj`) & `fc_*` W8A16 g128 sym; gate/shared/HC/norms BF16 |

AutoRound 0.16.1 (SignRound), 512 x 2,048-token (1.05M tokens) balanced 5-domain (chat / code / math / long-context / prose) calibration set with the Qwen ChatML template. Format `auto_round:auto_gptq`.

Fidelity vs. BF16
-----------------

Teacher-forced **full-vocabulary** KL(P_bf16 ‖ Q_quant) on a held-out set (24 × 1,024 tokens; sources and splits disjoint from calibration). Both BF16 teacher and quantized candidate run with **PLE active** (SSD-streamed BF16 PLE vs. official FP8 PLE).

| Domain | Positions | Mean KL | Median KL | P99 KL | Top-1 agreement | PPL (BF16 → Quant) |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 24552 | **0.114** | 0.0092 | **1.95** | **91.1%** | 3.507 → 3.540 |
| **Chat** | 10230 | 0.093 | 0.026 | 1.09 | 87.8% | 7.686 → 7.635 |
| **Code** | 5115 | 0.112 | 0.0003 | 2.51 | 95.6% | 1.842 → 1.815 |
| **Math** | 5115 | 0.066 | 0.0026 | 1.28 | 94.6% | 2.308 → 2.369 |
| **Prose** | 4092 | 0.227 | 0.0079 | 3.35 | 89.5% | 1.859 → 1.974 |

P99.9 KL 5.5255, max 13.872.

Serving (vLLM)
--------------

The checkpoint ships the official FP8 per-layer-embedding (PLE) shards with their global scale (`ple-*.safetensors`), `ple_embedding_dtype: float8_e4m3fn` in `config.json`, and uniform fused QSA/GDN quantization.

```bash
python vllm-patch.py              # run with the python of your vLLM environment (patches INC RoutedExperts bit-width lookup)
vllm serve Beling86/Qwen3.8-Flash-Next-3.43BPW-MTP --trust-remote-code --dtype bfloat16 --engram-config '{"cpu_offload": true, "use_thp": true}'
```
