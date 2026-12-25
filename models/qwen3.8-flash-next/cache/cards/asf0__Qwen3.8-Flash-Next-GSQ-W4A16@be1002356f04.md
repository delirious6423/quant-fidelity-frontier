---
library_name: transformers
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
quantized_by: asf0
tags:
- compressed-tensors
- w4a16
- w8a16
- gsq-rco
- kl-qad
- gptq
- moe
- vllm
- multimodal
---

# Qwen3.8-Flash-Next-GSQ-W4A16

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) mixed-precision quantization of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`48L`, `512` routed experts with `10` active per token + `1` shared expert, hybrid Gated DeltaNet + Qwen Sparse Attention + 4-stream hyper-connections + 51B PLE n-gram table + vision encoder + stock MTP layer), featuring **100% `W8A16-g128` dense projections**, **SwiGLU-smoothed `W4A16-g32` routed experts**, and **FP8 PLE (`95.4 → 47.7 GiB`)**.

Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs such as AMD Strix Halo) with zero custom ops, shrinking the `~335 GB` BF16 checkpoint to **`123.21 GiB`** (`30` shards) — **`~75.5 GiB`** GPU weights when streaming the `47.7 GiB` FP8 PLE n-gram table from disk (`--engram-config '{"disk_offload": true}'`).

## Quantization Method (MoE v3)

- **Format:** Standard `compressed-tensors` (`pack-quantized`, symmetric `uint4b8` `[-8, 7]` `g=32` for routed experts + symmetric `uint8b128` `g=128` for 100% of dense text linears, zero custom kernels required), plus `float8_e4m3fn` PLE n-gram tables with a global BF16 scale.
- **100% `W8A16-g128` Dense Text Backbone (`300` projections, `2.77 GiB`):** All dense linear projections across all 48 layers — Gated DeltaNet (`linear_attn.{in_proj_qkv, in_proj_z, out_proj}`), Qwen Sparse Attention (`self_attn.{q, k, v, o}_proj`), and shared experts (`mlp.shared_expert.{gate, up, down}_proj`) — are kept in `W8A16-g128` instead of 4-bit, preserving near-BF16 recurrent/attention accuracy while cutting active dense decode bandwidth by ~2× vs BF16.
- **Stage 1 — Streaming BF16 SwiGLU-Smoothed Empirical Bayes Shrinkage Dynamic H-Scale GPTQ (`W4A16-g32`):** Calibrated directly from the unmodified `~335 GB` BF16 base checkpoint (`Qwen/Qwen3.8-Flash-Next`) over **256 × 1024-token** multi-domain sequences (WikiText-103, Python code, GSM8K, French & Spanish Wikipedia). All `48 × 512` (`24,576`) routed MoE experts receive per-channel **SwiGLU `up`/`down` diagonal smoothing** (folded offline with zero runtime overhead), Empirical Bayes shrinkage Hessians (`gate_up_proj` shrunk toward full-rank layer-average $\bar{H}_{\text{gu}}$ with $\lambda = 0.5H$; `down_proj` shrunk toward scaled identity $\bar{v}_{\text{dn}}I$ with $\lambda = 0.25I$; adaptive damping), and static-group **dynamic Hessian-weighted 16-point clip-search GPTQ** over the full `[-8, 7]` symmetric INT4 range.
- **Stage 3 — End-to-End Dense + Routed-Expert Factorized-Scale & RMSNorm KL-QAD (Exact Tail-Bin KL):** With discrete integer grids frozen, all `W8A16` dense scales, RMSNorm weights, and low-DOF factorized routed-expert scales (`d_row[E, N, 1] + d_col[E, 1, G]`) across all 24,576 experts are fine-tuned against cached BF16 teacher top-64 logprobs using an **exact 65-bin (top-64 + residual tail) KL divergence** (preventing probability over-sharpening), then folded directly into standard BF16 `weight_scale` tensors at export (zero extra bytes).
- **FP8 PLE N-Gram Table (`95.4 → 47.7 GiB`):** Packed to `float8_e4m3fn` (`ple_embedding_dtype: "float8_e4m3fn"`) using exact global amax scaling across the 51B n-gram table.
- **Untouched in BF16:** `embed_tokens`, `lm_head`, `visual`/`vision`, `mtp`, `hyper_connection`, `indexer`, `ple` projections/norms/conv, `mlp.gate`, `shared_expert_gate`, and GDN `in_proj_a`/`in_proj_b`.

## Size Breakdown

| Component | Precision | Size |
| --- | --- | ---: |
| Routed MoE Experts (`48L × 512E`, `120.8B` params) | `W4A16-g32` (SwiGLU-smooth H-GPTQ + KL-QAD) | `63.28 GiB` |
| Dense Text Backbone (`300` linears, `2.93B` params) | `W8A16-g128` (+ KL-QAD scales) | `2.77 GiB` |
| PLE N-Gram Table (`51B` params, disk-offloadable) | `FP8 (float8_e4m3fn)` | `47.71 GiB` |
| Embed, LM Head, Vision, MTP, HC, Indexer, Norms | `BF16` | `~9.45 GiB` |
| **Total on Disk (`30` shards)** | **Mixed** | **`123.21 GiB`** |
| **GPU Weights (with PLE disk offload)** | — | **`~75.5 GiB`** |

## Usage

### Upstream vLLM (Disk-Offloaded FP8 PLE — Fits 96–128 GB Systems)

```bash
vllm serve asf0/Qwen3.8-Flash-Next-GSQ-W4A16 \
  --engram-config '{"disk_offload": true}' \
  --kv-cache-dtype fp8 \
  --max-model-len 262144 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --override-generation-config '{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
```

### Speculative Decoding with DFlash 2

Compatible with [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2):

```bash
vllm serve asf0/Qwen3.8-Flash-Next-GSQ-W4A16 \
  --speculative-config '{"method": "dflash", "model": "incoai/Qwen3.8-Flash-Next-DFlash2", "num_speculative_tokens": 4, "attention_backend": "TRITON_ATTN"}' \
  --hf-overrides '{"aux_hidden_state": "hc_mean"}' \
  --engram-config '{"disk_offload": true}' \
  --kv-cache-dtype fp8 \
  --max-model-len 262144 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --override-generation-config '{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
```

*(On multi-GPU / >140 GB VRAM deployments where you want the full `47.7 GiB` FP8 PLE table resident in GPU memory, set `--engram-config '{"disk_offload": false, "cpu_offload": false}'`.)*

## License & Attribution

Base weights by Alibaba Qwen Team under the **Qwen Community License 1.0** (`LICENSE`). This quantized derivative inherits the upstream license.
