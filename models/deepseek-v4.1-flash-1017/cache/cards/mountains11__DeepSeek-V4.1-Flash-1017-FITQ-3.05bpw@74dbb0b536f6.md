---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: vllm
tags:
  - fitq
  - fitq-1.0
  - deepseek-v41
  - moe
  - multimodal
  - quantized
  - 3bpw
  - cmp-170hx
---

# DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw

Self-contained **FITQ 1.0** quantization of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (~**3.05 bits per weight** average across GPU weights), built for drop-in serving on **stock `4× 64 GiB` GPUs** (e.g., `4× NVIDIA CMP 170HX` in `PP=4`), `3× 96 GiB`, `4× 80 GiB`, or high-memory unified systems using any FITQ 1.0 runtime (see [Morrowmake/fitq](https://github.com/Morrowmake/fitq)).

Unlike safetensors delta-shard packs, `model.fitq` is a **single standalone FITQ 1.0 container** that bundles the quantized 40-layer backbone, native BF16 vision tower (`259` tensors), `packed4` DSpark speculative drafter, and 8-bit (`int8row`) Engram tables.

---

## Model & Footprint Breakdown

| Component | Format / Bit-Width | Size |
| --- | --- | ---: |
| Complete `model.fitq` file | FITQ 1.0 container | **472.86 GB** |
| GPU weights (40 layers + vision + DSpark) | `t3` routed MoE experts, `t5` attention (`wo_a/b`, `wq_b`), `exact` (`wq_a`, `wkv`, `compressor`, `indexer`, `shared_experts`, `vision`), `packed4` MTP | **~202.1 GiB** |
| Two 8-bit Engram tables (layers 1 & 14) | `int8row` (streamed from NVMe SSD or host RAM) | **~260 GB** |
| Context window | Shared compressed MLA KV (`~6 KiB/tok` BF16 / `~3 KiB/tok` FP8) | **Up to 1M** |

---

## Held-Out Evaluation

Evaluated against the original [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) checkpoint using `fitq.eval` (`fitq-eval/1`, `bf16` / `a16`, `40` layers, `30,845` tensors applied, **11,269 scored assistant tokens** across 16 held-out documents in 6 domains).

> **Note:** As reported by `fitq.eval`, the two host-side Engram tables (`layers.1.engram.embed.weight`, `layers.14.engram.embed.weight`) were evaluated via original host lookup during this logits pass; `int8row` Engram table quantization error is not included in the KLD numbers below.

### Overall Metrics

| Metric | Result |
| --- | ---: |
| **Mean Forward KL Divergence** | **0.036186 nats/token** |
| **Median Row KL Divergence** | **0.007727 nats/token** |
| **KL p95 / p99** | 0.166173 / 0.486792 nats/token |
| **Top-1 Agreement with Original** | **94.96%** |
| **Original Top-1 in FITQ Top-5** | **99.81%** |
| **High-Confidence Flips (orig prob ≥ 90%)** | **6 / 6,888 (0.0871%)** |
| **Perplexity (Original → FITQ)** | **3.0894 → 3.1220 (+1.06%)** |

### Per-Domain Breakdown

| Domain | Scored Tokens | Mean KL (nats) | Top-1 Match | Top-5 Match | HC Flips (≥90%) | Δ PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tools** | 445 | `0.0022` | 98.20% | 100.00% | 0 / 379 | +0.50% |
| **Structured** | 209 | `0.0025` | 100.00% | 100.00% | 0 / 207 | -1.72% |
| **Math** | 2,488 | `0.0062` | 97.27% | 100.00% | 0 / 1,501 | +0.34% |
| **Chat** | 3,196 | `0.0186` | 96.06% | 100.00% | 0 / 2,017 | +0.29% |
| **Code** | 2,111 | `0.0322` | 96.92% | 99.95% | 5 / 1,766 | +1.55% |
| **Multilingual** | 2,820 | `0.0934` | 89.33% | 99.29% | 1 / 1,018 | +2.50% |

---

## Integrity Verification

Verify `model.fitq` after downloading:

```sh
sha256sum -c model.fitq.sha256
```

Expected SHA-256:
```text
035306dab6a3cf6232081fd2b595cec713165ca398c2f9ffb4876963bfa5e587  model.fitq
```

---

## Serving Quickstart (`vLLM` with FITQ 1.0 loader, `4× 64 GiB` `PP=4`)

Tested live on **4× NVIDIA CMP 170HX (64 GiB, `sm_80`, 180 W cap)** using a FITQ-enabled [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) build in `PP=4, TP=1` (zero PCIe TP all-reduces) with DSpark speculative decoding (`k=7`), native vision, reasoning parser, and tool calling enabled:

```bash
docker run -d --name vllm-dsv41-fitq \
  --gpus '"device=0,1,2,3"' \
  --ipc=host --shm-size=16g --network=host \
  -v /path/to/DeepSeek-V4.1-Flash-1017-FITQ:/models/dsv41:ro \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -e VLLM_PP_LAYER_PARTITION="9,11,11,9" \
  -e VLLM_ENGRAM_PLACEMENT=ssd \
  -e VLLM_ENGRAM_ROW_CACHE_GIB=14 \
  <your-vllm-fitq-image> \
  serve /models/dsv41 \
  --host 0.0.0.0 --port 1239 \
  --served-model-name dsv41-flash-fitq \
  --trust-remote-code \
  --dtype bfloat16 \
  --load-format fitq \
  --pipeline-parallel-size 4 \
  --tensor-parallel-size 1 \
  --kv-cache-dtype bfloat16 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.96 \
  --enable-prefix-caching \
  --async-scheduling \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}'
```

*(Note: If you also mount the original DSpark drafter weights separately via `--hf-overrides '{"engram_table_dir":...}'` or `--speculative-config '{"model":...}'`, adjust paths accordingly.)*

---

## License & Attribution

- **Base model**: [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT License — see `LICENSE`).
- **Quantization**: Quantized to FITQ 1.0 using [Morrowmake/fitq](https://github.com/Morrowmake/fitq).
