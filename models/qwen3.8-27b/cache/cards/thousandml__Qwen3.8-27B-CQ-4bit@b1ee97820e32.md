---
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
license: apache-2.0
tags:
  - cq
  - 4-bit
  - quantized
  - qwen3.8
  - gcmp
  - thousandml
---

# Qwen3.8-27B CQ 4-bit

This is [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) quantized to 4 bits with ThousandML's CQ quantization. CQ needs no calibration data. The checkpoint is 18 GB, down from about 56 GB in BF16, and it matches the full-precision model on all 9 benchmarks we ran.

You can serve it with vLLM, and fine-tune it with GCMP adapters on the 4-bit base using [Training Factory](https://github.com/thousandml/training-factory). Fine-tuning fits on a single 24 GB GPU (22 GiB peak), and one GPU can serve hundreds of fine-tuned adapters on top of it at the same speed as one.

The parameter count the Hub shows for this repo (about 3B) is lower than the real model size, because it counts the packed 4-bit storage tensors. The model has 27B parameters.

## Quality

### Against the full-precision model

We ran the BF16 original, this CQ checkpoint and NF4 (bitsandbytes, Unsloth's prequantized checkpoint) through the same evaluation: lm-evaluation-harness, greedy decoding, thinking off. GSM8K uses 300 questions, IFEval 200, SQuAD, ARC-Challenge, WinoGrande and BoolQ 500 each, HellaSwag 1,000, MMLU 1,140 and TruthfulQA MC2 817.

| Base model | GSM8K | IFEval | SQuAD | ARC-C | BoolQ | MMLU | HellaSwag | WinoGrande | TruthfulQA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 (full precision) | 68.3 | 80.5 | 74.6 | 58.8 | 87.4 | 83.9 | 73.7 | 75.8 | 54.2 |
| **CQ 4-bit (this model)** | 65.0 | 82.0 | 74.6 | 59.8 | 88.0 | 84.0 | 73.5 | 78.0 | 53.7 |
| NF4 4-bit | 56.3 | 82.5 | 71.6 | 58.2 | 85.2 | 83.9 | 73.6 | 77.0 | 55.0 |

With paired exact McNemar tests on each benchmark:

- **CQ vs BF16:** no significant difference on any benchmark.
- **NF4 vs BF16:** NF4 is 12.0 points lower on GSM8K (p = 3e-6) and 3.0 points lower on SQuAD (p = 0.049).
- **CQ vs NF4:** CQ is 8.7 points higher on GSM8K (p = 0.0005) and 2.8 points higher on BoolQ (p = 0.02).

At these sample sizes, differences of about 5 points are detectable and differences of 1 point are not.

### Closeness to the original's outputs (WikiText-2)

| | CQ 4-bit | NF4 |
|---|---:|---:|
| Checkpoint size | **18 GB** | 22.4 GB |
| Mean KL divergence from BF16 ↓ | **0.0282** | 0.0330 |
| 99th-percentile KL divergence ↓ | **0.976** | 1.181 |
| Top-1 token agreement with BF16 ↑ | **92.42%** | 91.95% |

## Run it

The easiest way is the ThousandML Docker image, which has vLLM and the CQ plugin:

```bash
docker run --rm --gpus all -p 8000:8000 \
  -e HF_TOKEN="$HF_TOKEN" \
  docker.io/thousandml/cq:4bit-main \
  vllm serve thousandml/Qwen3.8-27B-CQ-4bit --quantization cq
```

On Windows with WSL2, add `-e VLLM_WSL2_ENABLE_PIN_MEMORY=1` after `--gpus all`.

Or with Training Factory installed (`git clone https://github.com/thousandml/training-factory && cd training-factory && ./install.sh`):

```bash
vllm serve thousandml/Qwen3.8-27B-CQ-4bit --quantization cq
```

The API is OpenAI-compatible:

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "thousandml/Qwen3.8-27B-CQ-4bit",
  "messages": [{"role": "user", "content": "Name three primary colors."}],
  "max_tokens": 300
}'
```

CQ models in vLLM support pipeline parallelism but not tensor parallelism.

## Fine-tune it with GCMP

GCMP is ThousandML's replacement for LoRA. On this model a GCMP adapter has 2.9M trainable parameters and is about 5.8 MB, where LoRA r=32 has about 159M and is about 319 MB (both in bf16).

Training data is JSONL, with either plain text or chat messages:

```json
{"text": "Plain text to learn from."}
{"messages": [{"role": "user", "content": "Summarize LoRA."}, {"role": "assistant", "content": "It trains small adapters on a frozen base."}]}
```

```bash
hf download thousandml/Qwen3.8-27B-CQ-4bit --local-dir ./models/Qwen3.8-27B-CQ-4bit

python training/train.py \
  --model ./models/Qwen3.8-27B-CQ-4bit \
  --data train.jsonl \
  --output ./outputs/my-adapter \
  --adapter gcmp
```

Serve the base model with one or more adapters. Each request picks its adapter by name, and requests for different adapters share a batch:

```bash
CQ_GCMP_ADAPTERS="support=./outputs/support,sql=./outputs/sql" \
vllm serve ./models/Qwen3.8-27B-CQ-4bit --quantization cq
```

### Fine-tuning results on this base

All adapters were trained the same way: Alpaca, 500 steps, batch 2 × gradient accumulation 4, length 512, LR 2e-5, seed 42, adapting q, k, v, o, gate, up and down.

| Benchmark | CQ base | **CQ + GCMP** | NF4 + GCMP | BF16 + GCMP |
|---|---:|---:|---:|---:|
| GSM8K | 65.0 | **82.7** | 83.3 | 89.0 |
| IFEval | 82.0 | 79.0 | 84.0 | 81.5 |
| SQuAD completion | 74.6 | 75.6 | 75.6 | 76.0 |
| ARC-Challenge | 59.8 | 62.0 | 61.8 | 61.8 |
| HellaSwag | 73.5 | 73.1 | 73.3 | 73.8 |
| WinoGrande | 78.0 | 77.2 | 76.8 | 76.0 |
| BoolQ | 88.0 | 90.4 | 87.8 | 89.2 |
| MMLU | 84.0 | 84.0 | 83.7 | 84.6 |
| TruthfulQA MC2 | 53.7 | 52.7 | 52.2 | 51.4 |
| Held-out answer loss ↓ | 1.669 | 1.503 | 1.458 | 1.471 |

- **CQ + GCMP vs the CQ base:** GSM8K +17.7 points (p = 6e-10).
- **CQ + GCMP vs NF4 + GCMP:** tied on GSM8K (82.7 vs 83.3, p = 0.89). CQ is 2.6 points higher on BoolQ (p = 0.015) and 5.0 points lower on IFEval (p = 0.053, borderline). The two use different trainers, so this compares the full stacks.
- **4-bit vs full precision after fine-tuning:** both 4-bit bases are about 6 points below BF16 + GCMP on GSM8K (p ≈ 0.01). CQ's lead over NF4 as a base model doesn't carry over after fine-tuning in this test.
- On a full-precision base, GCMP is tied with LoRA r=32, LoRA r=8 and VeRA on all 9 benchmarks, with the lowest held-out loss. See the [Training Factory results](https://github.com/thousandml/training-factory#results).

On this CQ base, GCMP also beat LoRA r=32 trained with the same trainer by 24 points on GSM8K. But that LoRA run scored below the untuned base and its validation loss rose during training, which points to a problem in the CQ trainer's LoRA path rather than to LoRA itself. So we don't claim that gap.

### Training speed and memory (A40 48 GB, 500 steps, batch 2 × 4, length 512)

| Base + adapter | Trainer | s/step ↓ | Peak memory |
|---|---|---:|---:|
| **CQ + GCMP** | Training Factory | 9.05 | **22.0 GiB** |
| CQ + LoRA r=32 | Training Factory | 7.07 | 24.4 GiB |
| NF4 + GCMP | Unsloth + GCMP | 5.60 | 21.5 GiB |
| NF4 + LoRA r=32 | Unsloth | 3.20 | 23.8 GiB |

GCMP uses the least memory on each base, but it's currently slower per step than LoRA, and the CQ trainer is slower than Unsloth. Kernel work to close that gap is in progress.

## Serving many adapters on this base

One A40 48 GB, vLLM, this CQ base, 32 concurrent requests, each request picking a random adapter so every batch mixes tenants.

| Setup | Adapters | p95 time to first token | p95 latency | KV cache | Ready to serve |
|---|---:|---:|---:|---:|---:|
| **GCMP** | 256 | **2.18 s** | **49.0 s** | **72,362 tokens** | **~6 min** |
| LoRA r=8, tuned (64 GPU slots) | 256 | 2.38 s | 53.9 s | 43,349 tokens | ~41 min |
| LoRA r=8, default (16 slots) | 256 | 47.5 s | 93.4 s | 88,064 tokens | ~30 min |
| LoRA r=32 | 256 | – | – | – | runs out of host RAM |
| Base, no adapter | – | 1.55 s | 44.0 s | 111,274 tokens | – |

- GCMP throughput stays flat at about 84 output tokens/s from 1 to 256 adapters, with no tuning. Default multi-LoRA falls to about 60 tokens/s by 64 adapters.
- 256 GCMP adapters take about 1.5 GB in bf16. 256 LoRA r=32 adapters need about 82 GB of host RAM, because vLLM keeps every registered adapter in CPU memory.
- With a single adapter, LoRA is about 9% faster than GCMP (91 vs 83 tokens/s).

In a 45-minute test with 256 tenants and long-tail traffic, p99 time to first token was 1.18 s with GCMP and 91.1 s with tuned LoRA r=8. Replacing one tenant's adapter took 0.43 s (p50) with GCMP and 5.4 s with LoRA.

Every number here can be reproduced with the scripts in the [Training Factory repo](https://github.com/thousandml/training-factory#reproduce-the-benchmarks).

## License

The weights are a quantized version of Qwen3.8-27B, released by the Qwen team under the Apache 2.0 license. Training Factory and its compiled CQ and GCMP components are covered by the [Training Factory license](https://github.com/thousandml/training-factory/blob/main/LICENSE.md). The native kernels need a ThousandML license check, which is free during early access.

Questions and feedback: [GitHub issues](https://github.com/thousandml/training-factory/issues) or contact@thousandml.com.
