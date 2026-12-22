---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model:
- LiquidAI/LFM2.5-24B-A2B
base_model_relation: quantized
library_name: transformers
pipeline_tag: text-generation
tags:
- quantized
- int8
- w8a8
- dynamic-quantization
- 8-bit
- llm-compressor
- zendnn
- compressed-tensors
- amd
- cpu-inference
language:
- en
---

# LFM2.5-24B-A2B-w8a8-llmcompressor

## Model Overview

- **Model Architecture:** Lfm2MoeForCausalLM
  - **Input:** Text
  - **Output:** Text
- **Source Model:** [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B)
- **Supported Hardware:** AMD EPYC (CPU inference)
- **Preferred Operating System:** Linux
- **Inference Engine:** [vLLM](https://docs.vllm.ai/en/latest/) v0.35.0
- **Quantization Framework:** [LLM Compressor](https://github.com/vllm-project/llm-compressor) v0.14.0
- **Quantization Method:** 8-bit Weight, 8-bit Dynamic Activation Quantization (W8A8)
- **Compatible Stack:**
  - ZenDNN v6.2.0
  - ZenTorch v2.14.0.5
  - PyTorch v2.13.0+cpu
  - Transformers v5.17.0
  - LLM Compressor v0.14.0
  - vLLM v0.35.0
- **Published with:** LLM Compressor v0.14.0

This is a quantized version of [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) created by AMD using LLM Compressor (compressed-tensors) for ZenDNN-optimized CPU inference.

## Quantization

The model was quantized from [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) using [LLM Compressor](https://github.com/vllm-project/llm-compressor) via the Round-to-Nearest (RTN) algorithm. This reduces the model weights from 44.7 GiB to 22.6 GiB on disk (~49% reduction).

- **Method:** 8-bit Weight, 8-bit Dynamic Activation Quantization (W8A8)
- **Config:** `compressed-tensors, num_bits=8, type=int, symmetric=true`
- **Weights:** INT8, symmetric, per-channel (static)
- **Activations:** INT8, symmetric, per-token (dynamic)
- **Quantized:** all 64 experts in each of the 38 MoE layers (`feed_forward.experts.*.{w1,w2,w3}`, 2,432 tensors each), the dense feed-forward in layers 0–1 (`feed_forward.{w1,w2,w3}`), the short-convolution projections in all 30 conv layers (`conv.{in,out}_proj`), and `self_attn.{q,k,v,out}_proj` in all 10 attention layers — 7,402 INT8 weight tensors in total
- **Kept in BF16:** the 38 MoE routers (`feed_forward.gate`), the per-layer expert bias (`feed_forward.expert_bias`), the depthwise convolution kernel (`conv.conv`), `embed_tokens` (tied to `lm_head`, so the checkpoint holds no separate head tensor), and every norm (`operator_norm`, `ffn_norm`, `embedding_norm`, and the q/k layer norms)

LFM2.5 interleaves two kinds of token mixer: 30 of its 40 layers use a short convolution and the other 10 use full attention. Both are quantized, along with every expert. The routers are skipped because they are tiny linears whose logits decide expert assignment, where an 8-bit rounding error can flip the top-4 selection and change which experts run.

```python
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

model_id = "LiquidAI/LFM2.5-24B-A2B"
output_dir = "./LFM2.5-24B-A2B-w8a8-llmcompressor"

# Step 1: Load the BF16 model and tokenizer.
model_cls = transformers.AutoModelForCausalLM
with load_context(model_cls):
    model = model_cls.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=False)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

# Step 2: W8A8 recipe. Round-to-nearest is data-free, so no calibration set is needed.
recipe = QuantizationModifier(
    scheme="W8A8",
    targets=["Linear"],
    ignore=[
        'lm_head',
        're:.*lm_head',
    ],
)

# Step 3: One-shot quantize.
oneshot(model=model, recipe=recipe)

# Save in compressed-tensors format.
model.save_pretrained(output_dir, save_compressed=True)
tokenizer.save_pretrained(output_dir)
```

## Quick Start

### Use with vLLM

```python
from vllm import LLM, SamplingParams

model = LLM(
    model="amd/LFM2.5-24B-A2B-w8a8-llmcompressor",
    dtype="bfloat16",
)

sampling_params = SamplingParams(temperature=0.7, max_tokens=256)
outputs = model.generate(["Hello, how are you?"], sampling_params)
print(outputs[0].outputs[0].text)
```

### Requirements

```
torch==2.13.0+cpu
transformers==5.17.0
zentorch==2.14.0.5
vllm==0.35.0
llmcompressor==0.14.0
```

### OpenMP Setup

For optimal performance, set `LD_PRELOAD` with `libomp.so` (LLVM OpenMP) or `libiomp5.so` (Intel OpenMP):

```bash
# Using LLVM OpenMP (llvmopenmp)
export LD_PRELOAD=$(find /path/to/env -name "libomp.so" | head -1)

# Or using Intel OpenMP (libiomp)
export LD_PRELOAD=$(find /path/to/env -name "libiomp5.so" | head -1)
```

> **Note:** Set `LD_PRELOAD` before launching vLLM or any inference script.

## Evaluation

The model was evaluated against the BF16 (unquantized) baseline on standard benchmarks using [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) with the vLLM engine.

| Benchmark | BF16 Baseline | W8A8 (this model) | Recovery |
| --- | --- | --- | --- |
| GSM8K (5-shot) | 0.9196 | 0.9257 | 100.66% |

### Evaluation Command

```bash
lm_eval \
    --model vllm \
    --model_args pretrained=amd/LFM2.5-24B-A2B-w8a8-llmcompressor,dtype=bfloat16 \
    --tasks gsm8k \
    --batch_size auto \
    --trust_remote_code \
    --num_fewshot 5 \
    --apply_chat_template \
    --log_samples \
    --gen_kwargs "max_gen_toks=2048" \
    --output_path .
```

## Limitations

- **Version Lock:** This model is compatible with ZenDNN v6.2.0 / ZenTorch v2.14.0.5 / PyTorch v2.13.0+cpu. It may not load correctly on other versions.
- **CPU Only:** This model is optimized for AMD EPYC CPU inference via ZenDNN. It is not intended for GPU inference.

## License

This model is distributed under the same license as the source model. See the [LICENSE](./LICENSE) file for details.

Modifications copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.