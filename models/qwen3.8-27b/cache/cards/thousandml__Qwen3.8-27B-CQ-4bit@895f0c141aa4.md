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

This is [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) quantized to 4 bits with ThousandML's CQ quantization. CQ needs no calibration data. Qwen3.8-27B is a 27B multimodal model (text and images).

You can serve it with vLLM, and fine-tune it with GCMP adapters on the 4-bit base using [Training Factory](https://github.com/thousandml/training-factory).

## What is quantized

The linear layers are in CQ 4-bit. The embeddings, norms, the output layer and the vision encoder stay in 16-bit. Every matrix is checked after quantization, and any matrix whose error is above -22 dB (normalized mean squared error) also stays in 16-bit and is loaded automatically.

The parameter count the Hub shows for this repo is lower than the real model size, because it counts the packed 4-bit storage tensors, not the original weights.

## Run it with vLLM

The easiest way is the ThousandML Docker image, which has vLLM and the CQ plugin:

```bash
docker run --rm --gpus all -p 8000:8000 \
  -e HF_TOKEN="$HF_TOKEN" \
  docker.io/thousandml/cq:4bit-main \
  vllm serve thousandml/Qwen3.8-27B-CQ-4bit --quantization cq
```

On Windows with WSL2, add `-e VLLM_WSL2_ENABLE_PIN_MEMORY=1` after `--gpus all`.

Or with Training Factory installed (`./install.sh`):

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

## Fine-tune it

GCMP is ThousandML's replacement for LoRA. It trains far fewer parameters than LoRA, the base stays frozen in CQ 4-bit, and one vLLM server can serve many GCMP adapters at once.

Training data is JSONL, with either plain text or chat messages:

```json
{"text": "Plain text to learn from."}
{"messages": [{"role": "user", "content": "Summarize LoRA."}, {"role": "assistant", "content": "It trains small adapters on a frozen base."}]}
```

```bash
git clone https://github.com/thousandml/training-factory.git
cd training-factory && ./install.sh
hf download thousandml/Qwen3.8-27B-CQ-4bit --local-dir ./models/Qwen3.8-27B-CQ-4bit

python training/train.py \
  --model ./models/Qwen3.8-27B-CQ-4bit \
  --data train.jsonl \
  --output ./outputs/my-adapter \
  --adapter gcmp
```

Serve the base model with one or more adapters. Each request picks its adapter by name:

```bash
CQ_GCMP_ADAPTERS="my-adapter=./outputs/my-adapter" \
vllm serve ./models/Qwen3.8-27B-CQ-4bit --quantization cq
```

Run `python training/train.py --help` for all the training options.

## License

The weights are a quantized version of Qwen3.8-27B, and their use is governed by the Apache 2.0 license; see the [original model card](https://huggingface.co/Qwen/Qwen3.8-27B). Training Factory and its compiled CQ and GCMP components are covered by the [Training Factory license](https://github.com/thousandml/training-factory/blob/main/LICENSE.md). The native kernels need a ThousandML license check, which is free during early access.

Questions and feedback: [GitHub issues](https://github.com/thousandml/training-factory/issues) or contact@thousandml.com.
