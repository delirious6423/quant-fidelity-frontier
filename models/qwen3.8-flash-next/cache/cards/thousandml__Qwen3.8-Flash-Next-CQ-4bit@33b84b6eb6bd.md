---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
license: apache-2.0
tags:
  - cq
  - 4-bit
  - quantized
  - mixture-of-experts
  - qwen3.8
  - flash
  - gcmp
  - thousandml
---

# Qwen3.8-Flash-Next CQ 4-bit

This is [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) quantized to 4 bits with ThousandML's CQ quantization. CQ needs no calibration data. Qwen3.8-Flash-Next is a mixture of experts with a large n-gram embedding table and a 262,144-token context.

You can serve it with vLLM, and fine-tune it with GCMP adapters on the 4-bit base using [Training Factory](https://github.com/thousandml/training-factory).

## What is quantized

The linear layers, every routed expert and the n-gram embedding table are in CQ 4-bit. The embeddings, norms, routers and the output layer stay in 16-bit. Every matrix is checked after quantization, and any matrix whose error is above -22 dB (normalized mean squared error) also stays in 16-bit and is loaded automatically.

The parameter count the Hub shows for this repo is lower than the real model size, because it counts the packed 4-bit storage tensors, not the original weights.

## Run it with vLLM

The easiest way is the ThousandML Docker image, which has vLLM and the CQ plugin:

```bash
docker run --rm --gpus all -p 8000:8000 \
  -e HF_TOKEN="$HF_TOKEN" \
  docker.io/thousandml/cq:4bit-qwen38-flash-next-v1 \
  vllm serve thousandml/Qwen3.8-Flash-Next-CQ-4bit --quantization cq \
  --max-model-len 262144 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
```

On Windows with WSL2, add `-e VLLM_WSL2_ENABLE_PIN_MEMORY=1` after `--gpus all`.

Or with Training Factory installed (`./install.sh`):

```bash
vllm serve thousandml/Qwen3.8-Flash-Next-CQ-4bit --quantization cq \
  --max-model-len 262144 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
```

The API is OpenAI-compatible:

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "thousandml/Qwen3.8-Flash-Next-CQ-4bit",
  "messages": [{"role": "user", "content": "Name three primary colors."}],
  "max_tokens": 300
}'
```

## Fine-tuning

GCMP fine-tuning doesn't support this model yet: the trainer can't load the CQ n-gram embedding table. It's planned. For a model you can fine-tune today, see [Qwen3.8-27B CQ 4-bit](https://huggingface.co/thousandml/Qwen3.8-27B-CQ-4bit).

## License

The weights are a quantized version of Qwen3.8-Flash-Next, and their use is governed by the Apache 2.0 license; see the [original model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). Training Factory and its compiled CQ and GCMP components are covered by the [Training Factory license](https://github.com/thousandml/training-factory/blob/main/LICENSE.md). The native kernels need a ThousandML license check, which is free during early access.

Questions and feedback: [GitHub issues](https://github.com/thousandml/training-factory/issues) or contact@thousandml.com.
