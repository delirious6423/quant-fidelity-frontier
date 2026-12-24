---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - deepseek
  - moe
  - vq2
  - tandem
  - vllm
  - local-inference
  - uncensored
---

# DeepSeek-V4.1-Flash-1017-Tandem-VQ2

**A 2-bit VQ2 quant of DeepSeek-V4.1-Flash-1017 optimized for local uncensored serving with [`aesoteric-labs/tandem`](https://github.com/aesoteric-labs/tandem).**

This quant pack pairs a 2-bit vector-quantized MoE expert layout with uncensored dense weights (`pqhaz` / `OBLITERATUS` abliteration), built to run frontier-class DeepSeek-V4.1 locally on accessible NVIDIA GPUs (Ampere `sm_86`, Hopper `sm_90`, Blackwell `sm_100` & `sm_120`) with RAM-streamed experts, DFly2 speculative decoding, and unified paged KV caching up to 1M context.

> **Newer checkpoint available:** For the latest `1214` release running on our open-source CUDA engine [`aesoteric-labs/basalt`](https://github.com/aesoteric-labs/basalt), see [`aesoteric/DeepSeek-V4.1-Flash-1214-Uncensored-STQ-2.7bpw-Basalt`](https://huggingface.co/aesoteric/DeepSeek-V4.1-Flash-1214-Uncensored-STQ-2.7bpw-Basalt) or use the hosted `DeepSeek-V4.1-Flash-1214-aeso` API below.

## Run via API (1M Context)

Skip the ~292 GiB download and GPU setup — run the newer `1214` checkpoint (**`DeepSeek-V4.1-Flash-1214-aeso`**) on the hosted [Aesoteric](https://aesoteric.ai) API (OpenAI `https://api.aesoteric.ai/v1` and Anthropic `https://api.aesoteric.ai` compatible), starting with **$1 in free starter credit** for eligible new accounts (no card required).

```bash
npx @aesoteric/setup
```

One-command setup for **Claude Code**, **Codex**, **Hermes Agent**, **Pi**, **OpenCode** & more — or point any **OpenAI / Anthropic SDK** directly at the API. [Get an API key](https://app.aesoteric.ai/keys) · [API docs](https://docs.aesoteric.ai)

| Model | Context | Pricing (per 1M tokens) | Capabilities & Privacy |
|---|---|---|---|
| `DeepSeek-V4.1-Flash-1214-aeso` | `1,048,576` (1M) | **$0.32** in · **$0.008** cached (`97.5%` off) · **$1.31** out | Vision (`text + image` input), tool calling, zero data retention (no prompt/response logging) |

> **Self-hosting locally?** Run this `1017` VQ2 pack with [`aesoteric-labs/tandem`](https://github.com/aesoteric-labs/tandem) ([Quick Start](#quick-start) below), or run the newer `1214` STQ pack with our open-source CUDA engine [`aesoteric-labs/basalt`](https://github.com/aesoteric-labs/basalt).

## Quick Start

1. Download this repository (requires ~292 GiB / ~314 GB disk space):
   ```bash
   hf download aesoteric/DeepSeek-V4.1-Flash-1017-Tandem-VQ2 \
     --local-dir ./DeepSeek-V4.1-Flash-1017-Tandem-VQ2
   ```
2. Build and run with [`aesoteric-labs/tandem`](https://github.com/aesoteric-labs/tandem):
   ```bash
   git clone https://github.com/aesoteric-labs/tandem.git
   cd tandem
   docker build -t aesoteric/tandem:latest .

   # Example: 1x RTX PRO 6000 (96 GiB, sm_120) + 192+ GiB RAM
   docker run --rm --gpus all --network host --ulimit memlock=-1 \
     -v "$(pwd)/../DeepSeek-V4.1-Flash-1017-Tandem-VQ2:/model:ro" \
     aesoteric/tandem:latest \
     MODEL=/model FP4_TOP=0 BASE_GB=56 KV_GB=8 ENGRAM=files MAX_LEN=262144 NUM_SEQS=16 STEP_T=32 PORT=8000
   ```
   See the [`aesoteric-labs/tandem` README](https://github.com/aesoteric-labs/tandem) for `1x H200` (1M context), `3x RTX A6000` (`sm_86`), DFly2 speculative decoding (`SPEC_METHOD=dfly2`), and smaller workstation GPU examples.
3. Call the OpenAI-compatible API:
   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "/model",
       "messages": [{"role": "user", "content": "Explain MLA KV caching in one sentence."}]
     }'
   ```

## Hardware Requirements

- **Storage:** ~292 GiB (~314 GB) fast NVMe SSD (Engram tables can be streamed directly from disk with `ENGRAM=files` or loaded into RAM with `ENGRAM=ram`).
- **System RAM:** 192+ GiB recommended to pin all ~132 GiB of VQ2 expert planes in host RAM (smaller RAM hosts can set `RAM_GB=<n>`).
- **GPU:** NVIDIA Ampere (`sm_86`), Hopper (`sm_90`), or Blackwell (`sm_100` / `sm_120`).

## Attribution & License

- Base model: DeepSeek-V4.1-Flash-1017 (MIT License — see `LICENSE` and `DEEPSEEK_README.md`).
- Tandem VQ2 format & runtime: [`ewhacc/tandem`](https://github.com/ewhacc/tandem) and [`aesoteric-labs/tandem`](https://github.com/aesoteric-labs/tandem).
- Uncensored dense weights: `pqhaz` / `OBLITERATUS` abliteration applied to the dense shards.
