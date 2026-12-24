---
license: mit
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash-1017
  - florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - deepseek
  - moe
  - basalt
  - stq
  - blackwell
  - hopper
  - local-inference
  - uncensored
---

# DeepSeek-V4.1-Flash-1017-Basalt-STQ

**A 2.14 bpw STQ-FullLoopCoda `.basalt` quant of DeepSeek-V4.1-Flash-1017 optimized for local uncensored serving on NVIDIA Hopper & Blackwell GPUs with [`aesoteric-labs/basalt`](https://github.com/aesoteric-labs/basalt).**

This single-file `.basalt` pack (`DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt`, ~279 GiB / ~299 GB) is built on top of [`florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt) with uncensored dense weights ([`pqhaz/DeepSeek-V4.1-Flash-1017-heretic`](https://huggingface.co/pqhaz/DeepSeek-V4.1-Flash-1017-heretic) / `OBLITERATUS` abliteration) patched in-place, enabling fast single-GPU local inference with unified KV pooling, vision, tool calling, and OpenAI/Anthropic-compatible APIs. Looking for the original non-abliterated STQ `.basalt` variants (1.75 bpw, FullLoopCoda, 2.75 bpw)? See [`florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt).

> **Newer checkpoint available:** For the latest `1214` release (2.724 bpw STQ, Ampere/Hopper/Blackwell, optional FP32 `--proj-edit`), see [`aesoteric/DeepSeek-V4.1-Flash-1214-Uncensored-STQ-2.7bpw-Basalt`](https://huggingface.co/aesoteric/DeepSeek-V4.1-Flash-1214-Uncensored-STQ-2.7bpw-Basalt) or use the hosted `DeepSeek-V4.1-Flash-1214-aeso` API below.

## Run via API (1M Context)

Skip the ~279 GiB download and GPU setup — run the newer `1214` checkpoint (**`DeepSeek-V4.1-Flash-1214-aeso`**) on the hosted [Aesoteric](https://aesoteric.ai) API (OpenAI `https://api.aesoteric.ai/v1` and Anthropic `https://api.aesoteric.ai` compatible), starting with **$1 in free starter credit** for eligible new accounts (no card required).

```bash
npx @aesoteric/setup
```

One-command setup for **Claude Code**, **Codex**, **Hermes Agent**, **Pi**, **OpenCode** & more — or point any **OpenAI / Anthropic SDK** directly at the API. [Get an API key](https://app.aesoteric.ai/keys) · [API docs](https://docs.aesoteric.ai)

| Model | Context | Pricing (per 1M tokens) | Capabilities & Privacy |
|---|---|---|---|
| `DeepSeek-V4.1-Flash-1214-aeso` | `1,048,576` (1M) | **$0.32** in · **$0.008** cached (`97.5%` off) · **$1.31** out | Vision (`text + image` input), tool calling, zero data retention (no prompt/response logging) |

> **Self-hosting locally?** Powered by our open-source CUDA inference engine [`aesoteric-labs/basalt`](https://github.com/aesoteric-labs/basalt) — see [Quick Start](#quick-start) below.

## Quick Start

1. Download the `.basalt` pack (~279 GiB / ~299 GB):
   ```bash
   hf download aesoteric/DeepSeek-V4.1-Flash-1017-Basalt-STQ \
     DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt --local-dir .
   ```
2. Build [`aesoteric-labs/basalt`](https://github.com/aesoteric-labs/basalt) (add `-DCMAKE_CUDA_ARCHITECTURES=90` for Hopper H200 or `100` for Blackwell B200; x86-64 defaults to `120` for RTX PRO 6000 / RTX 5090):
   ```bash
   git clone https://github.com/aesoteric-labs/basalt.git && cd basalt
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=deepseek41
   cmake --build build
   pip install -r requirements.txt
   ```
3. Serve the pack:
   ```bash
   bin/basalt serve ../DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt \
     --alias deepseek-v4.1-flash \
     --kv fp8 \
     --max-context 262144 \
     --max-running 8 \
     --host 127.0.0.1 \
     --port 8000
   ```
4. Call the OpenAI-compatible API (Anthropic Messages API is also supported):
   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "deepseek-v4.1-flash",
       "messages": [{"role": "user", "content": "Explain unified KV pooling in one sentence."}]
     }'
   ```

## Hardware Requirements

- **GPU:** NVIDIA Hopper (`sm_90a` — H200) or Blackwell (`sm_100a` — B200, `sm_120` — RTX PRO 6000 / RTX 5090, or `sm_121` — DGX/RTX Spark).
- **Memory:** ~146 GiB combined VRAM + host RAM keeps all active weights in memory with zero SSD spill (e.g., 96 GiB RTX PRO 6000 + 192+ GiB RAM, or 141 GiB H200 + 192+ GiB RAM).
- **Storage:** ~279 GiB (~299 GB) fast NVMe SSD.

## Attribution & License

Distributed under the MIT License (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full upstream attribution).

- **Base model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT License).
- **Upstream STQ-FullLoopCoda `.basalt` pack:** [`florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt) (MIT License — original non-abliterated STQ packs).
- **Calibrated STQ (Sushi Trellis Quant) routed experts:** [`beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw`](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw), [`beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw`](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw), and [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (MIT License).
- **Non-expert backbone & Q5_K Engram:** [`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (Dynamic V3.1 UD-Q2_K_XL, MIT License).
- **Basalt format & runtime:** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`aesoteric-labs/basalt`](https://github.com/aesoteric-labs/basalt) (MIT License).
- **Uncensored dense weights:** [`pqhaz/DeepSeek-V4.1-Flash-1017-heretic`](https://huggingface.co/pqhaz/DeepSeek-V4.1-Flash-1017-heretic) (`OBLITERATUS` abliteration patched in-place into the dense sections).
