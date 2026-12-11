---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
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

**An uncensored 2-bit VQ2 quant of DeepSeek-V4.1-Flash-1017 optimized for local single-GPU and workstation serving with [`aesoteric-labs/tandem`](https://github.com/aesoteric-labs/tandem).**

This pack pairs a 2-bit vector-quantized MoE expert layout with dense-layer uncensored weights (`pqhaz` / `OBLITERATUS` abliteration), designed to run frontier-class DeepSeek-V4.1 locally on accessible NVIDIA GPUs (Ampere `sm_86`, Hopper `sm_90`, Blackwell `sm_100` & `sm_120`) with RAM-streamed experts and unified paged KV caching up to 1M context.

> This quant and [`aesoteric-labs/tandem`](https://github.com/aesoteric-labs/tandem) are local-serving builds closely related to the inference stack behind [Aesoteric](https://aesoteric.ai). Want instant 1M-context unrestricted API access without downloading 292 GB or provisioning GPUs? Try [aesoteric.ai](https://aesoteric.ai).

## Quick Start

1. Download this repository (requires ~292 GB disk space):
   ```bash
   hf download aesoteric/DeepSeek-V4.1-Flash-1017-Tandem-VQ2 --local-dir ./DeepSeek-V4.1-Flash-1017-Tandem-VQ2
   ```
2. Build and run with [`aesoteric-labs/tandem`](https://github.com/aesoteric-labs/tandem):
   ```bash
   git clone https://github.com/aesoteric-labs/tandem.git
   cd tandem
   docker build -t aesoteric/tandem:latest .

   # Example: 1x 96 GiB GPU (RTX PRO 6000) + 214 GiB RAM
   docker run --rm --gpus all --network host --ulimit memlock=-1 \
     -v "$(pwd)/../DeepSeek-V4.1-Flash-1017-Tandem-VQ2:/model:ro" \
     aesoteric/tandem:latest \
     MODEL=/model FP4_TOP=0 BASE_GB=56 KV_GB=8 ENGRAM=files MAX_LEN=262144 NUM_SEQS=16 STEP_T=32 PORT=8000
   ```
   See the [`aesoteric-labs/tandem` README](https://github.com/aesoteric-labs/tandem) for `1x H200` (`BASE_GB=90 KV_GB=12 MAX_LEN=1048576`), `3x RTX A6000` (`sm_86`), and smaller workstation GPU examples.

## Hardware Requirements

- **Storage:** ~292 GB fast NVMe SSD (Engram tables can be streamed directly from disk with `ENGRAM=files` or loaded into RAM with `ENGRAM=ram`).
- **System RAM:** 192+ GiB recommended to pin all 132.45 GiB of VQ2 expert planes in host RAM (smaller RAM hosts can set `RAM_GB=<n>`).
- **GPU:** NVIDIA Ampere (`sm_86`), Hopper (`sm_90`), or Blackwell (`sm_100` / `sm_120`).

## Attribution & License

- Base model: DeepSeek-V4.1-Flash-1017 (MIT License — see `LICENSE` and `DEEPSEEK_README.md`).
- Tandem VQ2 format & runtime: [`ewhacc/tandem`](https://github.com/ewhacc/tandem) and [`aesoteric-labs/tandem`](https://github.com/aesoteric-labs/tandem).
- Uncensored dense weights: `pqhaz` / `OBLITERATUS` abliteration applied to the dense shards.
