---
base_model:
  - ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
license: mit
quantized_by: V3sr
tags:
  - gguf
  - llama.cpp
  - chonk.cpp
  - qwen35moe
  - moe
  - imatrix
  - mtp
  - 24gb-gpu
  - 16gb-gpu
---

**Powered by [chonk.cpp v2.0](https://github.com/V3sr/chonk.cpp)** (drop in llama.cpp replacement) | [Releases & Installers](https://github.com/V3sr/chonk.cpp/releases) | [NemoChonk 95B Pack](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF) | [Cascade 3 30B Pack](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF)

# Ornith-1.5-35B-A3B-chonk-GGUF

Calibrated, stock `llama.cpp` compatible GGUF quantizations of [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (35.5B total, 3B active `qwen35moe` architecture with integrated MTP layer). Every file in this repository passed our strict WikiText 2 KL divergence gate (`<= 0.050` mean KLD vs BF16).

## Precision Protection and Calibration

Standard `Q4_K_M` quantization on Ornith 1.5 (`0.058` KLD) degrades sensitive linear attention (SSM), full attention, and shared expert tensors. The `F16p` SKUs keep all SSM projections, attention projections, shared experts, nextn projection, token embeddings, and the language model head in **F16** (with routers in FP32), while the compact 24 GB full GPU `Q4_K_M-Q8p` SKU (`22.00 GiB`) keeps SSM/linear attention gates and `nextn.eh_proj` in **F16** and full attention, shared experts, embeddings, and LM head in **Q8_0**, and calibrates routed experts using a WikiText 2 importance matrix (MTP nextn layer included). For multimodal image inputs, pair any file here with the official `mmproj-Ornith-1.5-35B-BF16.gguf` from [ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF).

## Verified Quantization Ladder (`<= 0.050` KLD Gate)

Measured on WikiText 2 test (`8 x 512` tokens) against `ornith-ai/Ornith-1.5-35B-A3B-GGUF/Ornith-1.5-35B-BF16.gguf`. Full machine readable receipts are included in `ornith15_receipt.json`.

| File | Size | Mean KLD vs BF16 | WikiText 2 PPL | Same Top 1 | Recommended Target |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf` | `22.00 GiB` | `0.043806 +/- 0.002584` | `7.5588` (base `7.4591`) | `90.73%` | Compact 24 GB full GPU + 16K KV (Q4_K_M + Q5_K down + F16 SSM + Q8_0 dense/attn/shared) |
| `Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf` | `24.63 GiB` | `0.039918 +/- 0.002468` | `7.5156` (base `7.5397`) | `91.08%` | Balanced 24 GB chonk cached or 32 GB full GPU (Q4_K_M + Q6_K down + F16 trunk) |
| `Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf` | `26.52 GiB` | `0.028103 +/- 0.001635` | `7.4863` (base `7.5397`) | `93.48%` | High precision 32 GB full GPU or 24 GB chonk cached (Q5_K_M + F16 trunk) |
| `Ornith-1.5-35B-A3B-Q6_K-F16p.gguf` | `29.91 GiB` | `0.023866 +/- 0.001739` | `7.5554` (base `7.5397`) | `93.97%` | Near lossless 6 bit (Q6_K + F16 trunk, 48 GB+ or 24 GB chonk cached) |

## Quickstart With `chonk.cpp` v2.0

Every GGUF in this repository loads directly in stock `llama.cpp`, LM Studio, Ollama, and [chonk.cpp](https://github.com/V3sr/chonk.cpp). Because `qwen35moe` is a Tier 1B broadened architecture in `chonk.cpp` v2.0, consumer 16 GB and 24 GB NVIDIA GPUs gain dynamic VRAM expert caching, compute buffer borrowing, and continuous batching out of the box.

### One-Line Launch (`chonk_launch.py`)

```bash
python chonk_launch.py -m models/Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf --ctx 16384
```

### Direct `llama-server` Launch (24 GB GPU With Dynamic Expert Cache)

```bash
LD_LIBRARY_PATH="$PWD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
./bin/llama-server -m models/Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf \
  -c 16384 -ngl 99 -cmoe --moe-cache-mib 12288 -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --host 127.0.0.1 --port 8080
```

On 32 GB+ GPUs (RTX 5090 / A6000 / PRO 6000), omit the CPU offload and MoE cache flags to run fully VRAM resident.

## SHA-256 Checksums

| File | Exact Bytes | SHA-256 |
| :--- | ---: | :--- |
| `Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf` | `23,624,382,752` | `298a253b6ed3672f808ea463bab088f95be8349964d692697a1dfffc8db65ae9` |
| `Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf` | `26,441,709,856` | `95fbbee26ebffe2bb5b1d730b6c6e71dcb6c0e0fbefdab4f3779c583d7c0c3bc` |
| `Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf` | `28,480,141,600` | `4f3bd717988360f091a9aafdf71ec1a62503748ad9cba72d35b5ae1100f3748b` |
| `Ornith-1.5-35B-A3B-Q6_K-F16p.gguf` | `32,116,603,168` | `74733f63f79e7ada3c33e0e766c583ed9b477a6265e24a330463864e2e91c1aa` |

## Accelerate This Model With chonk.cpp v2.0

1. Download the prebuilt Linux or Windows CUDA release from [github.com/V3sr/chonk.cpp/releases](https://github.com/V3sr/chonk.cpp/releases).
2. Browse the full V3sr quantized MoE catalog on [huggingface.co/V3sr](https://huggingface.co/V3sr).
3. If these verified quants helped your local setup, star [V3sr/chonk.cpp](https://github.com/V3sr/chonk.cpp) on GitHub.

## License and Attribution

- Base weights: [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (MIT).
- Quantization and calibration receipts by [V3sr](https://huggingface.co/V3sr) (MIT).
- Inference runtime: [chonk.cpp](https://github.com/V3sr/chonk.cpp/blob/main/LICENSE) (MIT).

## Community, Benchmarks & Contact

- **Runtime & release binaries:** [V3sr/chonk.cpp](https://github.com/V3sr/chonk.cpp)
- **Share your GPU / RAM / tok/s receipt:** [Community Benchmarks Discussion #18](https://github.com/V3sr/chonk.cpp/discussions/18)
- **Case study & architecture notes:** [v3sr.ca/work/chonk-cpp/](https://v3sr.ca/work/chonk-cpp/)
- **On-prem MoE bring-up, workstation benchmarks, or Day-0 packs:** <andy@v3sr.ca>
