---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
library_name: exllamav3
pipeline_tag: image-text-to-text
tags:
  - exl3
  - exllamav3
  - quantization
  - deepseek
  - engram
  - warpgrid
---

# DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw

A **3.07 bpw** standard integer **EXL3** quantization of [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).

## Model Overview

- **Format:** Standard integer EXL3 (`3.07 bpw`), **0** 2-bit tensors and **0** half-bit tensors
- **Size:** `207.68 GiB` total across **41** `.safetensors` shards
- **Built-in Components:** Includes the built-in **3-layer EXL3 MTP/DSpark** draft head (`4-bit`) and **Vision encoder** (`6-bit`)
- **Runtime Compatibility:** Native support in [**WarpGrid**](https://github.com/cglab-public/warpgrid), **ExLlamaV3**, and **TensorFold**

## Verified Quality Metrics

### Exact Logit Fidelity (Engram-ON, 65,536 tokens)

Evaluated directly against the BF16 reference with Engram enabled:

| Split | BF16 PPL | Quant PPL | ΔPPL | KL(BF16 ‖ Q) | Top-1 Agreement |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 2.300 | 2.333 | +0.033 | **0.04115** | **94.86%** |
| **Code** | 2.670 | 2.660 | -0.010 | **0.01206** | **96.31%** |
| **Math** | 1.503 | 1.516 | +0.013 | **0.03075** | **97.07%** |
| **WikiText-2** | 2.895 | 2.995 | +0.100 | **0.07406** | **91.82%** |

### Live Benchmark Suite (`gbench` on 2× NVIDIA DGX Spark with WarpGrid)

| Benchmark | Score |
| :--- | ---: |
| **IFEVAL** (`avg@3`) | **98.0%** |
| **AMC_AIME** (`avg@3`) | **73.33%** |
| **CRUXEVAL** | **98.0%** |
| **HumanEval** | **94.5%** |
| **HumanEval+** | **91.5%** |
| **LiveCodeBench** (`N=20`) | **71.43%** |

## Quickstart: WarpGrid on 2× NVIDIA DGX Spark

Runs at full **`8 × 300K` context** on **2× NVIDIA DGX Spark (256 GiB unified memory)** with:

- **Throughput:** `79–104 tok/s` single-user decode, `60.2 tok/s` @ 8 concurrent devs
- **Transport:** Dual-Rail RoCE RDMA (`TP=2`)
- **Features:** Built-in EXL3 DSpark speculative decoding, Engram, `64 GiB` async SSD KV spill, and `--cold-moe-pct 10` Profiled Cold-MoE NVMe offload

### 1. Download the model (on both nodes)

```bash
huggingface-cli download cglab-org/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw \
  --local-dir ./DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw
```

### 2. Launch with WarpGrid

Clone and build [WarpGrid](https://github.com/cglab-public/warpgrid) (`make -j ARCH=sm_121a`), then launch using `recipes/deepseek/dgx-spark-tp2.sh`:

```bash
# On Worker (Rank 1):
MODEL_DIR=./DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw \
  TP_RANK=1 TP_MASTER=<RANK0_IP>:29500 \
  ./recipes/deepseek/dgx-spark-tp2.sh

# On Master (Rank 0, serves OpenAI-compatible API):
MODEL_DIR=./DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw \
  TP_RANK=0 TP_MASTER=<RANK0_IP>:29500 \
  ./recipes/deepseek/dgx-spark-tp2.sh
```

The recipe configures Dual-Rail RoCE RDMA, built-in EXL3 DSpark speculative decoding, Engram, `64 GiB` async SSD spill, and `--cold-moe-pct 10` Profiled Cold-MoE NVMe offload for `8 × 300K` context out of the box.

## License

MIT License, inherited from [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
