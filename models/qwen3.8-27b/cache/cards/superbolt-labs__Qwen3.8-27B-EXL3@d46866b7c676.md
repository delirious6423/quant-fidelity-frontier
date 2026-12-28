---
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
quantized_by: superbolt-labs
license: apache-2.0
pipeline_tag: text-generation
library_name: exllamav3
tags:
- exl3
- exllamav3
- qtip
- self-calibrated
- superbolt-dynamic
- kld-verified
- qwen3.8-27b
---

# Qwen3.8-27B · SuperBolt `EXL3-SC` Collection

Self-calibrated QTIP lattice `EXL3-SC` branches of **[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)** (Dense 27B, 64 layers), spanning **`2.50 bpw` to `4.00 bpw`** (`8.02 – 12.27 GiB` active GPU VRAM) with **`0.00596` Mean KLD** at `4.00 bpw`.

> **Model Family Collection:** Browse all SuperBolt `Qwen3.8-27B` formats together in the [SuperBolt Labs `Qwen3.8-27B` Collection](https://huggingface.co/collections/superbolt-labs/qwen38-27b-6b23acbd00fbf0c875b62ad4).

| Format Repository | Engine Target | Highlights |
|---|---|---|
| **[`superbolt-labs/Qwen3.8-27B-GGUF`](https://huggingface.co/superbolt-labs/Qwen3.8-27B-GGUF)** | `llama.cpp` / Ollama / LM Studio | 10 SuperBolt imatrix tiers (`SB-IQ1_M` – `SB-Q8_0`) + BF16 `mmproj` + 120-chunk GPU `imatrix` |
| **[`superbolt-labs/Qwen3.8-27B-EXL3`](https://huggingface.co/superbolt-labs/Qwen3.8-27B-EXL3)** | ExLlamaV3 / TabbyAPI / vLLM (`vllm-exl3-plugin`) / SGLang (`trellis-serve`) | 4 `EXL3-SC` branches (`2.50 – 4.00 bpw`, `8.02 – 12.27 GiB` VRAM) |

---

## Quality & In-Domain KLD Verification (vs. BF16 Reference)

Measured via `exllamav3/eval/qbench.py` against the native **`BF16` Reference** (`47.72 GiB` VRAM, ref PPL `1.6867`; BF16 noise floor `0.00009` KLD):

| Branch (`--revision`) | Weight BPW | GPU VRAM | Mean KLD | Median KLD | In-Domain PPL | Top-1% Match | Avail KV (`24G` / `32G` · Q8) | Tier |
|---|---:|---:|---:|---:|---:|---:|---|---|
| main (`4.00bpw_sc`) | `4.00` | `12.27 GiB` | **`0.00596`** | `0.00167` | `1.6978` | — | `10.2G` (`308K`) / `18.2G` (`549K`) | `PLATINUM` |
| `3.50bpw` | `3.50` | `10.86 GiB` | **`0.01079`** | `0.00306` | `1.7046` | — | `11.6G` (`350K`) / `19.6G` (`591K`) | `PLATINUM` |
| `3.00bpw` | `3.00` | `9.44 GiB` | **`0.02118`** | `0.00608` | `1.7259` | — | `13.1G` (`393K`) / `21.1G` (`634K`) | `PLATINUM` |
| `2.50bpw` | `2.50` | `8.02 GiB` | **`0.04561`** | `0.01326` | `1.7729` | — | `14.5G` (`436K`) / `22.5G` (`677K`) | `GOLD` |

> **KV Cache Math (Q8_0 KV):** 16 full-attention GQA layers (48 linear/SSM layers use fixed recurrent state) (`34.00 KiB/tok` in `Q8_0` KV; `64.00 KiB/tok` BF16, `18.00 KiB/tok` Q4_0). Native single-request context cap is `256K`; larger token totals reflect total pooled KV capacity across concurrent streams.

---

## Quick Start

### ExLlamaV3 / TabbyAPI (Native · Recommended)
```bash
pip install -U "huggingface_hub[hf_xet]"
HF_XET_HIGH_PERFORMANCE=1 hf download superbolt-labs/Qwen3.8-27B-EXL3 --local-dir ./Qwen3.8-27B-EXL3-4.00bpw
# Or choose another branch: --revision 3.50bpw | 3.00bpw | 2.50bpw
python examples/chat.py -m ./Qwen3.8-27B-EXL3-4.00bpw -cs 65536 -cq 4
```

### vLLM (`yeasah/vllm-exl3-plugin` · Community Plugin, NVIDIA sm_80+)
```bash
git clone --recurse-submodules https://github.com/yeasah/vllm-exl3-plugin
cd vllm-exl3-plugin && ./install.sh
vllm serve superbolt-labs/Qwen3.8-27B-EXL3 --kv-cache-dtype fp8
```

### SGLang (`sybil-solutions/trellis-serve` · Community Plugin)
```bash
git clone https://github.com/sybil-solutions/trellis-serve
cd trellis-serve && docker build -f cuda/docker/Dockerfile.dev -t sglang-exl3:dev .
python3 -m sglang.launch_server \
  --model-path ./Qwen3.8-27B-EXL3-4.00bpw \
  --quantization exl3 \
  --kv-cache-dtype fp8_e4m3 \
  --port 8000
```
