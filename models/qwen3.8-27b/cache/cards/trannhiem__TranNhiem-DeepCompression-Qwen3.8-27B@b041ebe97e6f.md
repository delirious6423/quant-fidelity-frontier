---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - qwen3.8
  - dense
  - hybrid-attention
  - nvfp4
  - fp8
  - gptq
  - compressed-tensors
  - mixed-precision
  - vllm
  - vision-language
  - reasoning
  - compressed
---


# 🧩 TranNhiem-DeepCompression-Qwen3.8-27B

<p align="center">
  <img src="assets/Collaborative-Deep-Compression.png" alt="Collaborative Deep Compression: pruning, clustering (weight sharing), low-bit quantization" width="90%">
  <br><sub>The full Collaborative Deep Compression pipeline (conceptual). This dense VLM release uses <b>ΔKL sensitivity-allocated mixed-precision quantization</b> (FP8 W8A8 attention + top-24 FP8 MLP + GPTQ v2 NVFP4 W4A4 MLP); pruning and clustering are not applied (see §3).</sub>
</p>

<p align="center">
  <b>Paper:</b> <i>Collaborative Deep Compression for Foundation Models</i> (link coming soon) ·
  <b>Base model:</b> <a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen3.8-27B</a> ·
  <b>Collection:</b> <a href="https://huggingface.co/collections/trannhiem/collaborative-deep-compression-models">Collaborative Deep Compression Models</a>
</p>

**53% smaller (52.0 GiB → 24.26 GiB), +43% single-stream decode, +36% batch-64 throughput, 1.60–1.68× tokens per joule — keeps 100% of vision performance (3/3 seeds above bf16), ≥ 99.5% on every core benchmark, and statistically lossless reasoning mode (`--think on`: −0.35 pp, `p = 0.34`, MATH-500 +1.20 pp).**

> ⚠️ **Format: `compressed-tensors` mixed-precision FP8 W8A8 + NVFP4 W4A4.** NVFP4 W4A4 is the native 4-bit format of NVIDIA **Blackwell** GPUs (B200 / GB200 / B300, RTX PRO 6000 Blackwell, DGX Spark GB10, GeForce RTX 50-series). Use vLLM ≥ 0.30.1 (`vllm-2026-Oct-02-nightly` or newer) with `VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel` and `--gpu-memory-utilization >= 0.50` (for hybrid Gated-DeltaNet Mamba cache blocks). All numbers on this card were measured on **GB200**; pre-Blackwell GPUs lack native FP4 tensor cores.

## 1. 📖 Model Introduction

This is **Qwen3.8-27B** (a 64-layer dense hybrid Gated-DeltaNet + full-attention vision-language and reasoning model) compressed with **Collaborative Deep Compression (CDC)**.

Across all 64 MLP layers, Qwen3.8-27B's multimodal `ΔKL = KL_NVFP4 − KL_FP8` sensitivity profile correlates strongly with Qwen3.6-27B (**Spearman ρ = 0.9353**, `p = 1.17 × 10⁻²⁹`, 20/24 top-layer overlap), confirming cross-generation transfer of our **G3 `v2_p999_dkl24`** mixed-precision recipe:

1. **FP8 W8A8 hybrid attention** (pillar C): all `self_attn` and Gated-DeltaNet `linear_attn` projections are quantized to **FP8 W8A8**.
2. **`ΔKL` top-24 FP8 MLP layers** (pillar C): the 24 MLP layers with the highest multimodal KL reduction (`ΔKL = KL_NVFP4 − KL_FP8`, layers `7, 10–13, 15–33`) stay in **FP8 W8A8**.
3. **GPTQ v2 `p99.9` NVFP4 MLP layers** (pillar C): the remaining 40 MLP layers are quantized to **NVFP4 W4A4** with hardware-group `actorder`, sequential error propagation, store-faithful block-scale search, and `p99.9` MLP-only activation clipping calibrated on mixed text + multimodal data.
4. **Unquantized precision guards**: the vision tower, embeddings, and `lm_head` stay in **bf16**.

## 2. 📋 Model Summary

| | |
|---|---|
| Base model | Qwen3.8-27B (`Qwen3_5ForConditionalGeneration`), text + image + video input, native reasoning mode |
| Architecture | Dense hybrid transformer, 64 decoder layers (Gated-DeltaNet `linear_attn` + full `self_attn`), hidden size 5,120, MLP intermediate size 17,408 |
| Precision | **Mixed precision (`compressed-tensors`)**: all attention (`self_attn` + `linear_attn`) and top-24 `ΔKL` MLP layers (`7, 10–13, 15–33`) **FP8 W8A8**; remaining 40 MLP layers **NVFP4 W4A4** (GPTQ v2 + `p99.9`); vision tower, embeddings, and `lm_head` **bf16** |
| Size on disk | **24.26 GiB** (bf16 base: 52.0 GiB, **−53.3% / 2.14× smaller**; −16.5% vs. 29.07 GiB all-FP8) |
| Serving | vLLM ≥ 0.30.1 (native Blackwell NVFP4 + CUTLASS FP8); measured on GB200 |

## 3. 🔬 Deep Compression Method

| Pillar | Stage | Applied here | What it did |
|---|---|---|---|
| A | Pruning-aware compression | ❌ | Not applied (24.26 GiB already achieves 2.14× compression at bf16 parity) |
| B | Clustering-aware compression | ❌ | Not applied (hardware Blackwell NVFP4/FP8 Tensor Cores deliver higher throughput) |
| C | Quantization-aware compression | ✅ | FP8 W8A8 hybrid attention + top-24 `ΔKL` FP8 MLP + 40-layer GPTQ v2 `p99.9` NVFP4 MLP |
| D | Serving | ✅ | Native Blackwell vLLM NVFP4 + CUTLASS FP8 path (`FlashInferFP8ScaledMMLinearKernel` disabled) |

**Why `ΔKL` matters (3-tier precision physics).** On early vision-fusion layers (`L00–L12`), FP8 already incurs `kl_mm = 0.29–0.35` (nearly equal to NVFP4 `0.32–0.37`), whereas on mid-layers (`L16–L32`) FP8 collapses KL sharply (`0.187 → 0.010`, peaking at `ΔKL_mm = +0.101` at `L24`). Ranking FP8 upgrades by `ΔKL = KL_NVFP4 − KL_FP8` directs the FP8 budget exactly where FP8 eliminates quantization error.

## 4. 📊 Evaluation Results

### Eight-benchmark retention (3 calibration seeds, thinking disabled)

Accuracy (%) on the same vLLM 0.30.1rc1 serving stack with `enable_thinking=False`. This model's row is the original bf16 score plus the mean paired change across 3 distinct calibration seeds (`s0`, `s1`, `s2`; 6/6 safetensors shards verified distinct). This release uploads seed 0.

**This model retains ≥ 99.5% on every benchmark across text, image, and video, with all 3 calibration seeds passing the −0.50 pp MMLU gate and finishing above bf16 on Vision.**

| | MMLU | AI2D | ChartQA | MMBench | MMMU | MMStar | OCRBench | MVBench (video) |
|---|---|---|---|---|---|---|---|---|
| Original bf16 model | 83.25 | 84.97 | 88.04 | 90.46 | 59.44 | 65.87 | 87.40 | 72.89 |
| **This model (3-seed mean)** | 82.97 | 85.16 | 88.24 | 90.46 | 61.48 | 66.87 | 87.00 | 72.93 |
| **Performance retained** | **99.7%** | **100.2%** | **100.2%** | **100.0%** | **103.4%** | **101.5%** | **99.5%** | **100.1%** |

Retained = this model's score ÷ the original's score. Values above 100% are within evaluation noise (~1 pp): treat them as "no measurable loss", not as an improvement.

Detailed change vs. the original bf16 base on the same serving stack (percentage points, mean ± s.d. over 3 calibration seeds):

| MMLU | AI2D | ChartQA | MMBench | MMMU | MMStar | OCRBench | MVBench (video) |
|---|---|---|---|---|---|---|---|
| −0.28 ± 0.18 | +0.18 ± 0.38 | +0.20 ± 0.29 | +0.00 ± 0.60 | +2.04 ± 1.06 | +1.00 ± 0.53 | −0.40 ± 0.46 | +0.04 ± 0.69 |

- Image-6 mean delta is **+0.50 ± 0.18 pp** and Vision-7 mean delta is **+0.44 ± 0.26 pp** (3/3 calibration seeds above bf16).

### Paired reasoning-mode evaluation (`--think on`, `max_new_tokens = 8192`, `n = 4,319`)

Paired greedy `--think on` evaluation against Qwen3.8-27B bf16 on the exact same vLLM nightly server (`max_model_len = 16384`, `0` errors across all 4,319 items):

| Benchmark | `n` | bf16 | **This model (24.26 GiB)** | Paired Δ | Exact McNemar `p` | Mean Tokens (`bf16 / comp`) |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 1,319 | 96.59% | 95.91% | −0.68 pp | 0.1628 (n.s.) | 504 / 530 |
| **MATH-500** | 500 | 94.20% | **95.40%** | **+1.20 pp** | 0.2379 (n.s.) | 1,438 / 1,439 |
| MMLU-Pro | 1,500 | 82.40% | 82.07% | −0.33 pp | 0.7140 (n.s.) | 1,722 / 1,710 |
| MathVista | 1,000 | 84.70% | 84.00% | −0.70 pp | 0.3817 (n.s.) | 1,407 / 1,431 |
| **Overall** | **4,319** | **88.63%** | **88.28%** | **−0.35 pp** | **0.3419 (n.s.)** | — |

Zero statistically significant degradations across all four reasoning benchmarks (`p ≥ 0.16`) and zero chain-of-thought length inflation.

## 5. ⚡ Efficiency

One GB200 GPU, tensor-parallel 1, vLLM 0.30.1rc1 nightly, CUDA graphs ON, median of 3 single-tenant runs with per-GPU board power measurement.

| Workload | Batch | bf16 `b1 / batch` (tok/s) | **This model `b1 / batch` (tok/s)** | Speedup (`b1 / batch`) | TTFT / ITL (ms) | Power (W) | **Energy (`tok/J`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `text` (4096 max len) | 64 | 91.7 / 3,616 | **131.2 / 4,917** | **+43.1% / +36.0%** | 84.3→62.4 / 10.33→7.19 | 862 → **733** | 4.20 → **6.71 (1.60×)** |
| `mm_image` (image VQA) | 16 | 90.0 / 888 | **123.1 / 1,189** | **+36.8% / +33.9%** | 88.5→174.0 / 10.50→6.82 | 816 → **651** | 1.09 → **1.83 (1.68×)** |

## 6. 🚀 Deployment

```bash
pip install "vllm>=0.30.1"
VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel \
  vllm serve trannhiem/TranNhiem-DeepCompression-Qwen3.8-27B \
  --max-model-len 16384 --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image": 32, "video": 1}'
```

- **Hardware:** native NVFP4 W4A4 + FP8 W8A8 requires an NVIDIA Blackwell GPU (B200 / GB200 / B300, RTX PRO 6000 Blackwell, DGX Spark GB10, RTX 50-series). Measured on GB200 only.
- **FP8 kernel flag:** always set `VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel` for CUTLASS FP8 GEMM parity.
- **Hybrid Mamba cache note:** keep `--gpu-memory-utilization >= 0.50` so Gated-DeltaNet Mamba cache blocks exceed `max_num_seqs`.
- **Keep async scheduling on** (the default).

## 7. 💻 Usage

Qwen3.8 enables reasoning traces by default. Keep default thinking on for math/reasoning tasks (`max_tokens >= 8192`), or pass `enable_thinking: False` for fast direct answers.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="trannhiem/TranNhiem-DeepCompression-Qwen3.8-27B",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/document.png"}},
        {"type": "text", "text": "Extract the key figures from this document and verify the totals."},
    ]}],
    max_tokens=8192,
)
print(resp.choices[0].message.content)
```

## 8. ⚠️ Limitations

- All speed and energy measurements were taken on one GPU architecture (NVIDIA GB200) with vLLM 0.30.1rc1 nightly. Results on other Blackwell GPUs or serving stacks will differ.
- Pre-Blackwell GPUs (Hopper, Ada, Ampere) lack native FP4 tensor cores.
- On `mm_image`, batched TTFT increased relative to bf16 (88.5 → 174.0 ms) even as decode ITL dropped −35% and overall energy efficiency rose 1.68×; image encoder remains in bf16.
- Accuracy is reported on 8 core benchmarks (thinking off, 3 calibration seeds) plus 4 paired reasoning benchmarks (`--think on`, `n = 4,319`). The model was not re-evaluated for safety beyond the base model.

## 9. 📜 License

Apache-2.0, inherited from the base model ([license](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE)).
This is a modified version of Qwen3.8-27B: hybrid attention and the top-24 `ΔKL` MLP layers are quantized to FP8 W8A8, and the remaining 40 MLP layers are quantized to NVFP4 W4A4 (GPTQ v2); vision tower, embeddings, and `lm_head` remain in bf16.

## 10. 📝 Citation

```bibtex
@article{cdc2026,
  title  = {Collaborative Deep Compression for Foundation Models},
  author = {Tran, Van Nhiem},
  year   = {2026},
  note   = {Paper link coming soon}
}
```

## 11. 📬 Contact

**Trần Nhiệm** · rick.tvn@foxconn.com · WhatsApp: +886 934 311751
