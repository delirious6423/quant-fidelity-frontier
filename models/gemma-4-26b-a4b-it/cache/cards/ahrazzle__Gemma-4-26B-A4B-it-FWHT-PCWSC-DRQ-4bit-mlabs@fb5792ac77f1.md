---
language:
- en
- multilingual
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: transformers
tags:
- gemma4
- moe
- multimodal
- quantization
- fwht
- pc-wsc
- drq
- 4-bit
- 5-bit
- triton
- moissanite-labs
- gemma
- research-iteration
---

# Gemma-4-26B-A4B-it-FWHT-PCWSC-DRQ-4bit-mlabs

> **Research iteration** — usable checkpoint preserved for reproducibility; superseded by or distinct from our flagship consumer releases.

## In plain words

Moissanite Gemma-4-26B-A4B is a bit-packed 4-bit and 5-bit compressed copy of Google's Gemma 4 26B-A4B instruction model, a mixture-of-experts vision-language model with 26B parameters of which about 4B run per token. It is built from the upstream weights, keeping all routers, dense MLP projections, embeddings and norms in 16-bit while the expert weights go to 4 bits and attention and vision projections to 5 bits. It is for people who want the full multimodal model on a single 16 GB consumer GPU (14.5902 GiB resident), not as a new model or a reasoning benchmark. It loads through standard transformers with trust_remote_code=True and a bundled Triton kernel for fast decode. The honest trade-off: WikiText-2 perplexity is 58.8972 against 57.9034 for the 16-bit original, with 0.064847 KL divergence and 90.82% top-1 token agreement, and decode runs at 8.23 tok/s, 94.0% of the 16-bit 8.76 tok/s. The 12-prompt exact suite and the 12 high-resolution OCR tasks both score 12/12, matching the original.

| Quick read | Result |
| :--- | :--- |
| Base model | google/gemma-4-26B-A4B-it (mixture of experts, text and images) |
| Weight size | 4-bit experts, 5-bit attention and vision, 16-bit routers |
| GPU memory | 14.5902 GiB resident, 15.0461 GiB peak (3.29x smaller than 48.07 GiB) |
| Hardware needed | one 16 GB consumer GPU |
| Quality, WikiText-2 | 58.8972 perplexity vs 57.9034 for the 16-bit model |
| Token agreement | 0.064847 KL divergence, 90.82% top-1 match |
| Router replacement | 0.03828 (mean top-8 Jaccard 0.9329) |
| Prompt and OCR checks | 12/12 exact prompts, 12/12 OCR (same as 16-bit) |
| Decode speed on H200 | 8.23 tok/s Triton vs 3.34 tok/s PyTorch fallback |
| Licence | Apache 2.0 (Gemma 4 License) |

### What is new here, in simple terms

- **Online rotation (FWHT):** a rotation spreads each weight's outliers across many coordinates so 4 bits can hold them. Instead of rotating the weights and rounding back to 16-bit (which costs 0.006018 KL divergence and flips 1.641% of router choices), the model keeps the rotated weights and rotates each input in FP32 on the fly.
- **PC-WSC whitening:** before rounding, each weight matrix is rescaled by the statistics of its inputs, so the rounding error is judged in the space that matters to the network rather than in raw weight space.
- **DRQ refinement:** after rounding, values are nudged in small coordinated steps while a mixed objective of average error and worst-case error goes down, with a guard against calibration error growth. It cut the calibration error by 3.87% on experts and 4.18% on attention and vision.
- **Sensitivity-ranked precision:** routers, dense MLP projections, embeddings and norms stay at 16-bit because a tiny error there can send a token to the wrong expert, while the bulk of the weights carries the compression.
- **Fused Triton kernels:** dedicated GPU kernels multiply 4-bit and 5-bit weights against activations without unpacking them, giving 2.46x the plain PyTorch speed.

`Gemma-4-26B-A4B-it-FWHT-PCWSC-DRQ-4bit-mlabs` is a bit-packed, cold-verified multimodal checkpoint of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`) compressed from `48.07 GiB` (BF16) to **`14.5902 GiB` resident VRAM** (`15.0461 GiB` peak during 64-token autoregressive decode), bringing the full 26B-parameter (4B-active) MoE vision-language model onto a single 16 GB consumer GPU.

Rather than folding an orthogonal rotation back into BF16 weights before quantisation — which in our prior ablation injected a `0.006018` KL-divergence floor and flipped `1.641%` of MoE router selections — this release applies a Kronecker-factored blockwise Fast Walsh-Hadamard Transform (**Online-FWHT**) in FP32 directly on activations, paired with preconditioned weight-space whitening (**PC-WSC**, $a_{\mathrm{rel}} = 0.15$) and damping-refined quantisation (**DRQ**, $\beta = 0.10, \alpha = 0.30, 2$ rounds). Keeping the rotated activations and scale products in FP32 prevents 7-bit BF16 mantissa swamping when Gemma-4 outlier channels are spread across coordinates, while every sensitive structural component — all 30 MoE routers (`layer.router`), all 90 parallel dense MLP projections (`layer.mlp`), tied embeddings (`embed_tokens` / `lm_head`), and norms — stays in unquantised BF16/FP32.

## Architecture and Packing Layout

| Component | Count | Storage Format | Group Size | Online Rotation | Precision |
| :--- | ---: | :--- | ---: | :--- | :--- |
| MoE Experts (`gate_up_proj`, `down_proj`) | 30 layers (3,840 experts) | `FwhtAsymInt4Experts` (`uint8` 2×4-bit nibbles, `fp16` scales, `uint8` zeros, `int8` signs) | 128 | Kronecker FWHT (`2816=[2048,512,256]`, `704=[512,128,64]`) | 4-bit weights, FP32 online rotation, fused Triton W4A16 GEMV |
| Text Attention & Vision Projections | 305 linears | `FwhtAsymInt5Linear` (`uint8` 8×5-bit octets in 5 bytes, `fp16` scales, `uint8` zeros, `int8` signs) | 128 | Kronecker FWHT (`1152`, `2816`, `4096`, `4304`, `8192`) | 5-bit weights, FP32 online rotation, fused Triton W5A16 GEMV |
| MoE Routers (`layer.router.proj`) | 30 linears | Native `nn.Linear` | — | None | Unquantised BF16 |
| Parallel Dense MLPs (`layer.mlp.*`) | 90 linears | Native `nn.Linear` | — | None | Unquantised BF16 |
| Embeddings & Norms (`embed_tokens` / `lm_head`) | Tied (`max_diff = 0.0`) | Native `nn.Embedding` / RMSNorm | — | None | Unquantised BF16 / FP32 |

Calibration ran in a single forward pass over 16 disjoint WikiText-2 `validation` passages (`min_chars=900`, SHA-256 `6f5a04fa721d1344...`) and 16 synthetic natural-statistic images (`0` overlap with the held-out `test` split `024156d02f0c958d...` or the 12 high-resolution OCR/chart/table tasks). Across all layers, DRQ reduced the surrogate curvature objective by `3.87%` (mean calibration MSE `-2.91%`) on experts and `4.18%` (mean calibration MSE `-4.23%`) on attention and vision projections.

## Gemma Family Lineage

This checkpoint continues the [`ahrazzle/Gemma-*`](https://huggingface.co/ahrazzle) series, applying the Online-FWHT + PC-WSC+DRQ stack to Gemma-4's sparse 128-expert architecture:

| Repository | Base Model | Method / Role | Scope |
| :--- | :--- | :--- | :--- |
| **`ahrazzle/Gemma-4-26B-A4B-it-FWHT-PCWSC-DRQ-4bit-mlabs`** *(this release)* | `google/gemma-4-26B-A4B-it` | Online-FWHT + PC-WSC+DRQ 4-bit experts / 5-bit attn+vision + fused Triton W4A16/W5A16 | 14.59 GiB single-16GB-GPU MoE flagship |
| [`ahrazzle/Gemma-4-E4B-it-E8Y-PCWSC-C2-4.5bpw-mlabs`](https://huggingface.co/ahrazzle/Gemma-4-E4B-it-E8Y-PCWSC-C2-4.5bpw-mlabs) | `google/gemma-4-E4B-it` | E8 lattice + PC-WSC (`C2`) 4.5 bpw | Edge multimodal 4B |
| [`ahrazzle/Gemma-4-E2B-it-A16-BlockH4-CUDA-sm86-Native-mlabs`](https://huggingface.co/ahrazzle/Gemma-4-E2B-it-A16-BlockH4-CUDA-sm86-Native-mlabs) | `google/gemma-4-E2B-it` | Native bit-packed Form B | Edge multimodal 2B |
| [`ahrazzle/Gemma-4-E2B-it-A16-BlockH4-ZeroBackpropES-mlabs`](https://huggingface.co/ahrazzle/Gemma-4-E2B-it-A16-BlockH4-ZeroBackpropES-mlabs) | `google/gemma-4-E2B-it` | Form A quantised release | Edge multimodal 2B |
| [`ahrazzle/Gemma-4-31B-it-SLQW-v5-8GB-mlabs`](https://huggingface.co/ahrazzle/Gemma-4-31B-it-SLQW-v5-8GB-mlabs) | `google/gemma-4-31B-it` | Dense 31B quantised v2 | Dense 31B flagship |
| [`ahrazzle/Gemma-4-31B-it-OrthTriad-LoRA-GRPO-mlabs`](https://huggingface.co/ahrazzle/Gemma-4-31B-it-OrthTriad-LoRA-GRPO-mlabs) | `google/gemma-4-31B-it` | OrthTriad LoRA adapter | Dense 31B adapter |
| [`ahrazzle/Gemma-3-27B-it-A16-BG128-b560s16-4.5bpw-GGUF-mlabs`](https://huggingface.co/ahrazzle/Gemma-3-27B-it-A16-BG128-b560s16-4.5bpw-GGUF-mlabs) | `google/gemma-3-27b-it` | quant Hadamard 4.5 bpw | Prior-generation 27B |
| [`ahrazzle/Gemma-4-E4B-it-Hadamard-SECDED-KVCompression-v3-mlabs`](https://huggingface.co/ahrazzle/Gemma-4-E4B-it-Hadamard-SECDED-KVCompression-v3-mlabs) / [`2.0`](https://huggingface.co/ahrazzle/Gemma-4-E2B-it-A16-BlockH4-CUDA-sm86-v2-mlabs) / [`1.0`](https://huggingface.co/ahrazzle/Gemma-4-E2B-it-A16-BlockH4-CUDA-sm86-v1-mlabs) | Earlier Gemma series | Progressive quant iterations | Founding lineage |

## Cold Verification and Ablation Comparison

All evaluation metrics for this release were recorded in a **fresh Python subprocess** after freeing the build model (`32.0 MiB` residual) and reloading the 4 sharded safetensors from disk via `AutoModelForImageTextToText.from_pretrained(..., trust_remote_code=True)`.

The table below situates the cold-verified packed checkpoint alongside our prior Gemma-4-26B-A4B ablation suite (`Moissanite-Labs/quant`, same WikiText-2 `test` `min_chars=900` split). Earlier ablation rows ran in-memory fake-quantisation with FP32 scales and are tagged accordingly; this release stores genuine packed `uint8` weights with `float16` scales and `uint8` zero-points.

| Configuration | Storage | VRAM (GiB) | WT2 PPL (↓) | WT2 KLD vs BF16 (↓) | Router Repl. (↓) | Exact Prompts | High-Res OCR |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `BF16` baseline *(this run, PyTorch 2.6.0)* | Unquantised BF16 | 48.07 | 57.9034 | 0.000000 | 0.00000 | 12/12 | 12/12 |
| `BF16` baseline *(prior ablation)* | Unquantised BF16 | 48.07 | 57.6479 | 0.000000 | 0.00000 | 12/12 | 12/12 |
| `BF16` + FWHT fold-back identity *(prior ablation)* | Folded BF16 | 48.07 | 57.6591 | 0.006018 | 0.01641 | 12/12 | — |
| `4b RTN` experts + BF16 attn/vis *(in-memory fake-quant)* | Fake-quant FP32 sc | 16.83 | 58.5413 | 0.063327 | 0.04141 | 12/12 | — |
| `4b PC-WSC` unrotated + 5b attn/vis *(in-memory fake-quant)* | Fake-quant FP32 sc | 14.75 | 59.9378 | 0.071921 | 0.04010 | 12/12 | — |
| `4b PC-WSC+DRQ` unrotated + 5b attn/vis *(in-memory fake-quant)* | Fake-quant FP32 sc | 14.75 | 59.1153 | 0.073144 | 0.04323 | 12/12 | — |
| `4b Haar null` + PC-WSC+DRQ *(in-memory fake-quant)* | Fake-quant FP32 sc | 14.75 | 57.5265 | 0.064718 | 0.04505 | 12/12 | — |
| `4b Folded FWHT` + PC-WSC+DRQ *(in-memory fake-quant)* | Fake-quant FP32 sc | 14.75 | 59.0543 | 0.060035 | 0.03776 | 12/12 | 12/12 |
| **`Gemma-4-26B-A4B-it-FWHT-PCWSC-DRQ-4bit-mlabs` *(this release)*** | **Packed `uint8` + `fp16` sc (cold reload)** | **14.59** | **58.8972** | **0.064847** | **0.03828** | **12/12** | **12/12** |

A few points worth reading closely rather than glossing over:

- **Genuine packed storage vs fake-quantisation:** Relative to unrotated `PC-WSC+DRQ` (`KLD = 0.073144`, `PPL = 59.1153`), this cold-reloaded packed checkpoint lowers disjoint KLD by **`-11.34%`** (`0.064847`) and outperforms the in-memory folded-FWHT ablation on perplexity (`58.8972` vs `59.0543`) while preserving `90.82%` top-1 token agreement and cutting MoE router replacements to **`0.03828`** (`-15.0%` fewer flips than the Haar null's `0.04505`, `0.9329` mean top-8 Jaccard). Quantising scales to `float16` and zero-points to `uint8` inside the bit-packed checkpoint adds `+0.0048` KLD compared with the unshipped FP32-scale fake-quantisation prototype (`0.060035`), which we report plainly rather than hiding behind in-memory numbers.
- **Why `WT-NREM` and default `REM` are deliberately excluded:** Both candidate post-processing steps failed our falsification gates in the Gemma-4-26B-A4B ablation suite. Pre-quantisation `WT-NREM` at 3-bit RTN inflated disjoint KLD from `0.236694` to `0.494990` (`+109.13%`), dropping perplexity solely by over-softening the output distribution. Default baked `REM(0.15)` regressed disjoint KLD from `0.060035` to `0.062373` and increased adversarial hidden-state amplification from `6.175` to `8.087` (`+31%`). Neither transform is present in this checkpoint.

### Cold Subprocess & Triton Kernel Verification Summary

| Check | Result |
| :--- | :--- |
| Cold reload latency (`AutoModelForImageTextToText`, 4 shards, 2,108 tensors) | `5.10 s` (`0` meta tensors, `lm_head` tied `max_diff = 0.0`) |
| Resident VRAM / Decode peak VRAM (64-token KV cache) | `14.5902 GiB` / `15.0461 GiB` (`3.29×` smaller than `48.07 GiB` BF16) |
| Single-layer Triton vs PyTorch FP32 parity (`MoE L0`, `Attn Q0 K=2816`, `Vis K=4304`) | `max_abs = 0.000000`, `cos = 1.000000` (exact match) |
| Single-layer Triton vs PyTorch FP32 parity (`Attn O full K=8192`) | `max_abs = 0.003906` (1 BF16 ULP), `cos = 1.000000` |
| Full 30-layer cached M=1 decode parity (Triton vs PyTorch FP32) | `top1_match = True`, `cos = 0.99619` (`2` borderline MoE router tie-breaks across 30×128 experts) |
| Decode throughput (3 prompts × 64 new tokens, NVIDIA H200) | **`8.23 tok/s`** Triton W4A16/W5A16 vs `3.34 tok/s` PyTorch fallback (**`2.46×` speedup**, `94.0%` of BF16's `8.76 tok/s`) |
| Standalone `load_and_infer.py` smoke (`text` + `--image` OCR) | `RC = 0 / 0` (exact `"888"` and `"QX7492"`) |

## Real 10 Hz NVML Power and Energy Telemetry

Hardware board power was sampled at 10 Hz via `nvidia-ml-py` (`nvmlDeviceGetPowerUsage`, trapezoidal integration) on an NVIDIA H200 (driver `580.196.11`, `throttle_mask = 0x0`, `unknown_bits = 0x0`):

| Window | Tokens Measured | Wall Time (s) | Avg Power (`nvml_avg_power_w`) | Peak Power (W) | Energy / Token (`energy_j_per_tok`) | Efficiency (`energy_tok_per_j`) | Total Energy (`energy_wh_run`) | Effective Hz |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dedicated Triton decode (`3×64` gen) | 302 | 24.56 | 151.800 W | 189.159 W | 12.347302 J/tok | 0.0810 tok/J | 1.03580 Wh | 10.01 Hz |
| Full cold-verify suite (WT2 + prompts + OCR + decode) | 7,820 | 169.69 | 183.596 W | 232.977 W | 3.983897 J/tok | 0.2510 tok/J | 8.65391 Wh | 9.84 Hz |

> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits). Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz (trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, storage, and datacenter PUE overhead.

## Quickstart

Install the verified runtime dependencies (`transformers==5.27.1` with PyTorch + Triton + Pillow):

```bash
pip install "torch>=2.6.0" "transformers==5.27.1" "accelerate>=1.16.0" pillow safetensors sentencepiece protobuf
```

### Standard `transformers` Usage

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

repo_id = "ahrazzle/Gemma-4-26B-A4B-it-FWHT-PCWSC-DRQ-4bit-mlabs"
processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    repo_id,
    dtype=torch.bfloat16,
    trust_remote_code=True,
).to("cuda")
model.eval()

messages = [{"role": "user", "content": [{"type": "text", "text": "Compute 37 * 24. Reply with only the integer."}]}]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### Standalone CLI (`load_and_infer.py`)

```bash
hf download ahrazzle/Gemma-4-26B-A4B-it-FWHT-PCWSC-DRQ-4bit-mlabs --local-dir ./gemma4-26b-fwht
python3 ./gemma4-26b-fwht/load_and_infer.py \
  --model-path ./gemma4-26b-fwht \
  --prompt "Explain why an orthogonal transform reduces weight quantisation error in two sentences."

# Multimodal OCR / VQA
python3 ./gemma4-26b-fwht/load_and_infer.py \
  --model-path ./gemma4-26b-fwht \
  --image ./sample.png \
  --prompt "Read the serial code in this image and reply with only the code."
```

Set `GEMMA4_FWHT_DISABLE_TRITON=1` if you need to run on hardware without Triton support (falls back cleanly to exact FP32 PyTorch dequantisation).

## Integrity Verification and Receipts

Every file in this repository is covered by `SHA256SUMS`, and the full machine-readable verification telemetry (including disjoint split hashes, per-prompt throughput, router retention, and 10 Hz NVML samples) is shipped in `evaluation_receipt.json`:

```bash
cd ./gemma4-26b-fwht
sha256sum -c SHA256SUMS
```

## License and Attribution

This model is a post-training quantised derivative of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) by Google DeepMind (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`), distributed under the **Apache License 2.0** ([Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license)). See `LICENSE` and `NOTICE_UPSTREAM_LICENSE.txt` in this repository for full upstream attribution and derivative details.
