---
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
pipeline_tag: text-generation
tags:
- analog-ic-layout
- eda
- sky130
- fp8
- tsumiki
- code-generation
- arxiv:2612.03056
---

# TSUMIKI-27B (v2, Standalone Block-FP8) — Analog IC Layout Model

Standalone merged **128×128 Block-FP8 (`float8_e4m3fn`)** release of **TSUMIKI-27B (v2)** (`keio-csg/tsumiki-27b-lora` merged into `Qwen/Qwen3.8-27B` in fp32 and quantized to native `Qwen3.8-27B-FP8` block-FP8 format). Serves out-of-the-box with a single `vllm serve` command — **no `--enable-lora` required** and only **`27.64 GiB`** of model weight VRAM (runs comfortably on a single 32–96 GB GPU!).

- **Paper (arXiv):** https://arxiv.org/abs/2612.03056
- **Project Page:** https://keio-csg.github.io/tsumiki/
- **Demo (Pre-Compiled Showcase):** https://huggingface.co/spaces/keio-csg/tsumiki-demo
- **Code, API v1.0, Verifier & 195-Task SKY130 Benchmark:** https://github.com/Keio-CSG/tsumiki
- **BF16 LoRA Adapter:** [`keio-csg/tsumiki-27b-lora`](https://huggingface.co/keio-csg/tsumiki-27b-lora)
- **Compact Single-GPU 9B LoRA Variant:** [`keio-csg/tsumiki-9b-lora`](https://huggingface.co/keio-csg/tsumiki-9b-lora)
- **Base Model:** `Qwen/Qwen3.8-27B`
- **Quantization:** Fine-grained 128×128 Block-FP8 (`e4m3`, dynamic activations; 407 quantized linear layers, 27.64 GiB loaded weights)
- **License:** Apache-2.0

## Open SKY130 Benchmark Comparison (Zero Family Overlap)

All models receive the identical unified TSUMIKI API v1.0 prompt, API documentation, task JSON, and **4-run × ≤5-round** budget under the independent GDS-only verifier (Magic DRC + Netgen LVS + structural/constraint/density signoff, plus ngspice post-layout RC-PEX on the RC-PEX track):

| Model | Deployment | Easy (108)<br>best-of-4 | Medium (36)<br>best-of-4 | RC-PEX (20)<br>best-of-4 | Pooled (164)<br>Single-Run | Pooled (164)<br>best-of-4 | Hard (16)<br>Hier. best-of-4 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Greedy-Row (Same Router) | Local (Non-LLM) | 38/108 (35.2%) | 10/36 (27.8%) | 6/20 (30.0%) | 216/656 (32.9%) | 54/164 (32.9%) | 0/16 (0.0%) |
| `claude-haiku` | Cloud API | 75/108 (69.4%) | 25/36 (69.4%) | 14/20 (70.0%) | 347/656 (52.9%) | 114/164 (69.5%) | 3/16 (18.8%) |
| `gpt-6.1-terra` (med) | Cloud API | 101/108 (93.5%) | 34/36 (94.4%) | **19/20 (95.0%)** | 519/656 (79.1%) | 154/164 (93.9%) | 10/16 (62.5%) |
| `gpt-6.1-sol` (med) | Cloud API | **103/108 (95.4%)** | **35/36 (97.2%)** | **19/20 (95.0%)** | **583/656 (88.9%)** | **157/164 (95.7%)** | **15/16 (93.8%)** |
| [`TSUMIKI-9B (v2)`](https://huggingface.co/keio-csg/tsumiki-9b-lora) | Local (1 GPU) | 75/108 (69.4%) | 28/36 (77.8%) | 15/20 (75.0%) | 341/656 (52.0%) | 118/164 (72.0%) | 11/16 (68.8%) |
| **TSUMIKI-27B (v2)** | **Local (1 GPU FP8 / 2 GPU BF16)** | **103/108 (95.4%)** | 34/36 (94.4%) | 18/20 (90.0%) | 473/656 (72.1%) | 155/164 (94.5%) | **13/16 (81.2%)** |

### FP8 Verification & Measured Throughput (1× NVIDIA RTX PRO 6000 Blackwell)

- **FP8 Canary-48 Parity (`1×5`, `repair_only`, `0` infra):** Standalone `tsumiki-27b-fp8` achieves **`33/48 (68.8%)`** (`28/40` leaf + `5/8` RC-PEX, **`84.6%`** post-exec pass rate) with **zero quantization degradation** vs. BF16 `TSUMIKI-27B (v2)`.
- **Loaded Model Weight VRAM:** **`27.64 GiB`** (5.3 s load time; leaves 50+ GiB for KV cache on a 96 GB GPU or fits cleanly on a single 32–48 GB GPU).
- **Measured Generation Speed (1× GPU, `max-model-len 16384`):**
  - Single-stream (`1` request): **`34.8 tok/s`**
  - Batched (`4` concurrent requests): **`102.8 tok/s` aggregate** (`25.7 tok/s` per stream)

## Quickstart (1-Command Standalone vLLM on 1 GPU)

```bash
vllm serve keio-csg/tsumiki-27b-fp8 \
  --language-model-only \
  --max-model-len 16384
```

Then run the open SKY130 evaluation harness from https://github.com/Keio-CSG/tsumiki (recommended `--thinking-mode repair_only` for repair rounds):

```bash
python eval/eval_vllm.py \
  --tasks-json benchmarks/easy_108.json \
  --base-url http://127.0.0.1:8000 \
  --model-name keio-csg/tsumiki-27b-fp8 \
  --thinking-mode repair_only
```

## Citation

```bibtex
@article{yoshioka2026tsumiki,
  title   = {TSUMIKI: Local Open-Weight LLMs for Analog IC Layout Behind the Foundry Firewall},
  author  = {Yoshioka, Kentaro},
  journal = {arXiv preprint arXiv:2612.03056},
  year    = {2026},
  url     = {https://keio-csg.github.io/tsumiki/}
}
```
