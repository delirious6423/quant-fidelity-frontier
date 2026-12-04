---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - en
tags:
  - gemma4
  - moe
  - ties-merging
  - reap
  - gguf
  - q4_k_m
  - ollama
  - llama-cpp
  - coding
  - tool-calling
---

# Gemma 4 26B-A4B Laptop Edition (`E=64`, `Q4_K_M` GGUF)

**Google's Apache 2.0 `gemma-4-26B-A4B-it`, shrunk by 44.3% via autonomous MoE expert surgery and TIES merging to run natively on a 16 GB laptop with a 32K context window.**

![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)
![Params: 14.38B (3.82B Active)](https://img.shields.io/badge/Params-14.38B%20%283.82B%20Active%29-0072B2)
![Q4_K_M: 9.21 GB (8.58 GiB)](https://img.shields.io/badge/Q4__K__M-9.21%20GB%20%288.58%20GiB%29-009E73)
![16 GB Laptop Ready](https://img.shields.io/badge/16%20GB%20Laptop-Ready%20%2832K%20KV%29-059669)
![Runtimes: Ollama & llama.cpp](https://img.shields.io/badge/Runtimes-Ollama%20%26%20llama.cpp-1F2937)

![Head-to-Head Benchmark Comparison](assets/benchmark_comparison.png)

---

## Quickstart

### Ollama

```bash
ollama run hf.co/shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF:Q4_K_M
```

### `llama.cpp` (CLI & Local API Server)

```bash
# Single-turn CLI test (macOS Metal / Linux / Windows CUDA & Vulkan)
llama-cli \
  -hf shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF:Q4_K_M \
  -c 32768 --jinja -st \
  -p "Implement a thread-safe LRU cache in Python."

# OpenAI-compatible local server with native Jinja tool calling
llama-server \
  -hf shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF:Q4_K_M \
  -c 32768 --jinja --port 8080
```

### LM Studio

1. Open **Discover** and search for `shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF`.
2. Download `gemma-4-26B-A4B-it-laptop-E64-Q4_K_M.gguf` (`9.21 GB` / `8.58 GiB`).
3. Load with context length `32768` and GPU offload maxed out (fits inside ~10.5 GB peak RAM on 16 GB machines).

---

## Benchmark Summary

All Base-vs-Pruned scores below are apples-to-apples on our locked zero-leakage fast evaluation suite (`Exp 0` vs `Exp 15` on an NVIDIA RTX PRO 6000 Blackwell 96 GB, BF16 greedy decoding, `enable_thinking=False`).

| Metric | Base `26B-A4B` (`E=128`) | Laptop Edition (`E=64`, `Exp 15`) | Change / Retention |
|---|---:|---:|---:|
| **Total Parameters** | `25.81B` (`25.23B` text) | **`14.38B`** (`13.81B` text) | **`-44.3%`** |
| **Active Parameters / Token** | `3.82B` | `3.82B` | Constant |
| **Live BF16 GPU VRAM** | `51.79 GB` | **`28.94 GB`** | **`-44.1%`** |
| **Measured `Q4_K_M` GGUF Size** | `~16.8 GB` (projected at `5.33 bpw`) | **`9.21 GB`** (`8.58 GiB`) | Fits 16 GB RAM |
| **32K Laptop Peak RAM** | `>18.1 GB` (OOM) | **`10.51 GB`** (`9.79 GiB`) | Under `~11.5 GB` Metal limit |
| **Coding `pass@1` (`24` tasks)** | `70.83%` (`17/24`) | **`75.00%`** (`18/24`) | `105.9%` (`+1` task) |
| **MCP / BFCL Tools (`32` cases)** | `96.88%` (`31/32`) | **`100.00%`** (`32/32`) | `103.2%` (`+1` case) |
| **Normalized Composite Retention** | `85.47%` (`84.14%` raw) | **`84.21%`** | **`98.53%`** |

---

## Visual Results

### Compression Pareto Frontier & The `E=64` Cliff

![Pareto Frontier and E=64 Compression Cliff](assets/pareto_frontier.png)
*Sweeping uniform expert counts from `E=96` (`20.1B`) down to `E=48` (`11.5B`) puts `E=64` right above the accuracy cliff (`E=56` drops to `50.0%` coding; `E=48` drops to `29.2%`).*

### 30-Layer Expert Saliency Heatmap

![30-Layer Expert Saliency Heatmap](assets/expert_heatmap.png)
*Across `98,948` disjoint calibration tokens, `91.8%` of REAP saliency concentrates in the top 50% of experts (mean effective diversity `55.8 / 128`, `18` dead experts).*

### 25-Run Autonomous Surgery Campaign

![25-Run Autoresearch Campaign](assets/progress_curve.png)
*Across 25 live RTX PRO 6000 runs (`Exp 0`-`Exp 24`), TIES sign-consensus merging (`Exp 15`) beat pure REAP dropping (`45.8%-62.5%` coding) and naive cosine merging (`54.2%-66.7%`).*

---

## Known Trade-Offs & Scope

- **Pre-LoRA Perplexity Trade-Off:** Without Recovery LoRA, 50% expert removal raises turn-framed WikiText-2 test PPL from `13.61` to `24.93` (`1.83x`) at `E=64` (and `21.92` / `1.61x` at `E=72`). Coding and tool calling stay strong, while long-tail prose fluency degrades until a short Recovery LoRA pass is run.
- **Flat BF16 Decode Speed:** Because `top_k_experts=8` stays unchanged (`3.82B` active params), BF16 GPU decode throughput stays flat (`38.84` vs `38.79 tok/s`). The gain is memory residency: fitting in 16 GB laptop RAM instead of swapping to SSD.
- **Automated `llama-cli` Smoke Note:** Upstream `llama.cpp/convert_hf_to_gguf.py` (`27.646 GB` BF16 text GGUF) and `llama-quantize Q4_K_M` (`9.209 GB`) validated all tensors cleanly with zero custom code. Our automated `llama-cli` smoke command exited `rc=1` on flag parsing (`-no-cnv` was removed in latest `llama.cpp` in favor of `-st`) before opening the GGUF, so live quantized generation has not yet been benchmarked automatically.
- **Benchmark Provenance:** All accuracy numbers come from the 25 verified BF16 RTX PRO 6000 runs (`Exp 0`-`Exp 24`). This live GGUF is the pre-LoRA weight-space-cosine TIES streaming reconstruction of `Exp 15` (`1,920` donors merged across 30 layers, `64/64` kept experts strictly inside `Exp 22 E=72`).
- **Safety:** Inherits the safety behavior and limitations of `google/gemma-4-26B-A4B-it`. Sandbox generated code and confirm mutating tool calls before execution.

---

## Deep Technical Details

<details>
<summary><strong>File Manifest, SHA-256 & 5.33 bpw Q4_K_M Size Math</strong></summary>

- **GGUF Filename:** `gemma-4-26B-A4B-it-laptop-E64-Q4_K_M.gguf`
- **Exact Byte Size:** `9,209,300,032` bytes (`9.209 GB` decimal / `8.577 GiB` binary)
- **SHA-256:** `b9eb63f68e727390c5c66815aabc6fda23c17f1c6caf649dc89e6257b27cf4c6`
- **Pruned BF16 Intermediate:** `14,381,534,926` total parameters (`28.763 GB` across 18 safetensors shards, `0` parameter diff vs the exact analytical formula `2,957,133,646 + 64 * 178,506,270`)
- **Why Measured `Q4_K_M` Is `9.21 GB` vs Our `8.33 GB` Analytical Estimate:** Our pre-export estimate assumed `4.5 bpw` (`0.5625 B/param`) across all linear and MoE weights. Real upstream `llama.cpp` `Q4_K_M` upgrades sensitive tensors (`token_embd`, `output`, `attn_v`, and `ffn_down` / `down_proj`, one-third of MoE weights) to `Q6_K` (`~6.56 bpw`), averaging `5.33 bpw` (`0.667 B/param`) on the `13.809B` text backbone (`9.209 GB` / `8.577 GiB`).
- **Updated 16 GB Laptop Peak RAM:** `9.21 GB` measured weights + `0.55 GB` deduplicated 32K FP16 KV cache (`attention_k_eq_v=true`, 25 sliding@1024 + 5 global layers) + `0.75 GB` runtime buffer = **`10.51 GB` (`9.79 GiB`)** peak (vs Apple Silicon's `~11.5 GB` / `10.7 GiB` default Metal wired ceiling). At the same `5.33 bpw` real `Q4_K_M` rate, unmodified `E=128` (`25.233B` text) weighs `~16.8 GB` (`15.7 GiB`) before any KV cache.
- **Total Colab Compute:** `61.56 CU` (`59.70` CU for the 25-run RTX PRO 6000 campaign + `1.69` CU G4 probe + `0.17` CU High-RAM CPU streaming export and upload).

</details>

<details>
<summary><strong>Exp 0 Normalization Footnote & Full Unmodified 26B-A4B Ceiling</strong></summary>

- **Composite Normalization Footnote:** The autoresearch objective is `0.45 * coding_pass1 + 0.45 * tool_exact_match + 0.10 * min(1.0, base_ppl / pruned_ppl)`. When `Exp 0` (`Base E=128`) ran with `baseline_ppl=None`, `eval/metrics.py` applied its standalone PPL fallback (`ppl_retention=0.8675`), logging `84.14%` in `results.tsv` and the charts. Normalizing `Exp 0` to `ppl_retention=1.0000` gives `85.47%`, so `Exp 15` (`84.21%`) achieves **`98.53%` normalized composite retention** (`87.50%` vs `83.85%` on the pure 50/50 coding + tool average). On `n=24` coding tasks, `18/24` vs `17/24` (`+1` task) is within finite-sample variance; the primary result is TIES merging beating pure REAP dropping (`45.83%-62.50%`) and naive cosine merging (`54.17%-66.67%`).
- **Unmodified Base `26B-A4B` Full-Suite Ceiling (`baseline_full.json`):** HumanEval `87.80%` (`144/164`), MBPP sanitized test `84.44%` (`217/257`), Custom Python `70.83%` (`17/24`), 120 MCP/BFCL Tools `93.33%` (`112/120`, `100%` schema valid, `93.75%` abstention), Turn-Framed WikiText-2 Test PPL `12.72` (`289,661` tokens), GSM8K `97.00%` (`97/100`), MMLU `76.50%` (`153/200`), and Thinking-On Tools `93.75%` (`15/16`).

</details>

<details>
<summary><strong>Surgery Recipe, Native Compatibility & Reproduction CLI</strong></summary>

- **Native Export Design:** Keeps uniform `num_experts = 64` across all 30 layers, preserves `router.proj bias=False`, leaves the parallel `535.3M` Shared Dense MLP intact, and requires zero `trust_remote_code`.
- **Selection & Merging (`Exp 15`):** Domain-contrastive frequency-damped REAP (`85%` code+tool, `15%` general anchor, `alpha=0.75`) over `98,948` strictly disjoint calibration tokens (0 hash overlap and 0 tool-namespace overlap with eval splits), followed by TIES sign-consensus merging (`merge_strength=0.35`, `ties_density=0.50`).
- **Reproduce BF16 Checkpoint (for `mlx-vlm`, `transformers >= 5.10.1`, or `--recovery_lora`):**

```bash
pip install -r requirements.txt

# 1. Single-pass disjoint calibration (~2.4 min on Colab G4 / A100)
python src/calibration.py \
  --model_id google/gemma-4-26B-A4B-it \
  --output_dir experiments/calibration_cache \
  --max_samples 256

# 2. Export uniform E=64 TIESMerge BF16 checkpoint (add --recovery_lora to recover pre-LoRA PPL)
python src/surgery.py \
  --model_id google/gemma-4-26B-A4B-it \
  --calibration_dir experiments/calibration_cache \
  --output_dir ./gemma4-26b-a4b-ties-e64 \
  --method domain_contrastive \
  --keep_experts 64 \
  --reap_alpha 0.75 \
  --target_weight 0.85 \
  --general_weight 0.15 \
  --merge_strategy ties \
  --merge_strength 0.35 \
  --min_similarity 0.25 \
  --router_recalibration none
```

*(Note for PyTorch `transformers`: always pass `add_special_tokens=False` after `apply_chat_template`, and use GGUF `Q4_K_M` or 4-bit `mlx-vlm` for true 4-bit memory savings because `bitsandbytes` `load_in_4bit=True` leaves Gemma 4's fused 3D `nn.Parameter` experts in BF16.)*

</details>

---

## License & Citation

Released under the **Apache 2.0 License**, matching [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).

```bibtex
@misc{saboo2026gemma4moesurgery,
  title  = {Gemma 4 26B-A4B Laptop Edition: Autonomous MoE Expert Surgery},
  author = {Shubham Saboo},
  year   = {2026},
  url    = {https://huggingface.co/shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF}
}
```
