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

# Gemma 4 26B-A4B Laptop Coding & MCP Specialist (`E=64`, `Q4_K_M` GGUF)

Carved out of Google's Apache 2.0 `gemma-4-26B-A4B-it` (`-44.3%` params) using training-free MoE pruning and TIES merging for `~$6` (`61.56` Colab CU). Runs live at **`30.4 tok/s`** and **`9.39 GB`** Metal memory at 32K context on a 16 GB Apple M1 Pro.

![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)
![Params: 14.38B (3.82B Active)](https://img.shields.io/badge/Params-14.38B%20%283.82B%20Active%29-0072B2)
![Q4_K_M: 9.21 GB (8.58 GiB)](https://img.shields.io/badge/Q4__K__M-9.21%20GB%20%288.58%20GiB%29-009E73)
![M1 Pro 16GB: 30.4 tok/s @ 32K](https://img.shields.io/badge/M1%20Pro%2016GB-30.4%20tok%2Fs%20@%2032K-059669)
![Runtimes: Ollama & llama.cpp](https://img.shields.io/badge/Runtimes-Ollama%20%26%20llama.cpp-1F2937)

> **Intended Use:** Built specifically for **local coding and tool-grounded MCP agent workflows**, not general world-knowledge Q&A. Calibration weighted coding and MCP tool calling at 85% (15% general prose) and cut `128 -> 64` routed experts while keeping the **535M Shared Dense MLP** intact. That keeps smooth Gemma 4 fluency and `93.75%` MCP tool calling (`100%` valid schemas), while dropping long-tail factual experts. Outside coding and tools, it produces fluent, confident wrong answers (matching our `13.61 -> 24.93` WikiText-2 PPL rise). Pair factual queries with MCP tools or RAG, or re-run `src/calibration.py` with a balanced corpus or `E=72` if you need an all-rounder.

![Head-to-Head Benchmark Comparison](assets/benchmark_comparison.png)

---

## Quickstart

### Ollama

```bash
ollama run hf.co/shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF:Q4_K_M
```

### `llama.cpp`

```bash
# Single-turn CLI run (macOS Metal / Linux / Windows CUDA & Vulkan)
llama-cli \
  -hf shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF:Q4_K_M \
  -c 32768 --jinja -st \
  -p "Implement a thread-safe LRU cache in Python."

# Local OpenAI-compatible API server with native Jinja tool calling
llama-server \
  -hf shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF:Q4_K_M \
  -c 32768 --jinja --port 8080
```

### LM Studio

1. Open **Discover** and search for `shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF`.
2. Download `gemma-4-26B-A4B-it-laptop-E64-Q4_K_M.gguf` (`9.21 GB` / `8.58 GiB`).
3. Load with context length `32768` and full GPU offload (tested at `9.39 GB` Metal footprint on a 16 GB M1 Pro, 0 OOM).

---

## Benchmarks

All runs use the same locked fast eval suite (`24` sandboxed Python tasks + `32` native Gemma 4 MCP/BFCL tool cases, greedy decoding, `enable_thinking=False`). BF16 runs were measured on an NVIDIA RTX PRO 6000 (96 GB). Live `Q4_K_M` scores were measured on this exact `.gguf` on a **16 GB Apple M1 Pro at 32K context** (`llama-server -ngl 99 -c 32768 --jinja`).

| Metric | Base `26B-A4B` BF16 (`E=128`) | `TIESMerge` BF16 (`E=64`, `Exp 15`) | **Live `Q4_K_M` on 16 GB M1 Pro (`32K`)** |
|---|---:|---:|---:|
| **Total Parameters** | `25.81B` (`25.23B` text) | `14.38B` (`-44.3%`) | **`14.38B`** (`13.81B` text GGUF) |
| **Active Parameters / Token** | `3.82B` | `3.82B` | `3.82B` |
| **Memory** | `51.79 GB` VRAM (`~16.8 GB` Q4 proj.) | `28.94 GB` VRAM (`-44.1%`) | **`9.21 GB` disk / `9.39 GB` Metal peak** (`10.31 GB` CLI RSS, 0 OOM) |
| **Speed** | `38.84 tok/s` (RTX PRO 6000) | `38.79 tok/s` (RTX PRO 6000) | **`30.43 tok/s` decode / `279.87 tok/s` prefill** |
| **MCP / BFCL Tools (`32` cases)** | `96.88%` (`31/32`) | `100.00%` (`32/32`) | **`93.75%` (`30/32`, `96.8%` of Base; `100%` schema & abstention)** |
| **Python Coding `pass@1` (`24` tasks)** | `70.83%` (`17/24`) | `75.00%` (`18/24`) | **`58.33%` (`14/24`, `82.4%` of Base)**\* |

*\*On-device `Q4_K_M` coding breakdown (`14` passed, `5` `syntax_error`, `3` `assertion_error`, `2` `runtime_error`): all `8` syntax/assertion misses hit `max_new_tokens=512` (4-bit quantization plus weight-space-cosine streaming merge vs activation-cosine BF16 `Exp 15`), while the `2` runtime errors came from local macOS Python 3.9 rejecting PEP 604 `X | None` type hints (Colab ran Python 3.13). Raw `14/24 = 58.33%` is reported as-is.*

---

## Charts

![Pareto Frontier and E=64 Compression Cliff](assets/pareto_frontier.png)
*Compression Pareto curve from `E=96` (`20.1B`) down to `E=48` (`11.5B`). `E=64` sits right above the accuracy cliff (`E=56`: `50.0%` coding; `E=48`: `29.2%`).*

![30-Layer Expert Saliency Heatmap](assets/expert_heatmap.png)
*Across `98,948` disjoint calibration tokens, `91.8%` of REAP saliency sits in the top 50% of experts (mean effective diversity `55.8 / 128`, `18` dead experts).*

![25-Run Autoresearch Campaign](assets/progress_curve.png)
*All 25 live RTX PRO 6000 runs (`Exp 0`-`Exp 24`). TIES sign-consensus merging (`Exp 15`) beat pure REAP dropping (`45.8%-62.5%` coding) and naive cosine merging (`54.2%-66.7%`).*

---

## Trade-Offs

- **Fluent hallucinations on trivia (`13.61 -> 24.93` PPL):** Evicting 50% of routed experts under `85/15` coding/MCP calibration removes long-tail factual memory while the untouched 535M Shared Dense MLP keeps prose smooth. Use MCP tools or RAG for facts, or re-calibrate with a balanced mix or `E=72` (plus `--recovery_lora`) for general chat.
- **BF16 (`75.0%`) vs. live `Q4_K_M` (`58.3%`) coding gap:** This GGUF is the pre-LoRA weight-space-cosine TIES streaming build of `Exp 15` (`1,920` donors merged across 30 layers, `64/64` kept experts inside `Exp 22 E=72`). Activation-cosine BF16 export and `--recovery_lora` are ready in the repo to close that gap.
- **Flat server speed, real laptop fit:** Because `top_k_experts=8` stays unchanged (`3.82B` active params), BF16 server speed stays flat (`38.84` vs `38.79 tok/s`). On a 16 GB laptop, the payoff is running cleanly in unified RAM (`30.4 tok/s`, `9.39 GB` peak, 0 swaps) instead of OOMing.
- **Safety:** Inherits the safety behavior of `google/gemma-4-26B-A4B-it`. Sandbox generated code and review mutating tool calls before running them.

---

## Technical Details

<details>
<summary><strong>File Info, SHA-256, 5.33 bpw Math & 3-Prompt M1 Pro Smoke Log</strong></summary>

- **GGUF File:** `gemma-4-26B-A4B-it-laptop-E64-Q4_K_M.gguf`
- **Exact Size:** `9,209,300,032` bytes (`9.209 GB` decimal / `8.577 GiB` binary)
- **SHA-256:** `b9eb63f68e727390c5c66815aabc6fda23c17f1c6caf649dc89e6257b27cf4c6`
- **Pruned BF16 Intermediate:** `14,381,534,926` total parameters (`28.763 GB` across 18 safetensors shards, `0` diff vs `2,957,133,646 + 64 * 178,506,270`)
- **Why real `Q4_K_M` is `9.21 GB` (`5.33 bpw`):** Upstream `llama.cpp` `Q4_K_M` upgrades `token_embd`, `output`, `attn_v`, and `ffn_down` (`down_proj`, one-third of MoE weights) to `Q6_K` (`~6.56 bpw`), averaging `5.33 bpw` on the `13.809B` text backbone. Unmodified `E=128` (`25.233B` text) at `5.33 bpw` would weigh `~16.8 GB` (`15.7 GiB`) before any KV cache.
- **3-Prompt 32K Smoke Test (`llama-cli -ngl 99 -c 32768 --jinja` on 16 GB M1 Pro):** Valid thread-safe Python `LRUCache` (`31.0 tok/s`), exact multi-step math `52.5 mph` in thinking-off and thinking-on modes (`31.2 tok/s`), exact JSON (`30.8 tok/s`), clean thinking-on trace (`29.9-31.8 tok/s`), `10.31 GB` (`9.60 GiB`) CLI peak RSS, `0` swaps.
- **Total Colab Compute:** `61.56 CU` (`~$6`: `59.70` CU for 25 RTX PRO 6000 runs + `1.69` CU G4 probe + `0.17` CU High-RAM CPU streaming export and upload).

</details>

<details>
<summary><strong>Exp 0 Normalization Note & Full Base 26B-A4B Numbers</strong></summary>

- **Composite normalization:** The objective is `0.45 * coding_pass1 + 0.45 * tool_exact_match + 0.10 * min(1.0, base_ppl / pruned_ppl)`. When `Exp 0` (`Base E=128`) ran with `baseline_ppl=None`, `eval/metrics.py` used its standalone PPL fallback (`ppl_retention=0.8675`), logging `84.14%` in `results.tsv` and the charts. Normalizing `Exp 0` to `ppl_retention=1.0` gives `85.47%`, so BF16 `Exp 15` (`84.21%`) keeps **`98.53%`** of the base composite score (`87.50%` vs `83.85%` on the 50/50 coding + tool average).
- **Unmodified Base `26B-A4B` full-suite reference (`baseline_full.json`):** HumanEval `87.80%` (`144/164`), MBPP sanitized test `84.44%` (`217/257`), Custom Python `70.83%` (`17/24`), 120 MCP/BFCL Tools `93.33%` (`112/120`, `100%` schema valid, `93.75%` abstention), Turn-Framed WikiText-2 Test PPL `12.72` (`289,661` tokens), GSM8K `97.00%` (`97/100`), MMLU `76.50%` (`153/200`), and Thinking-On Tools `93.75%` (`15/16`).

</details>

<details>
<summary><strong>Surgery Recipe & Reproduction CLI</strong></summary>

- **Native compatibility:** Uniform `num_experts = 64` across all 30 layers, `router.proj bias=False`, 535.3M Shared Dense MLP untouched, zero `trust_remote_code`.
- **Recipe (`Exp 15`):** Domain-contrastive frequency-damped REAP (`85%` code+tool, `15%` general, `alpha=0.75`) over `98,948` disjoint calibration tokens (0 hash and 0 tool-namespace overlap with eval), followed by TIES sign-consensus merging (`merge_strength=0.35`, `ties_density=0.50`).
- **Build BF16 checkpoint locally (for `mlx-vlm`, `transformers >= 5.10.1`, or `--recovery_lora`):**

```bash
pip install -r requirements.txt

python src/calibration.py \
  --model_id google/gemma-4-26B-A4B-it \
  --output_dir experiments/calibration_cache \
  --max_samples 256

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

*Note for PyTorch `transformers`: pass `add_special_tokens=False` after `apply_chat_template`. Use GGUF `Q4_K_M` or 4-bit `mlx-vlm` instead of `bitsandbytes` `load_in_4bit=True` (which leaves Gemma 4's fused 3D `nn.Parameter` experts in BF16).*

</details>

---

## License & Citation

Released under the **Apache 2.0 License**, matching [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).

```bibtex
@misc{saboo2026gemma4moesurgery,
  title  = {Carving a 16 GB Laptop Coding Model Out of Gemma 4 26B-A4B},
  author = {Shubham Saboo},
  year   = {2026},
  url    = {https://huggingface.co/shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF}
}
```
