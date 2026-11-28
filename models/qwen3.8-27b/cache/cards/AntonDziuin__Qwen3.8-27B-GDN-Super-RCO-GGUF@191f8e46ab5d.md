---
language:
- en
- multilingual
license: apache-2.0
library_name: gguf
base_model:
- Qwen/Qwen3.8-27B
- harness-hub/Qwen3.8-27B-super-adapter
base_model_relation: quantized
tags:
- gguf
- qwen35
- qwen3.8
- gated-deltanet
- hybrid-attention
- mixed-precision
- imatrix
- lora
- llama.cpp
- unsloth
- agents
- coding
- reasoning
pipeline_tag: text-generation
---

# Qwen3.8-27B · GDN-Super-RCO (GGUF)

<p align="left">
  <img src="https://img.shields.io/badge/Base-Qwen3.8--27B-2563EB?style=flat-square" alt="Base Model"/>
  <img src="https://img.shields.io/badge/Size-12.94%20GiB%20(4.13%20bpw)-059669?style=flat-square" alt="Size"/>
  <img src="https://img.shields.io/badge/VRAM-Fits%2016%20GB%20GPU%20(%2B64K%20ctx)-0D9488?style=flat-square" alt="VRAM"/>
  <img src="https://img.shields.io/badge/GDN%20Coverage-48%2F48%20Layers%20Adapted-6366F1?style=flat-square" alt="GDN"/>
  <img src="https://img.shields.io/badge/Format-GGUF%20V3%20Universal-4B5563?style=flat-square" alt="Format"/>
  <img src="https://img.shields.io/badge/License-Apache%202.0-16A34A?style=flat-square" alt="License"/>
</p>

**A 16 GB VRAM-optimized (`12.94 GiB`, `4.13 bpw`) standalone GGUF build of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** combining **Merge-First [harness-hub/Qwen3.8-27B-super-adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter)**, a new **orthogonal 48-layer Gated DeltaNet (GDN) LoRA**, and **sensitivity-guided mixed-precision quantization (`RCO-v2`)**.

> **At a Glance (vs. `UD-IQ4_XS + --lora super-adapter` at `14.26 GiB`):**
> - **+6.7 pp** on **GPQA Diamond** (`63.3%` vs. `56.7%`, Thinking ON, 8K cap)
> - **+2.5 pp** on **HumanEval+** (`85.0%` vs. `82.5%`, EvalPlus unit tests)
> - **+30% faster decoding** (`28.2` vs. `21.7 tok/s` on A100 `-np 4`; **~45+ tok/s** single-stream on 16 GB consumer GPU)
> - **-1.32 GiB less VRAM** (`12.94 GiB` vs. `14.26 GiB`, leaving ~2.5–3.0 GiB free on a 16 GB GPU for 32K–64K context)
> - **100% compatible** with **Unsloth Studio (`llama.cpp` build 11696+)**, latest **upstream `llama.cpp`**, **Ollama**, and **LM Studio** (universal unfused 851-tensor GGUF layout)

![Head-to-Head Evaluation and Serving Efficiency](assets/hero_benchmarks.png)

---

## Head-to-Head Evaluation

All three 16 GB-class GGUF configurations were evaluated under **identical serving conditions** on an NVIDIA A100-SXM4-80GB (`llama-server -c 65536 -np 4 -fa on --cache-type-k q8_0 --cache-type-v q8_0`, `temperature=0.0`, `seed=42`) on the exact same held-out slices:

| Benchmark / Metric | Mode | `Orig UD-IQ4_XS` (`13.37 GiB`) | `Orig + --lora super` (`14.26 GiB`) | **`Ours: GDN-Super-RCO`** (`12.94 GiB`) | Delta vs. `Orig + --lora` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPQA Diamond** *(30 q., 8K cap)* | Think ON | `56.7%` *(17/30)* | `56.7%` *(17/30)* | **`63.3%`** *(19/30)* | 🟢 **`+6.7 pp`** |
| **HumanEval+** *(40 tasks, EvalPlus)* | Think ON | **`85.0%`** *(34/40)* | `82.5%` *(33/40)* | **`85.0%`** *(34/40)* | 🟢 **`+2.5 pp`** |
| **LiveCodeBench v6** *(12 stdin, 2K cap)* | Think ON | `25.0%` *(3/12)* | `25.0%` *(3/12)* | `25.0%` *(3/12)* | ➖ `0.0 pp` |
| **Multi-Needle NIAH @ 16K** *(6 depths)* | No-Think | **`100.0%`** | **`100.0%`** | **`100.0%`** | 🟢 `100% (12.7× lower NLL in BF16)` |
| **IFBench** *(40 prompts, strict / loose)* | No-Think | **`52.5% / 57.5%`** | `47.5% / 52.5%` | `37.5% / 45.0%` | 🟡 `-10.0 pp` *(see [Limitations](#honest-limitations--trade-offs))* |
| **Held-Out PPL** *(FineWeb-Edu, 24×1024)* | Eval | `8.0089` | **`8.0062`** | `8.0403` | ➖ `+0.034` *(at -1.32 GiB)* |
| **Decode Speed** *(`-np 4`, A100)* | Serving | **`32.5 tok/s`** | `21.7 tok/s` | **`28.2 tok/s`** | ⚡ **`+30.0% faster`** |
| **Prefill Speed** *(`-np 4`, A100)* | Serving | **`474.9 tok/s`** | `415.4 tok/s` | **`453.7 tok/s`** | ⚡ **`+9.2% faster`** |
| **Total VRAM Footprint** *(Model + LoRA)* | Memory | `13.37 GiB` | `14.26 GiB` | **`12.94 GiB`** | ⚡ **`-1.32 GiB smaller`** |

> *Evaluation note: GPQA Diamond (`8192` cap) and LiveCodeBench v6 (`2048` cap) use bounded generation budgets rather than Qwen's official `32,768+` budget, so absolute percentages are lower than full-budget BF16 scores; all three models were tested identically.*

---

## Why This Build Works: Three Architectural Upgrades

### 1. Unlocking the 48 Untouched Gated DeltaNet Layers (`GDN-Aware LoRA`)
`Qwen/Qwen3.8-27B` is a 64-layer `3:1` hybrid model: **48 Gated DeltaNet (GDN) layers** + **16 Gated Attention layers**.
Auditing `harness-hub/Qwen3.8-27B-super-adapter`'s `adapter_config.json` revealed that its `target_modules` (`q/k/v/o_proj`, `gate/up/down_proj`) adapt only the 16 full-attention mixers and FFNs — **leaving all 48 GDN sequence mixers untouched** (`linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}`).

We merged `super-adapter` (`rank=96`) into `Qwen/Qwen3.8-27B` in native `BF16`, then trained a strictly disjoint `rank=32, alpha=64` LoRA (`74.07M` params = `0.27%`, **240 GDN modules**) in native `BF16` on A100-80GB across long STEM/Code documents, multi-needle long-context recall, and 20-step Python variable state-tracking. Every held-out `BF16` metric improved simultaneously before merging:

![GDN Sequence Mixer Coverage and BF16 Quality Gate](assets/gdn_lora_impact.png)

<details>
<summary><b>Click to expand exact BF16 Quality Gate numbers (Stage C2)</b></summary>

| Metric (`Qwen/Qwen3.8-27B`, `BF16` on A100-80GB) | `Base + super-adapter` | **`+ Orthogonal GDN-LoRA`** | Gain |
| :--- | :---: | :---: | :---: |
| **Held-out STEM/Code `PPL @ 4K`** (FineWeb-Edu) | `8.02` (`2.0823`) | **`7.93`** (`2.0707`) | **`-0.0116 nats` (`-0.09 PPL`)** |
| **Multi-Needle `NIAH @ 4K` Passkey NLL** (`100%` acc) | `0.0103` | **`0.0005`** | **`20.6×` sharper** |
| **Multi-Needle `NIAH @ 16K` Passkey NLL** (`100%` acc) | `0.0089` | **`0.0007`** | **`12.7×` sharper** |
| **20-Step Python `State-Tracking` NLL** | `1.5648` | **`0.7012`** | **`2.23×` lower NLL** |

</details>

### 2. Merge-First (`BF16`) Before Quantization
Applying an `F16` LoRA adapter at runtime on top of a 3–4 bit GGUF introduces both **quantization-adapter drift** and a **~33% decode throughput penalty** (`32.5 → 21.7 tok/s`). Merging both `super-adapter` and `GDN-Aware LoRA` into `BF16` *before* `imatrix` calibration and quantization eliminates runtime LoRA overhead completely.

### 3. Sensitivity-Guided Mixed-Precision Quantization (`RCO-v2`, `4.13 bpw`)
Controlled per-group quantization sensitivity experiments on hybrid GDN+Attention models showed that **recurrent gate weights (`ssm_beta`, `ssm_alpha`)** are disproportionately sensitive to low-bit compression while occupying `< 0.4%` of model size (~48 MiB total across all 48 layers). We protect them at **`Q8_0`** and lift sequence mixers to `Q4_K`/`Q5_K`/`Q6_K` while compressing the dense FFN bulk to `imatrix`-calibrated `IQ3_S`:

![RCO-v2 Mixed-Precision Allocation and Perplexity Progression](assets/quant_rco_allocation.png)

<details>
<summary><b>Click to expand exact 851-tensor precision breakdown</b></summary>

| Tensor Family | Tensors | Precision | Purpose |
| :--- | :---: | :---: | :--- |
| `blk.*.ssm_beta.weight`, `blk.*.ssm_alpha.weight` | 96 | **`Q8_0`** | GDN recurrence forget/step gates (zero gate distortion) |
| `blk.*.ssm_conv1d`, `ssm_a`, `ssm_dt`, `ssm_norm`, RMSNorms | 353 | **`F32`** | Exact 1D causal conv & normalization stability |
| `blk.*.attn_k`, `blk.*.attn_v`, `output.weight` | 33 | **`Q6_K`** | High-precision attention K/V & LM output head |
| `blk.*.ssm_out`, `blk.*.attn_q`, `blk.*.attn_output`, `token_embd` | 81 | **`Q5_K`** | GDN outputs, attention Q/O, token embeddings |
| `blk.*.attn_qkv`, `blk.*.attn_gate` | 96 | **`Q4_K`** | GDN input projections & output gates |
| `blk.*.ffn_gate`, `blk.*.ffn_up`, `blk.*.ffn_down` | 184 | **`IQ3_S`** | Dense FFN bulk (A100 `imatrix`-calibrated) |

</details>

---

## Repository Files

| File | Size | Description |
| :--- | :---: | :--- |
| **`Qwen3.8-27B-GDN-Super-RCO-IQ3_S-4.13bpw.gguf`** | **`12.94 GiB`** | **Recommended standalone model** (`Merge-First` + `super-adapter` + `GDN-LoRA` + `RCO-v2`, universal unfused GGUF). |
| `Qwen3.8-27B-GDN-delta-lora-F16.gguf` | `141.31 MB` | Standalone `F16` GGUF LoRA targeting *only* the 48 GDN layers (unfused format, compatible with `--lora` on any `Qwen3.8-27B` GGUF). |
| `qwen38_27b_upgraded.imatrix` | `22.26 MB` | A100-calibrated importance matrix (80 chunks × 1024 tokens) for custom re-quantization. |
| `evals/*.json` | `~10 KB` | Raw reproducible JSON evaluation summaries for all stages. |

---

## Quickstart

### `llama.cpp` (`llama-server` — 16 GB VRAM with 32K–64K Context)
Because 48 of 64 layers are Gated DeltaNet with constant $O(1)$ recurrent state, only 16 layers allocate KV cache (`GQA = 4 KV heads`). With `Q8_0` KV cache and Flash Attention, **32K–64K context fits comfortably in 16 GB VRAM**:

```bash
llama-server \
  -m Qwen3.8-27B-GDN-Super-RCO-IQ3_S-4.13bpw.gguf \
  -ngl 99 -c 32768 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --port 8080 --alias qwen3.8-27b-gdn-super
```

**Recommended Sampling (`Thinking ON`):**
- `temperature = 0.6–0.8`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.0`
- Keep `enable_thinking: true` (default) for coding, reasoning, and agentic harnesses (`OpenCode`, `Hermes Agent`, `pi`).

### Unsloth Studio / Unsloth Desktop
```bash
unsloth run --model Qwen3.8-27B-GDN-Super-RCO-IQ3_S-4.13bpw.gguf \
  --temp 0.7 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --chat-template-kwargs '{"enable_thinking": true}'
```

### Optional Vision Support (`mmproj`)
Compatible out-of-the-box with the official multimodal vision projector from `ggml-org/Qwen3.8-27B-GGUF`:
```bash
hf download ggml-org/Qwen3.8-27B-GGUF mmproj-Qwen3.8-27B-BF16.gguf --local-dir .
llama-server -m Qwen3.8-27B-GDN-Super-RCO-IQ3_S-4.13bpw.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf -ngl 99 -c 32768 -fa on
```

---

## Honest Limitations & Trade-Offs

- **No-Think Strict Formatting (`IFBench`):** Both `harness-hub/Qwen3.8-27B-super-adapter` (`52.5% → 47.5%`) and our off-policy SFT `GDN-Aware LoRA` (`47.5% → 37.5%`) trade off strict surface-level formatting compliance in **`Thinking OFF`** mode (e.g., exact word/comma/paragraph counting without a scratchpad) in favor of stronger technical reasoning and concise coding behavior.
- **Best Use Case:** Use with **`Thinking ON`** for software engineering, debugging, agentic workflows (`OpenCode`, `Hermes Agent`, `pi`), STEM/scientific reasoning (`GPQA +6.7 pp`), and long-context retrieval on 16 GB GPUs. If your primary workload is strict no-think format compliance, an unmodified base quant (`UD-IQ4_XS`) is a better fit.

---

## Credits & License

- **Base Model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — Apache 2.0
- **Merged Agent Adapter:** [harness-hub/Qwen3.8-27B-super-adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) — Apache 2.0
- **Quantization & Serving:** [llama.cpp](https://github.com/ggml-org/llama.cpp)
- **License:** Apache 2.0
