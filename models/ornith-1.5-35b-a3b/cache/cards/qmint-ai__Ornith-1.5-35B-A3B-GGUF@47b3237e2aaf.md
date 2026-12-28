---
library_name: gguf
license: mit
base_model: ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
quantized_by: qmint-ai
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - ornith
  - qwen3_5_moe
  - qwen35moe
  - deltanet
  - 35b
  - moe
  - mixture-of-experts
  - quantization
  - qmint
---

# Ornith-1.5-35B-A3B-GGUF (QMint)

**Run Ornith-1.5-35B-A3B (MIT, 3B active) on 16 GB GPUs (`12.53 GiB`, matching `35.22 GiB Q8_0` on 4-Bench) and 16 GB Macs (`9.54 GiB`, verified `36.3 t/s` @ 32K on M4 16 GB). Unmodified `llama.cpp`, zero runtime patches, `add_bos_token=false` baked in.**

- **On a 24 GB+ Apple Silicon Mac?** Get our native MLX 3-bit build ([`qmint-ai/Ornith-1.5-35B-A3B-MLX-3bit`](https://huggingface.co/qmint-ai/Ornith-1.5-35B-A3B-MLX-3bit)): `14.37 GiB` (`3.80 GiB` smaller and `-18.8%` lower Wiki KLD than official `18.17 GiB` MLX-4bit), `74.3 t/s` at `15.34 GiB` peak Metal on M5 Pro.

![Ornith-1.5 16 GB GPU Benchmarks](assets/ornith35b_gguf_4bench_bars.png)

---

## Which file should I pick?

| File | Size | Target Hardware | Verified Speed (`pp512 / tg128`) | Wiki KLD (`Q8_0`) | 4-Bench (`/1240`) | Tool-Call / 64K NIAH |
|---|---:|---|---|---:|---:|---:|
| **`Ornith-1.5-35B-A3B-QM-IQ2_S.gguf`** | **`12.53 GiB`** | **16 GB GPU / 24 GB RAM** | `10,803.6 / 279.6 t/s` (RTX 5090) | **`0.1313`** (`85.0%` Top-1) | **`817/1240`** (`65.9%`) | **`100/100`** · `5/5` |
| **`Ornith-1.5-35B-A3B-QM-IQ2_XXS.gguf`** | **`9.54 GiB`** | **16 GB Mac / 12 GB GPU** | `429.4 / 36.3 t/s` (M4 16 GB) · `80.8 t/s` (M5 Pro) | **`0.2465`** (`78.9%` Top-1) | **`780/1240`** (`62.9%`) | **`100/100`** · `5/5` |

*M4 16 GB Mac mini check (default macOS 26.7.3 limits, `iogpu.wired_limit_mb=0`, `-fa 1 -ctk q8_0 -ctv q8_0`): `QM-IQ2_XXS` runs at **`36.3 t/s`** with **`10.11 GiB` RSS (`9.77 GiB` `MTL0`) at `32K` context**, leaving `2.07 GiB` free under macOS 26.7.3's `11.84 GiB` cap (and under older macOS 15's `10.67 GiB` cap; `32K` Q8_0 KV + DeltaNet state adds only `~0.39 GiB`).*

---

## Quick start (`llama.cpp >= b8149`, LM Studio, Ollama, OpenCode)

Search `qmint-ai/Ornith-1.5-35B-A3B-GGUF` in **LM Studio**, launch `llama-server` in one command, or use a `qwen35moe`-compatible Ollama build (`ollama run hf.co/qmint-ai/Ornith-1.5-35B-A3B-GGUF:IQ2_XXS` or `:IQ2_S`):

```bash
# 16 GB GPU / 24 GB RAM (12.53 GiB, Q8_0-tier 4-Bench quality)
llama-server -hf qmint-ai/Ornith-1.5-35B-A3B-GGUF:IQ2_S \
  -ngl 99 -fa on -c 32768 -ctk q8_0 -ctv q8_0 --jinja \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --port 8080

# 16 GB Apple Silicon Mac / 12 GB GPU (9.54 GiB, 9.77 GiB Metal / 10.11 GiB RSS @ 32K, 36.3 t/s M4 16 GB)
llama-server -hf qmint-ai/Ornith-1.5-35B-A3B-GGUF:IQ2_XXS \
  -ngl 99 -fa on -c 32768 -ctk q8_0 -ctv q8_0 --jinja \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --port 8080
```

*Sampling note: Ornith enables `<think>` by default. Use `--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0` for coding/chat (`--temp 1.0` for creative tasks), or pass `--reasoning-budget 0` for fast non-thinking replies.*

> **Recommended `<think>`-mode tip (`llama.cpp >= b8287`):** On long STEM/reasoning prompts, unconstrained `<think>` often overruns token caps (even `Q8_0` truncated `74/198` on GPQA-Diamond at `4096`). Add `--reasoning-budget 3584` (default `--reasoning-budget-message`) to `llama-server` and keep client `max_tokens >= budget + 1536` (e.g. `5120`): on `QM-IQ2_XXS`, this eliminated `<think>` truncations (`0/198`), lifting GPQA-Diamond from `37.4%` to `71.7%` at the matched `4096` cap (`+34.3 pp`, `p < 1e-6`) and `75.3%` at `max_tokens=5120` (`21 -> 2` unanswered runs; `p = 0.35` vs. `4096` budget; see [Honest Limitations](#honest-limitations)).

<details>
<summary><strong>OpenCode / Coding CLI Config (`~/.config/opencode/opencode.json`)</strong></summary>

Point any OpenAI-compatible CLI (`OpenCode`, `Cline`, `Roo Code`, `Aider`, `Hermes`) at `http://localhost:8080/v1`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "qmint-ornith": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Ornith-1.5 (local GGUF)",
      "options": { "baseURL": "http://localhost:8080/v1", "apiKey": "EMPTY" },
      "models": {
        "ornith-1.5-35b-a3b": {
          "name": "Ornith-1.5-35B-A3B",
          "limit": { "context": 32768, "output": 5120 }
        }
      }
    }
  }
}
```

</details>

<details>
<summary><strong>Manual Download &amp; SHA-256 Verification</strong></summary>

```bash
hf download qmint-ai/Ornith-1.5-35B-A3B-GGUF Ornith-1.5-35B-A3B-QM-IQ2_S.gguf --local-dir .
```

| File | Exact Bytes | SHA-256 |
|---|---:|---|
| `Ornith-1.5-35B-A3B-QM-IQ2_S.gguf` | `13,449,247,072` | `e05c7ddc1eea1e823093e3187d8d5ae9b7c49e80ac8465b7d443fea8feac0cd4` |
| `Ornith-1.5-35B-A3B-QM-IQ2_XXS.gguf` | `10,244,364,640` | `2fe4e26f0986a9a1249262d5cc953b1c91c603467b5e0030c8c7a6ec252e4c5f` |

</details>

---

## Why QMint outperforms existing 9.5-13 GiB GGUFs

`Ornith-1.5-35B-A3B` is a 40-layer hybrid (`30` Gated DeltaNet + `10` GQA attention + `256`-expert MoE). Community GGUFs at `9.5-13 GiB` either retain the unused `blk.40` MTP draft layer (`bartowski`, 41 blocks) or compress active DeltaNet/Spine tensors down to `Q2_K`/`Q3_K`/`Q4_K` (`bartowski` and `mudler APEX-I-Mini`), which degrades KLD and held-out accuracy.

- **Clean 40-block layout (`733` tensors):** Drops unused `blk.40` MTP draft weights cleanly.
- **Zero low-bit Spine leakage:** Keeps **all `252` active Spine projections** at `Q8_0/Q6_K` (`Q5_K` on `token_embd` for `QM-IQ2_XXS`) and `140` router/DeltaNet gates in `F32`, isolating 2-3 bit compression strictly to the `120` routed MoE expert tensors.
- **Single-GPU logit calibration (`1x RTX 5090`):** Post-quantization calibration recovers `Q8_0`-tier accuracy at `12.53 GiB` (`-47.8%` to `-55.4%` lower KLD).

<details>
<summary><strong>Exact Tensor Precision Breakdown (733 Tensors)</strong></summary>

- **`QM-IQ2_S` (`12.53 GiB`):** `120` `Q8_0` + `132` `Q6_K` active Spine, `140` `F32` router/DeltaNet gates, `120` routed MoE (`18` `IQ3_S`, `28` `IQ3_XXS`, `74` `IQ2_S`).
- **`QM-IQ2_XXS` (`9.54 GiB`):** `120` `Q8_0` + `131` `Q6_K` + `1` `Q5_K` (`token_embd`) active Spine, `140` `F32` gates, `120` routed MoE (`108` `IQ2_XXS`, `12` `IQ1_M`).
- **Competitor comparison:** `bartowski` keeps `blk.40` (`753` tensors) and spills `Q2_K`/`IQ2_XXS`/`Q4_K` onto DeltaNet/Shared Experts; `mudler APEX-I-Mini` (`12.54 GiB`, `733` tensors) drops `blk.40` but puts `281` active Spine tensors into `Q3_K` (`162`) and `Q4_K` (`119`) with zero `Q8_0` Spine tensors.

</details>

---

## Benchmarks (Identical CUDA `llama.cpp`, `temp=0.0`, `add_bos_token=false`)

![Ornith-1.5 Pareto](assets/ornith35b_pareto_kld_4bench.png)

Evaluated on one RTX 5090 CUDA `llama.cpp` build (`enable_thinking=False` for deterministic 4-Bench & [`eval/eval_toolcall_100.py`](eval/eval_toolcall_100.py); `gpqa_think` separately runs `enable_thinking=True`, `max_tokens=4096`; `Q8_0` ref uses partial CPU expert offload; exact full-vocab Wiki KLD on `50x512` chunks). All scored models passed `32K NIAH` `5/5`, and all `64K NIAH`-tested models passed `5/5`.

### Summary

| Model | Size | Wiki KLD | Wiki PPL | **4-Bench (`/1240`)** | TC `/100` | `gpqa_think` | `tg128` (5090) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q8_0` ref | `35.22 GiB` | `0.0000` | `7.360` | `811` (`65.4%`) | `100` | `117` | - |
| `bartowski` `IQ3_XXS` | `14.29 GiB` | `0.1531` | `7.664` | `753` (`60.7%`) | - | - | `314.5 t/s` |
| `bartowski` `Q2_K_L` | `12.65 GiB` | `0.2516` | `8.314` | `800` (`64.5%`) | `99` | **`108`** | `312.1 t/s` |
| `mudler` `APEX-I-Mini` | `12.54 GiB` | `0.2944` | `9.063` | `759` (`61.2%`) | `98` | `99` | `302.9 t/s` |
| **`QM-IQ2_S` (this repo)** | **`12.53 GiB`** | **`0.1313`** | **`7.308`** | **`817`** (`65.9%`) | **`100`** | `105` | `279.6 t/s` |
| `bartowski` `IQ2_XS` | `10.50 GiB` | `0.3306` | `8.786` | `755` (`60.9%`) | - | `84` | `310.1 t/s` |
| `bartowski` `IQ2_XXS` | `9.55 GiB` | `0.3896` | `9.079` | `726` (`58.5%`) | `98` | `68` | **`318.6 t/s`** |
| **`QM-IQ2_XXS` (this repo)** | **`9.54 GiB`** | **`0.2465`** | **`7.560`** | **`780`** (`62.9%`) | **`100`** | `74` | `298.7 t/s` |

### Per-Task Breakdown

| Model | Size | Top-1 | HE+ (`164`) | MBPP+ (`378`) | GPQA (`198`) | MATH-500 |
|---|---:|---:|---:|---:|---:|---:|
| `Q8_0` ref | `35.22 GiB` | `100.0%` | `137` (`83.5%`) | `279` (`73.8%`) | `137` (`69.2%`) | `258` (`51.6%`) |
| `bartowski` `IQ3_XXS` | `14.29 GiB` | `83.3%` | `136` (`82.9%`) | **`288`** (`76.2%`) | `115` (`58.1%`) | `214` (`42.8%`) |
| `bartowski` `Q2_K_L` | `12.65 GiB` | `79.8%` | `136` (`82.9%`) | `271` (`71.7%`) | **`136`** (`68.7%`) | `257` (`51.4%`) |
| `mudler` `APEX-I-Mini` | `12.54 GiB` | `78.3%` | `134` (`81.7%`) | `257` (`68.0%`) | `124` (`62.6%`) | `244` (`48.8%`) |
| **`QM-IQ2_S` (this repo)** | **`12.53 GiB`** | **`85.0%`** | **`137`** (`83.5%`) | `276` (`73.0%`) | `133` (`67.2%`) | **`271`** (`54.2%`) |
| `bartowski` `IQ2_XS` | `10.50 GiB` | `75.5%` | `129` (`78.7%`) | `260` (`68.8%`) | `112` (`56.6%`) | `254` (`50.8%`) |
| `bartowski` `IQ2_XXS` | `9.55 GiB` | `74.3%` | `127` (`77.4%`) | `260` (`68.8%`) | `93` (`47.0%`) | `246` (`49.2%`) |
| **`QM-IQ2_XXS` (this repo)** | **`9.54 GiB`** | **`78.9%`** | **`129`** (`78.7%`) | **`266`** (`70.4%`) | **`126`** (`63.6%`) | **`259`** (`51.8%`) |

**Key statistically significant paired wins (exact two-sided McNemar, [`eval/mcnemar.py`](eval/mcnemar.py)):**
- `QM-IQ2_S` vs. `mudler APEX-I-Mini` (`12.54 GiB`): **`MBPP+ +19` (`p=0.0094`)**, **`MATH-500 +27` (`p=0.0018`)**, `-55.4%` Wiki KLD.
- `QM-IQ2_S` vs. `bartowski IQ3_XXS` (`14.29 GiB`): **`MATH-500 +57` (`p<0.0001`)**, **`GPQA +18` (`p=0.0153`)**, `-14.2%` KLD *(caveat: `IQ3_XXS` leads `MBPP+` `288` vs. `276`, `p=0.0501`)*.
- `QM-IQ2_XXS` vs. `bartowski IQ2_XXS` (`9.55 GiB`): **`GPQA +33` (`126` vs. `93`, `p=0.0002`)**, `-36.7%` KLD.

<details>
<summary><strong>Full Paired McNemar &amp; <code>&lt;think&gt;</code> Truncation Details</strong></summary>

- **`QM-IQ2_S` vs. `Q8_0` Teacher (`35.22 GiB`):** `HE+ 0` (`p=1.000`), `MBPP+ -3` (`p=0.711`, `92.3%` item agreement), `GPQA -4` (`p=0.665`), `MATH-500 +13` (`p=0.187`). Statistically indistinguishable across all 4 tasks.
- **`QM-IQ2_S` vs. `bartowski Q2_K_L` (`12.65 GiB`):** `-47.8%` Wiki KLD and `+17/1240` 4-Bench (`817` vs. `800`); per-task deltas are within variance (`MATH-500 +14 p=0.135`, `MBPP+ +5 p=0.583`, `HE+ +1 p=1.000`, `GPQA -3 p=0.807`, `gpqa_think -3 p=0.690`).
- **`gpqa_think` (`4096` tok) truncations inside `<think>`:** `Q8_0` `74/198` (`117` right; `117/120 = 97.5%` on answered runs), `QM-IQ2_S` `83/198` (`105` right), `Q2_K_L` `83/198` (`108`), `APEX-I-Mini` `89/198` (`99`), `IQ2_XS` `104/198` (`84`), `QM-IQ2_XXS` `112/198` (`74`), `bartowski IQ2_XXS` `124/198` (`68`).

</details>

---

## Honest Limitations

- **RTX 5090 speed trade-off:** `tg128` is `8-10%` slower on `QM-IQ2_S` (`279.6` vs. `302.9-312.1 t/s`) and `6%` slower on `QM-IQ2_XXS` (`298.7` vs. `318.6 t/s`) vs. compressed-Spine GGUFs. On `pp512`, `QM-IQ2_S` hits `10,803.6 t/s` (ahead of `APEX-I-Mini` `10,734.5 t/s`), while `QM-IQ2_XXS`'s `IQ2_XXS`/`IQ1_M` routed-expert CUDA prefill kernels reduce RTX 5090 `pp512` by `-31.7%` (`8,143.9` vs. `11,915.0 t/s`; `1,561.2 t/s` on M5 Pro Metal).
- **Close per-task margin vs. `bartowski Q2_K_L`:** `QM-IQ2_S` cuts Wiki KLD `-47.8%` and leads 4-Bench `817` vs. `800`, but individual task deltas are within variance (`p=0.135..1.000`) and `Q2_K_L` edges `GPQA` (`136` vs. `133`) and `gpqa_think` (`108` vs. `105`).
- **Heavy `<think>` mode at `9.54 GiB`:** Under an unconstrained `4096`-tok thinking cap, `QM-IQ2_XXS` scores `74/198` (`37.4%`, `112/198` truncated in `<think>`). Pick **`QM-IQ2_S`** (`105/198`) for unconstrained long-CoT workloads, or pass `llama.cpp >= b8287` `--jinja --reasoning-budget 3584` (default `--reasoning-budget-message`; eval server also passed the multi-turn `--no-reasoning-preserve` flag, which has no effect on single-turn GPQA) with client `max_tokens >= 5120` (rule of thumb: `max_tokens >= budget + 1536`; empirical `p95` post-`</think>` length on budget-hit runs is `729`). On GPQA-Diamond (`n=198`, `temp=0.0`), this eliminated `<think>` truncations (`0/198`), lifted `QM-IQ2_XXS` to `142/198` (`71.7%`, `+34.3 pp`, `p < 1e-6`, `21` no-answer) at the matched `4096` cap (low-headroom ablation), and with `max_tokens=5120` cut unanswered runs from `21` to `2` for `149/198` (`75.3%`, `+37.9 pp` vs. unconstrained `4096` and `+27.3 pp` vs. unconstrained `8192` `95/198`, both `p < 1e-6`; `p = 0.35` vs. `4096` budget; `1.79x` faster than `8192`). At the matched `4096` cap, the same flag also lifted `bartowski IQ2_XXS` from `34.3%` to `67.2%` (`p < 1e-6`), and even unconstrained `Q8_0` truncated `74/198` inside `<think>` at `4096` (`59.1%` overall, `117/120 = 97.5%` on answered runs).
- **Calibration PPL note:** `QM-IQ2_S` Wiki PPL (`7.308`, `SE=0.166`) sits `0.052` below `Q8_0` (`7.360`) and had `24` `MATH-500` length truncations (vs. `5` on `Q8_0`/`Q2_K_L`); we therefore headline exact full-vocab KLD (`0.1313`) and held-out generative scores.

---

## Credits & Citation

Base model: [`ornith-ai/Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (MIT) · Runtime: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) · `imatrix` seed & community baselines: [`bartowski`](https://huggingface.co/bartowski/Ornith-1.5-35B-A3B-GGUF) & [`mudler`](https://huggingface.co/mudler/Ornith-1.5-35B-A3B-APEX-GGUF) · Quantization & eval by [QMint](https://qmint.ai) (`hello@qmint.ai` | [GitHub](https://github.com/qmint-ai) | [X `@qmint_ai`](https://x.com/qmint_ai)).

```bibtex
@misc{ornith_1_5,
    title = {{Ornith-1.5}: From Self-Scaffolding to Self-Improvement},
    url = {https://ornith.ai/ornith_1_5.html},
    author = {{Ornith Team}},
    year = {2026}
}
```
