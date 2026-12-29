---
library_name: mlx
license: mit
base_model: ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
quantized_by: qmint-ai
pipeline_tag: text-generation
tags:
  - mlx
  - mlx-lm
  - omlx
  - ornith
  - qwen3_5_moe
  - deltanet
  - 35b
  - moe
  - 3bit
  - mixture-of-experts
  - quantization
  - qmint
  - apple-silicon
---

# Ornith-1.5-35B-A3B-MLX-3bit (QMint)

**Native Apple Silicon MLX 3-bit (`14.37 GiB`, unmodified `mlx-lm` & `oMLX`) for 24 GB+ Macs at default macOS limits: `3.80 GiB` smaller and `-18.8%` lower Wiki KLD than official `18.17 GiB` MLX-4bit, running `87.1 t/s` in `oMLX 0.8.10` (`86.6 t/s` Anthropic `/v1/messages`) and `74.3 t/s` (`15.34 GiB` peak Metal) in `mlx-lm` on M5 Pro.**

- **On a 16 GB Mac or 12-16 GB GPU?** Get our `llama.cpp` GGUFs ([`qmint-ai/Ornith-1.5-35B-A3B-GGUF`](https://huggingface.co/qmint-ai/Ornith-1.5-35B-A3B-GGUF)): `QM-IQ2_XXS` (`9.54 GiB`, verified `36.3 t/s` & `10.11 GiB` RSS / `9.77 GiB` Metal @ 32K on M4 16 GB) and `QM-IQ2_S` (`12.53 GiB`, `817/1240` 4-Bench matching `Q8_0`).

![Ornith-1.5 Apple Silicon Memory Fit](assets/ornith35b_apple_memory_fit.png)

---

## At a Glance (Verified on Apple M5 Pro 24 GB)

| Build | Weights | Peak Metal | Speed (`mlx-lm` / `oMLX`) | Wiki KLD (`Q8_0`) | 3-Bench (`/740`) | Tool-Call | 32K NIAH |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`QM-MLX-3bit` (this repo)** | **`14.37 GiB`** | **`15.34-15.68 GiB`** | **`74.3 t/s` / `87.1 t/s`** | **`0.1221`** (`-18.8%`) | **`533/740`** (`72.0%`) | **`99/100`** | **`5/5`** |
| `ornith-ai` Official MLX-4bit | `18.17 GiB` | Exceeds `17.76 GiB` 24 GB cap | - | `0.1503` | - | - | - |

---

## Quick start (`oMLX`, `mlx-lm >= 0.31.0`, LM Studio, OpenCode)

### Option A: `oMLX` Server (Fastest -- `87.1 t/s` on M5 Pro, OpenAI + Anthropic `/v1/messages`)

Verified live on Apple M5 Pro 24 GB (`oMLX 0.8.10.dev1`, `mlx 0.33.0`, `--memory-guard-gb 17`, `14.37 GiB` weights / `14.74 GiB` loaded Metal, `0.0 MiB` warm swapout): `87.1 t/s` warm text decode (`192` tok), `1,809.6 t/s` prefill / `75.0 t/s` decode on 4K needle (`Pass`), and `86.6 t/s` on Anthropic `/v1/messages` (Claude Code compatible, thinking + text `Pass`):

```bash
# Install oMLX (macOS 15+): https://github.com/jundot/omlx
hf download qmint-ai/Ornith-1.5-35B-A3B-MLX-3bit --local-dir ~/.omlx/models/Ornith-1.5-35B-A3B-MLX-3bit

# Start OpenAI + Anthropic /v1/messages server
# On 24 GB Macs with desktop apps open, pin --memory-guard-gb 17 (default balanced/aggressive dynamic tiers can reject 15+ GiB models with HTTP 507; keep >= 15 GiB free SSD space for cold-load swap)
omlx serve --model-dir ~/.omlx/models --port 8000 --memory-guard-gb 17
```

### Option B: `mlx-lm >= 0.31.0`, LM Studio, OpenCode

Search `qmint-ai/Ornith-1.5-35B-A3B-MLX-3bit` in **LM Studio**, or run directly in terminal (`mlx >= 0.30`, `mlx-lm >= 0.31.0`; verified on `mlx 0.33.0`, `mlx-lm 0.32.2`):

```bash
pip install -U "mlx-lm>=0.31.0"

# Thinking mode (default; pass sampling flags & >=4096 tokens)
mlx_lm.generate \
  --model qmint-ai/Ornith-1.5-35B-A3B-MLX-3bit \
  --prompt "Write a clean Python implementation of a lock-free ring buffer with unit tests." \
  --temp 0.6 --top-p 0.95 --top-k 20 --max-tokens 4096

# Local OpenAI-compatible server (add --kv-bits 8 --prefill-step-size 512 for very long contexts)
mlx_lm.server \
  --model qmint-ai/Ornith-1.5-35B-A3B-MLX-3bit \
  --temp 0.6 --top-p 0.95 --top-k 20 --max-tokens 4096 \
  --port 8080
```

*Tip: Pass `--chat-template-config '{"enable_thinking": false}'` to `mlx_lm.generate` for fast non-thinking replies.*

<details>
<summary><strong>OpenCode / Coding CLI Config (`~/.config/opencode/opencode.json`, verified in <code>opencode v2.6.7</code>)</strong></summary>

Use `"default_model"` so `mlx_lm.server` always routes to the loaded local model without an HF lookup:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "qmint-ornith-mlx": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Ornith-1.5 (local MLX-3bit)",
      "options": { "baseURL": "http://localhost:8080/v1", "apiKey": "EMPTY" },
      "models": {
        "default_model": {
          "name": "Ornith-1.5-35B-A3B-MLX-3bit",
          "limit": { "context": 32768, "output": 4096 }
        }
      }
    }
  }
}
```

</details>

<details>
<summary><strong>Files &amp; SHA-256 Verification (4 shards, 15,434,652,984 B)</strong></summary>

| File | Exact Bytes | SHA-256 |
|---|---:|---|
| `model-00001-of-00004.safetensors` | `4,508,806,168` | `d894974a0d540e86c8b70ec395444873c5d078c2901ad3d669e90fa2a2b1c436` |
| `model-00002-of-00004.safetensors` | `4,504,407,560` | `2999193c764944175001e32d5a0a76b61febf167104b4736d3429e8d965d51da` |
| `model-00003-of-00004.safetensors` | `4,491,524,200` | `6ed86c3bd6881889bc6644fc8b1b2e2863954256e2402064a38d29f7550a04d0` |
| `model-00004-of-00004.safetensors` | `1,929,915,056` | `dc13a298df11b128fa3ecd54ad6b19ad2efdb31219bffb839eab0aa5019b65f6` |

</details>

---

## Why 14.37 GiB MLX-3bit beats 18.17 GiB Official MLX-4bit

`Ornith-1.5-35B-A3B` is a 40-layer hybrid (`30` Gated DeltaNet + `10` GQA attention + `256`-expert MoE). Official [`ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit) (`18.17 GiB`) exceeds a 24 GB Mac's default `17.76 GiB` Metal cap while compressing always-active DeltaNet, Attention, and Shared Expert projections to 4-bit (`0.1503` KLD).

- **8-bit Active Spine (`390` projections):** Keeps all `150` Gated DeltaNet, `40` Attention, `160` Shared Expert, and `40` Router projections at **`8-bit` (`g=64`)**, plus `embed_tokens` & `lm_head` at **`6-bit` (`g=64`)**.
- **3-bit Routed MoE (`120` projections):** Concentrates `3-bit` (`g=128`, affine) compression strictly on the 256-expert `switch_mlp` bulk, cutting size by **`-3.80 GiB`** (`4.2s` load, `>2.0 GiB` headroom below 24 GB Mac default Metal cap).
- **Single-GPU logit calibration (`1x RTX 5090`):** Recovers `-18.8%` lower Wiki KLD than official 4-bit while keeping Wiki PPL (`7.549` PyTorch / `7.535` Metal) strictly above the `Q8_0` teacher (`7.363`) with zero calibration overshoot.

---

## Benchmarks

### 1. Logit Quality vs. Official MLX-4bit (Identical PyTorch Bit-Exact MLX Backend)

Top-128+Tail Forward KL vs. `Q8_0` teacher on WikiText-2 (`50x512`, `add_special_tokens=False`; lower bound vs. full-vocab `llama.cpp` KLD) plus held-out Code and Math PPL:

| Model (Native MLX) | Weights | Fits 24 GB Mac? | **Wiki KLD (`Q8_0`)** | **Wiki PPL** | Code PPL | Math PPL |
|---|---:|---|---:|---:|---:|---:|
| `Q8_0` Teacher ref | `35.22 GiB` | No | `0.0000` | `7.363` | `2.099` | `1.954` |
| [`ornith-ai` Official MLX-4bit](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit) | `18.17 GiB` | No (`>17.76 GiB`) | `0.1503` | `7.706` | `2.145` | **`2.043`** |
| **`qmint-ai` `MLX-3bit` (this repo)** | **`14.37 GiB`** | **Yes (`15.34 GiB` peak)** | **`0.1221`** (`-18.8%`) | **`7.549`** (`7.535` Metal) | **`2.128`** | `2.090` |

### 2. Apple M5 Pro 24 GB Metal Speed & Held-Out Downstream Benchmarks

Greedy `temp=0.0`, `enable_thinking=False`, `mlx 0.33.0`, `mlx-lm 0.32.2` / `oMLX 0.8.10.dev1`, public [`eval/eval_toolcall_100.py`](eval/eval_toolcall_100.py):

| Metric | `QM-MLX-3bit` (`14.37 GiB`) | Peak Metal / OS Wired (M5 Pro 24 GB) |
|---|---:|---:|
| Load time (`4` shards, `1,757` tensors, `mlx-lm`) | `4.2s` | `14.37 GiB` active |
| `mlx-lm` Prefill `pp512` / Decode `tg128` (median of 3) | **`2,170.4 t/s`** / **`74.3 t/s`** | **`15.34 GiB`** peak Metal |
| `oMLX 0.8.10` Warm text (`192` tok) / Anthropic `/v1/messages` | **`87.1 t/s`** / **`86.6 t/s`** | `14.74 GiB` loaded (`17.34 GiB` OS wired, `0.0 MiB` warm swapout) |
| `oMLX 0.8.10` 4K Needle (`3,432` prompt tok) | **`1,809.6 t/s`** / **`75.0 t/s`** (`Pass`) | `17.42 GiB` OS wired (`0.0 MiB` swapout) |
| `HumanEval+` (`n=164`, pass@1) | **`136/164`** (`82.9%`) | `15.28 GiB` |
| `MBPP+` (`n=378`, pass@1) | **`275/378`** (`72.8%`) | `15.12 GiB` |
| `GPQA-Diamond` (`n=198`, no-think) | **`122/198`** (`61.6%`) | `15.68 GiB` |
| **3-Bench Total (`/740`)** | **`533/740`** (`72.0%`) | `<= 15.68 GiB` |
| **Tool-Calling & Strict JSON (`/100`)** | **`99/100`** (`39/40` TC, `10 of 10` abstain, `50/50` JSON) | `15.62 GiB` |
| **`32K NIAH` (`26.7K` prompt toks, `5` depths)** | **`5/5`** (`100.0%`) | `15.66 GiB` |

---

## Honest Limitations

- **No M5 Pro downstream head-to-head vs. official MLX-4bit:** Official 4-bit (`18.17 GiB`) exceeds a 24 GB Mac's default `17.76 GiB` Metal cap, so direct comparisons use Top-128+Tail Wiki KLD & 3-domain PPL on the identical PyTorch MLX dequantizer (`0.1221` vs. `0.1503` KLD; official 4-bit still leads slightly on Math PPL `2.043` vs. `2.090`).
- **M5 Pro eval scope:** Covers `HumanEval+`, `MBPP+`, `GPQA-Diamond` (`enable_thinking=False`), `Tool-Calling & JSON 100`, and `32K NIAH`. `MATH-500` and long-CoT `gpqa_think` were not run on MLX-3bit (see our [GGUF repo](https://huggingface.co/qmint-ai/Ornith-1.5-35B-A3B-GGUF)).
- **Requires 24 GB+ Apple Silicon:** Peaks at `15.34-15.68 GiB` Metal (`8.41 GiB` cold-load swapout in `oMLX` with desktop apps open, `0.0 MiB` warm swapout). For **16 GB Macs**, use `Ornith-1.5-35B-A3B-QM-IQ2_XXS.gguf` from our [GGUF repo](https://huggingface.co/qmint-ai/Ornith-1.5-35B-A3B-GGUF) (`9.54 GiB`, verified `36.3 t/s` & `10.11 GiB` RSS / `9.77 GiB` Metal @ `32K` on M4 16 GB).

---

## Credits & Citation

Base model: [`ornith-ai/Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (MIT) | Runtime: [`jundot/omlx`](https://github.com/jundot/omlx), [`ml-explore/mlx`](https://github.com/ml-explore/mlx), & [`mlx-lm`](https://github.com/ml-explore/mlx-lm) | Quantization & eval by [QMint](https://qmint.ai) (`hello@qmint.ai` | [GitHub](https://github.com/qmint-ai) | [X `@qmint_ai`](https://x.com/qmint_ai)).

```bibtex
@misc{ornith_1_5,
    title = {{Ornith-1.5}: From Self-Scaffolding to Self-Improvement},
    url = {https://ornith.ai/ornith_1_5.html},
    author = {{Ornith Team}},
    year = {2026}
}
```
