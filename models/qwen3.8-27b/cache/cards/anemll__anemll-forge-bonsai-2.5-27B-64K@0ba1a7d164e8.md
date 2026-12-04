---
license: apache-2.0
base_model:
  - prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: anemll-forge
tags:
  - apple-neural-engine
  - coreai
  - anemll
  - speculative-decoding
  - dflash2
  - bonsai-2.5
  - 2-bit
---

# anemll-forge-bonsai-2.5-27B-64K (Pure-ANE 32K / 48K / 64K)

> **This `-64K` bundle supports native `32K`, `48K`, and `64K` builds from one download** (`--ctx 32K`, `--ctx 48K`, or full `64K`, segments `[8K, 8K, 16K, 16K, 16K]`). On Apple M6 16 GB, `--ctx 48K` (`CTX=49152`) is live-verified at **`+12.43 GiB` RAM delta** (`3m31s` compile); `--ctx 32K` (`CTX=32768`) and full `64K` (`CTX=65536`) are also supported.


Pure Apple Neural Engine (Core AI) conversion of **[prism-ml/Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit)** (`G4-8` `2x16` VQ + `400` rank-32 LoRA + 8K-96K long-context QAT continuation, **`2.15 bpw`** over the 24.35B 64-layer body weights: `6.08 GiB` raw = `5.67 GiB` VQ + `0.41 GiB` LoRA, with `lm_head`, FP16 `mmap` embeddings, and 3-bit drafter outside), paired with the body-only **G4-9 Bonsai-2.5 DFlash2** speculative drafter (`dflash2_lut4_gptq_nohead.aimodel`, `m6_all3_gptq` 3-bit `2x64` VQ, `685 MiB`, sharing the target `head_T8.aimodel`).

- **Target hardware:** Apple **M6** (16 GB+ (**verified `--ctx 48K`** at `+12.43 GiB` RAM delta / `3m31s` compile, or start with `--ctx 32K`; full `64K` verified at `+12.45 GiB` post-58K delta / `~15.3 GiB` peak); macOS 27+, Core AI bonded compile mode 2).
- **Execution mode:** **100% Pure ANE** (`0 B` GPU memory required; no special `com.apple.aned` permissions required).
- **Context ladder:** **8K, 16K, 32K, 48K, 64K** (`kv8` INT8 keys + INT8 values, segments `[8K, 8K, 16K, 16K, 16K]`, plus rung-sliced `24K/40K/56K` decode entries).
- **Cold ANE compile (M6):** `3m31s with --ctx 48K; ~16-24m full 64K (8 stripped chunks, 42 functions/chunk; shorter with --ctx 32K)`; warm load `~2.6s`.
- **Bundle size:** `9.83 GiB` (`6.23 GiB` 8 target chunks + `0.30 GiB` `head_T8` + `0.67 GiB` 3-bit G4-9 `m6_all3_gptq` drafter + `0.24 GiB` selector + `2.40 GiB` FP16 host embedding & tokenizer). `embed_tokens_fp16.npy` (`2.37 GiB`) is opened with `mmap_mode="r"`, so only touched token rows page into RAM and clean pages drop under memory pressure without swapping.
- **Quantization & QAT compute cost:** `7.32 GPU-hrs` (`~$8.10` pure compute on `1x` GPU: 3-pass Hessian LoftQ `2x16` + `r=32`, `0-8K` gentle QAT, `8K-96K` long-context QAT); `8.16 GPU-hrs` (`~$9.05`) including the 3-bit G4-9 DFlash2 drafter (`10.37 h` / `12.57 h` billed end-to-end; see `docs/QUANTIZATION.md`).

## Measured M6 Pure-ANE Performance & Memory (32 GB M6 Mac mini)

| Bundle | Cold Compile | Short 8K Decode | Mid/Long Cold Prefill & Decode | Process Footprint | ANE Wired Delta | Est. Total RAM |
|---|---:|---:|---|---:|---:|---:|
| **48K capped (`--ctx 48K`, this bundle)** | `3m31s` | `70.9 tok/s` (8K code smoke) | `234 tok/s` cold prefill (`42,199`-tok 2/2 needle PASS) | `1.44 GiB` anon | `+10.98 GiB` | `+12.43 GiB` delta |
| **64K full (this bundle)** | `~16-24m` | `43-65 tok/s` (8K code/JSON/think) | `302 -> 203 tok/s` prefill (normal power), `55,495`-tok 2/2 needle PASS (all 5 segs) | `1.54 -> 3.31 GiB` | `+8.16 -> +11.97 GiB` | `+12.45 GiB` delta (`~15.3 GiB` peak) |

- **Short 8K decode (3-bit G4-9 drafter):** `43-65 tok/s` on structured/code/think (`JSON 45-65`, `copy-edit 59`, `think 43-48`, `code 44-47`); `36.6 tok/s` 5-task mean including explain (`30.8`) and prose (`20.4`).
- **Mid-to-long-context Pure-ANE scaling:** 8K (`301.8` / `32.3`), 16K (`287.0` / `24.0`), 32K (`254.6` / `26.6`), 48K (`234` tok/s at 42K, 2/2 dual-needle PASS), 64K (`203.4` / `30.2` tok/s prefill / decode; 55.5K 2/2 dual-needle PASS across all 5 segments) - 5/5 context ladder PASS (3-bit G4-9 drafter, measured on 32 GB M6 Mac mini).
- **Two-Mac TP2 (`2x ANE + 2x GPU` over TB4 RDMA, same `G4-8` weights + `G4-9` `2x GPU` drafter):** up to **`139.4 tok/s`** decode on HumanEval 1 at 8K (`117.5 tok/s` at 96K), **`1,346 -> 854 tok/s`** cold prefill (8K-96K), and `~7.5 / ~6.4 GiB` per Mac at 96K (fits two 16 GB M6 Macs).

## Verified Quality (G4-8 Step 260, `2.15 bpw` Body VQ + `r=32` LoRA)

### 1. Conversion Fidelity vs. Upstream Bonsai 2.5 (`0-96K` KL & On-Device M6 ANE Verification)

Direct apples-to-apples logit and behavioral verification against upstream `prism-ml/Ternary-Bonsai-2.5-27B`:

| Metric | Result | Notes |
|---|---:|---|
| Prep matrix parity | **401/401 bit-exact** | Worst dense rel err `3.72e-05`, `lm_head` `4.69e-06` |
| Software BF16 fold (`ev_vs_b25`) | **KL `0.00531`** | Median `0.00118`, top-1 **`97.12%`**, `ppl 2.3886` |
| M6 ANE Gate 1 (`ev_`, 40,023 pos) | **KL `0.005120`** | Median `0.001087`, p99 `0.04698`, top-1 **`97.08%`** |
| `onpolicy_eval` vs native B2.5 | **KL `0.268`** | Top-1 **`89.06%`** (`-12.8%` KL vs G4-7) |
| `holdout_agentic` (`0-8K`) | **KL `0.364`** | Median `0.00428`, top-1 **`87.28%`** (`-11.6%` vs G4-7) |
| `dev_32k` (`0-32K` overall) | **KL `0.538`** | Median `0.00780` (`-8.7%` vs G4-7) |
| `eval_64k96k` (`64K + 96K`) | **KL `0.423`** | Median `0.00328`, top-1 **`86.80%`** (`-11.9%` vs G4-7) |
| M6 ANE Gate 2 (`24K` replay) | **KL `1.1790`** | `-9.2%` vs G4-7 (`1.2986`) across 4K-24K |
| Behavioral & `<think>` gate | **PASS** | `10/10` code, `8/10` tools, `10K` needle & `16K` edit PASS; `<think>` `230.5` vs native `234.1` mean tok (`8/8` clean `</think>`) |
| `bfcl_v3` (`500/500`, M6 ANE, `think=off`) | **`82.80%`** | On-device non-thinking prompt check (`83.64%` excl. 5 harness 400s); not directly comparable to PrismML's native `xhigh` BFCL v3 |
| `ifeval` (`541/541`, M6 ANE, `think=off`) | **4-avg `82.01%`** | P-strict `77.26%`, I-strict `83.93%`, P-loose `80.41%`, I-loose `86.45%` |

### 2. Pure Unmodified `xhigh` Benchmarks vs. PrismML Reference (2,433 Problems, 65K/32K, Zero `THINK_STOP`)

| Benchmark | Qwen3.8 FP16 (PrismML) | Bonsai 2.5 27B (PrismML `xhigh`) | ANEMLL G4-8 (`2.15 bpw`, Pure `xhigh` BF16 Fold) | Completed `</think>` Acc & Stats |
|---|---:|---:|---:|---|
| **MMLU-Redux** (`1,000`, `think=ON`, 32K) | `91.5` | `89.1` | **`92.50%`** (`925/1,000`) | `92.59%` (`925/999`) completed, `1` cap hit, mean `1,795` tok (`think=OFF` 2K: **`88.70%`** `887/1,000`, `92.09%` completed, `39` cap hits, mean `636` tok) |
| **AIME 2025 + 2026** (`60`, 65K) | `94.6` *(AIME26)* | `94.2` *(AIME26)* | **`91.67%`** (`55/60`: AIME25 **`93.33%`** `28/30`, AIME26 **`90.00%`** `27/30`) | `96.49%` (`55/57`) completed, `3` cap hits, mean `19,986` tok |
| **GPQA Diamond** (`198`, 65K) | `90.5` | `87.7` | **`85.35%`** (`169/198`) | `91.85%` (`169/184`) completed, `14` cap hits, mean `19,370` tok (prior 24K `THINK_STOP` rescue: `86.36%` `171/198`) |
| **LiveCodeBench v6** (`175`, 65K) | `87.6` | `83.0` | **`83.43%`** (`146/175`) | E `43/43` (`100%`), M `50/52` (`96.2%`), H `53/80` (`66.2%`); `94.77%` (`145/153`) completed, `22` cap hits, mean `24,264` tok |

*Evaluation note: Upstream Qwen3.8 FP16 and Bonsai 2.5 27B columns are PrismML's published full-budget `xhigh` results ([source](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)). ANEMLL G4-8 scores are **pure unmodified `xhigh`** evaluations of the exact G4-8 Step 260 (cum step 560) `2.15 bpw` VQ + `r=32` LoRA weights (`ev_vs_b25 KL = 0.00531`, `top1 = 97.12%`, BF16-fold vLLM on A100, BF16 KV cache, official PrismML sampling, single pass, **zero `THINK_STOP`**, 65K cap on AIME/GPQA/LCB and 32K on MMLU-Redux think).*

## Recommended Sampling Parameters (Official Bonsai 2.5 Defaults)

- **Thinking mode (`xhigh` default):** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **Non-thinking / instruct mode:** `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`

## Quickstart (Pure ANE on Apple M6)

Clone the **[`bonsai-2.5`](https://github.com/Anemll/anemll-forge/tree/bonsai-2.5)** branch of **[Anemll/anemll-forge](https://github.com/Anemll/anemll-forge/tree/bonsai-2.5)** and build the Swift Core AI bridge:

```zsh
# 0. Clone the bonsai-2.5 branch, install inference deps (includes coreai-core), and build the Swift Core AI bridge
git clone -b bonsai-2.5 https://github.com/Anemll/anemll-forge.git
cd anemll-forge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-inference.txt
bash coreai/swift_bridge/build.sh

# 1. Download and SHA-verify this bundle
python forge.py download --repo anemll/anemll-forge-bonsai-2.5-27B-64K --output ~/Models/anemll-forge-bonsai-2.5-27B-64K

# 2. One-time ANE compile (cached by macOS build + Python)
#    Recommended on M6 16 GB: --ctx 48K (3m31s compile, +12.43 GiB RAM delta) or --ctx 32K:
python forge.py compile --build ~/Models/anemll-forge-bonsai-2.5-27B-64K/coreai --ctx 48K
# python forge.py compile --build ~/Models/anemll-forge-bonsai-2.5-27B-64K/coreai --ctx 32K   # smallest footprint
#    On 24/32 GB+ (or to test full 64K on 16 GB), omit --ctx:
# python forge.py compile --build ~/Models/anemll-forge-bonsai-2.5-27B-64K/coreai

# 3. Verify integrity and run a speculative smoke test
python forge.py quick-test --bundle ~/Models/anemll-forge-bonsai-2.5-27B-64K

# 4. Serve OpenAI-compatible API (Pure ANE, 0 B GPU)
#    IMPORTANT: Pass matching CTX=49152 or CTX=32768 when using a capped compile:
BUNDLE=~/Models/anemll-forge-bonsai-2.5-27B-64K CTX=49152 PORT=8766 scripts/bonsai25_ane_serve.sh   # 48K
# BUNDLE=~/Models/anemll-forge-bonsai-2.5-27B-64K CTX=32768 PORT=8766 scripts/bonsai25_ane_serve.sh   # 32K
# BUNDLE=~/Models/anemll-forge-bonsai-2.5-27B-64K CTX=65536 PORT=8766 scripts/bonsai25_ane_serve.sh   # full 64K
```

## Attribution & Licenses

Created using Bonsai by **[Prism ML](https://prismml.com)** (Copyright 2026-present Prism ML, Inc., Apache-2.0).

- **Upstream target:** [prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit) (revision `aa432fd0e17612f6684e728d4d3c42b6656bcabb`, Copyright 2026-present Prism ML, Inc., Apache-2.0), built from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Copyright 2026 Alibaba Cloud, Apache-2.0).
- **Upstream drafter:** Derived from [ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2) (revision `4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b`, Apache-2.0) and re-distilled for Bonsai 2.5 G4-8 (G4-9 `m6_all3_gptq`).
- See `LICENSE`, `NOTICE`, `MODIFICATIONS.md`, `BONSAI_SOURCE.json`, `QWEN_SOURCE.json`, and `drafter/DFLASH2_SOURCE.json` for full Apache-2.0 notices and provenance.
