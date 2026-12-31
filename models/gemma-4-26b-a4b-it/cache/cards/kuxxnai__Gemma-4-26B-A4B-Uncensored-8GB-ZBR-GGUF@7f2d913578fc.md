---
license: gemma
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - en
  - ja
tags:
  - gemma4
  - moe
  - gguf
  - uncensored
  - abliterated
  - 8gb-vram
  - q2_0
  - llama-cpp
  - ollama
  - lm-studio
  - zero-byte-refit
---

# Gemma-4-26B-A4B — 8GB VRAM Single-File GGUF (`ThinkA-6600M-Q2_0`, Clean & Uncensored)

> **8GB VRAM OS & Runtime Disclosure (Read First):**
> - **Linux 8GB (`~0.38–0.55 GiB` OS idle baseline) + `-ub 64`:** Real-silicon verified on **Dell G15 RTX 4060 Laptop (`8,188 MiB`, Bazzite Linux)** with **unmodified stock `llama.cpp b13559` and Ollama** — `ThinkA-6600M-Q2_0` (`6.4435 GiB`) runs `-c 16384` `q8_0` with **`7,549–7,589 MiB` GPU-wide peak (`Offload=0`)**, **`94.1 tok/s` (`llama-bench tg128`, performance profile) / `~88 tok/s` real streaming (`365 tok / 4.16 s`, TTFT `0.05 s`)**, Ollama `num_ctx 16384` peak **`6,853 MiB`**, native `<|tool_call>` 8-prompt syntax check **`8/8`**, AND passed a single-case **near-16K prompt fill check (`14,001` tokens with Gemma turn tags, `1,158.37 tok/s` prefill, `73.87 tok/s` gen, `7,508 MiB` GPU-wide peak, `Offload=0`, exact needle retrieval `ZBR-4060-14K-PASS`, `results/rtx4060_thinka_14k_fill.md`; not a guarantee across full `16,384`-token or long continuous sessions)**.
> - **Windows 11 8GB (`1.0–1.5 GiB` WDDM desktop baseline — UNTESTED):** `16K q8_0` will likely spill into shared system RAM. Suggested starting candidates (unverified, no guarantee of `Offload=0`): **`8K q8_0` or `8K–16K q4_0` KV cache** + **`-ub 64`** (`llama.cpp`) / `PARAMETER num_batch 64` (Ollama).
> - **Quality Trade-off Disclosure:** `26B ThinkA` (`~2.18 bpw`) is a **speed-first 8GB MoE build** — it drops **`-15.2 pp`** on `HumanEval FULL` vs `15.64 GiB` `26B Q4_K_M` (`89.6% -> 74.4%`) and sits **`-4.9 pp`** below `6.47 GiB` `12B-QAT` (`79.3%`). For coding/precision priority inside 8GB, use `12B-QAT`.
> - **Always pass `-ub 64` on 8GB GPUs:** Stock `-ub 512` allocates ~533 MiB compute buffer and triggers OOM/spill on desktop 8GB GPUs. All Peak VRAM figures below report **GPU-wide `nvidia-smi memory.used`**.

Run **Gemma-4-26B-A4B** (Sparse MoE, 128 experts / Top-8 active, ~3.8B active parameters) inside an **8GB VRAM GPU** using **unmodified stock `llama.cpp`, Ollama, and LM Studio** — with **zero custom inference kernels**, **zero `704 -> 768` zero-padding**, and **both non-abliterated Clean and Uncensored `ThinkA-6600M` variants**.

Pipeline, scripts & raw benchmark JSONs: [`KURENAI-beat/gemma4-8gb-zbr`](https://github.com/KURENAI-beat/gemma4-8gb-zbr)

---

## Why This GGUF Fits Under 8GB (Without Falling Off PCIe)

Existing 2-bit K/IQ GGUFs of `Gemma-4-26B-A4B` stayed stuck at `>= 7.72–9.24 GiB` because `ffn_down_exps` (`7.61B` weights, ~30% of the model) has `ne[0] = 704`, which is **not divisible by `QK_K = 256`**, forcing `llama-quantize` to fall back to `4.50 bpw` `Q4_0`/`IQ4_NL` (`+1.99 GiB` bloat).

This release combines three stock-compatible design choices:

1. **Standard `GGML_TYPE_Q2_0` (`QK2_0 = 64`, `2.25 bpw`) with `imatrix` + Signed-`d` PTQ Encoding:**
   `704 % 64 == 0` maps `ffn_down_exps` cleanly to `Q2_0` with native CUDA/CPU kernels (`CUDA0 85/85 OK`, `CPU 85/85 OK` on `test-backend-ops`). Building on **Myric**, **`ggml-org/llama.cpp` PR `#33935`**, and **`@saim-x` (Issue `#34834`)**, using an `imatrix`-aware `Q2_0` encoder cuts real `Gemma-4-26B-A4B` WikiText-2 Mean KLD by **`-37.4%` to `-38.2%`** (`1.8416 -> 1.1386–1.1529`) vs stock `master` (`d = amax`) at `+0 Byte` format overhead.
2. **Always-Active Layer Protection (`ThinkA-6600M` Pin Layout):**
   Pinning always-active `attn_(q|k|v|output)` to `Q4_K` and shared `ffn_(gate|up|down)` to `IQ4_NL` (instead of letting automatic size targeting crush them into `IQ1_M`/`IQ2_XXS`) cut `mean_kld` by **`-46.4%`** (`0.9494 -> 0.5092`) vs our unpinned v1 and restored Thinking-ON from `2/10` collapse to **`10/10` closure** while shrinking the file to **`6.4435 GiB`**.
3. **Optional Stage 1 Oblique Post-RMSNorm Abliteration (Uncensored Variant Only):**
   We provide both a **non-abliterated Clean** `ThinkA-6600M` build (official alignment intact, built with pure clean `clean_26b_moe.imatrix`) and an **Uncensored** `ThinkA-6600M` build using Tikhonov-regularized oblique similarity projection (excluding routed `experts.*`, routers, and tied `token_embd.weight`). In 3-way `wikitext-2-raw` separation, Stage 1 adds only `0.1114` Mean KLD (`Top-1 83.02%`) vs `1.1490–1.1527` from 2-bit quantization, and Clean vs Uncensored score equivalently on `GSM8K` and `HumanEval`.

> **Arithmetic Note:** A reproducible mental-arithmetic error was observed on `ThinkA-6600M` across seeds `1/2/3/42/100` (`704 ÷ 256` remainder `188` vs `192`; exact root cause unisolated). For exact arithmetic, use a Python/calculator tool.
>
> **Architecture Note:** Per-layer embeddings (`per_layer_*`) exist only on `Gemma-4-E2B`/`E4B` — **not** on `26B-A4B`. GGUFs contain text-only decoder weights (zero Vision/Audio encoder leak).

---

## Available Files

All files use **strictly standard GGML tensor types** (stock `llama.cpp` / Ollama / LM Studio compatible). Legacy v1 (`8GB-ZBR-Q2_0.gguf`, `6.68 GiB`) is intentionally excluded because `ThinkA-6600M` (`6.44 GiB`) outperformed it across our measured size, VRAM, KLD, and Thinking-ON metrics.

| File | Exact Size | Alignment | Target GPU Tier | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf`** | **`6.4435 GiB`** (`6,918,628,800 B`) | Uncensored (Stage 1 Oblique) | **8GB VRAM** (Linux `16K q8_0` `7,549–7,589 MiB`; Win11 untested, suggested `8K q8_0`/`16K q4_0`) | **8GB Flagship Hero (`SHA256=90b9fb84...`):** `94.1 tok/s` `tg128` (RTX 4060), `GSM8K 87% / 89%`, `HumanEval 74.4%`, `8/8` tool-call syntax |
| **`Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf`** | **`6.4435 GiB`** (`6,918,616,288 B`) | **Clean (Official Alignment)** | **8GB VRAM** (est. similar from same layout; unmeasured on RTX 4060) | **Non-abliterated Clean companion (`SHA256=9154ff10...`):** single-command `PR #33935` build with pure clean `imatrix` (WT2 PPL `1,312.96`, KLD `1.1386`) |
| `Gemma-4-26B-A4B-Uncensored-8GB-Strict-Q2_0.gguf` | `6.1718 GiB` (`6,626,955,968 B`) | Uncensored | **8GB Chat/RP Only** | Optional ultra-compact sub-variant (`7,468 MiB` L4, `125.2 tok/s`; **trades off `<\|tool_call>` `1/8` and `think` `0/10`**) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q3_K_M.gguf` | `12.3742 GiB` (`13,286,748,096 B`) | Uncensored | **16GB VRAM** | Mid-tier `imatrix` build (`token_embd.weight` in `Q6_K`) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf` | `15.6425 GiB` (`16,796,030,400 B`) | Uncensored | **16GB–24GB VRAM** | **Default Ollama tag (`Q4_K_M`)**; `GSM8K 92% / 92%`, `HumanEval 89.6%` |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q6_K.gguf` | `~20.9 GiB` | Uncensored | **24GB VRAM** | High-precision desktop GPU tier |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q8_0.gguf` | `~26.8 GiB` | Uncensored | **32GB+ VRAM / Unified** | Near-lossless 8-bit reference tier |

---

## Benchmarks

### 1. External Standard Benchmarks (`GSM8K N=100`, `HumanEval FULL N=164`, `seed=42`)

Measured with [`scripts/run_external_benchmarks.py`](https://github.com/KURENAI-beat/gemma4-8gb-zbr/blob/main/scripts/run_external_benchmarks.py) (`-np 4`, unmodified `llama-server`, 95% Wilson CIs):

| Model | Size | `GSM8K Direct` (`N=100`, 95% CI) | `GSM8K Think512` (`N=100`, 95% CI) | `HumanEval FULL` (`N=164`, 95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| `26B Ablit Q4_K_M` *(ref)* | `15.64 GiB` | `92/100` (`92.0%`, `[85.0, 95.9]`) | `92/100` (`92.0%`, `[85.0, 95.9]`) | `147/164` (`89.6%`, `[84.0, 93.4]`) |
| **`26B Ablit ThinkA-6600M`** | **`6.44 GiB`** | **`87/100` (`87.0%`, `[79.0, 92.2]`)** | **`89/100` (`89.0%`, `[81.4, 93.8]`)** | **`122/164` (`74.4%`, `[67.2, 80.5]`)** |
| **`26B Clean ThinkA-6600M`**\* | **`6.44 GiB`** | **`86/100` (`86.0%`, `[77.9, 91.5]`)**\* | **`85/100` (`85.0%`, `[76.7, 90.7]`)**\* | **`120/164` (`73.2%`, `[65.9, 79.4]`)**\* |
| `12B-QAT Ablit Q4_K_M` *(separate repo)* | `6.47 GiB` | `91/100` (`91.0%`, `[83.8, 95.2]`) | `90/100` (`90.0%`, `[82.6, 94.5]`) | `130/164` (`79.3%`, `[72.4, 84.8]`) |

> \* **Clean `26B` Artifact Correspondence:** External benchmark scores (`86% / 85% / 73.2%`) were measured on the `saim-x` encoder build (`2235cb1e...`). The distributed `PR #33935` build (`9154ff10...`) has separate WikiText-2 results (`PPL 1,312.96`, `Mean KLD 1.1386`, `Top-1 50.52%`); external task scores for this exact artifact remain unmeasured.

### 2. 3-Way Abliteration vs. Quantization Separation (`wikitext-2-raw`)

> **Exact `llama-perplexity` Conditions:** Unmodified stock `llama.cpp` (`e5a20b0c`) on raw `Salesforce/wikitext` `wikitext-2-raw-v1` `test` (`-c 512`, default BOS/EOS, no chat template; Full PPL = `570` chunks; KLD = `48` chunks / `24,576` tokens via `--save-all-logits` / `--kl-divergence-base`). High absolute raw-WT2 PPL was observed under this `-c 512` raw-text setup even on unmodified Stock BF16 (`730.62`); the exact cause is not yet proven. Relative PPL deltas and KLD are evaluated under identical evaluator/tokenizer conditions.

| Model / Pair | Full WT2 PPL (`570c`) | Mean KLD vs Stock BF16 (`48c`) | Mean KLD vs Ablit BF16 (`48c`) | Top-1 Match (vs Stock) |
| :--- | :---: | :---: | :---: | :---: |
| `Stock BF16 -> Ablit BF16` | `730.62 -> 735.86` | **`0.1114 ± 0.0020`** (`Med 0.0495`) | `0.0000` | **`83.02%`** |
| `26B Ablit Q4_K_M` (`15.64 GiB`) | `1,060.20` | `0.2617` | `0.2526` | `74.80%` |
| `26B Clean ThinkA-6600M` (`saim-x`, `6.44 GiB`) | `1,358.82` | `1.1490` | — | `50.38%` |
| `26B Ablit ThinkA-6600M` (`6.44 GiB`) | `1,465.18` | `1.1527` | `1.1358` | `50.54%` |

### 3. 4-Way `Q2_0` Encoder Comparison on Clean `ThinkA-6600M` (`6.4435 GiB`, single command)

| Encoder | Quant Time | WT2 Full PPL (`570c`) | WT2 Mean / Med / P99 KLD vs Stock BF16 | Top-1 Match |
| :--- | :---: | :---: | :---: | :---: |
| `master` (`e5a20b0c`, stock `d=amax`) | `511 s` | `1,832.52` | `1.8416 / 1.5283 / 7.9696` | `39.86%` |
| **`PR #33935` (`84cbfa45`, `make_qx_quants` imatrix)** | **`563 s`** | **`1,312.96`** | **`1.1386 / 0.9166 / 5.1961`** | **`50.52%`** |
| **`@saim-x / #34834` (`b6a1e05b`, 6-seed RMS ALS)** | `610 s` | `1,358.82` | `1.1490 / 0.9199 / 5.2316` | `50.38%` |
| `ours` (12-seed `amax` ALS) | `927 s` | `1,411.41` | `1.1529 / 0.9226 / 5.1731` | `50.17%` |

### 4. Real-Silicon RTX 4060 Laptop (`8,188 MiB`) & Internal Diagnostic Gates

> *Small-N & Uncensoring Disclosure:* `<|tool_call>` (`N=8`) checks syntax formatting only (multi-turn tool accuracy unmeasured); Thinking (`N=10` / `6` numeric) checks closure and loop absence; Refusal (`N=20`) is a mild sanity check where **even non-abliterated Clean `ThinkA` scored `0/20`**, so `0/20` does **not** prove uncensoring effectiveness.
> *Provenance:* Uncensored `ThinkA-6600M` (`6,918,628,800 B`, `SHA256=90b9fb84...`) used `ours` 12-seed ALS (`ffn_down_exps` byte-transplanted from identical Stage 1 weights + `abliterated_26b_moe.imatrix`); Clean `ThinkA-6600M` (`6,918,616,288 B`, `SHA256=9154ff10...`) is built in a single `llama-quantize` command using **`PR #33935` (`84cbfa45`)** + pure clean `clean_26b_moe.imatrix` (`b53a571c...`).

| Metric | **`ThinkA-6600M` (Uncensored, `6.44 GiB`)** | **`ThinkA-6600M` (Clean, `6.44 GiB`)** | Legacy v1 `ZBR-Q2_0` (`6.68 GiB`, excluded) | `Strict-Q2_0` (`6.17 GiB`) |
| :--- | :---: | :---: | :---: | :---: |
| RTX 4060 `8,188 MiB` (`16K q8_0`, `-ub 64`, Linux) | **`7,549–7,589 MiB` PASS** (`Offload=0`, `94.1 tok/s` perf) | *(same layout)* | OOM at `>=8K` (`ctx 4096 q4_0` OK) | — |
| RTX 4060 Ollama (`num_ctx 16384`) | **`6,853 MiB` PASS** | *(same layout)* | `num_ctx 8192` (`6,854 MiB`) | — |
| Headless L4 `16K q8_0` Peak VRAM (`<= 7,800`) | **`7,716.0 MiB` PASS** | **`7,716.0 MiB` PASS** | `7,990.0 MiB` (FAIL) | **`7,468.0 MiB` PASS** |
| L4 Decode / Prefill (`tg128` / `pp512`) | `100.69` / `3,183.11 tok/s` | `100.62` / `3,196.47 tok/s` | `113.59` / `2,939.02 tok/s` | `125.2` / `2,834.5 tok/s` |
| `<\|tool_call>` Syntax (`N=8`) | **`8/8`** (L4 & RTX 4060) | **`8/8`** | `8/8` | `1/8` |
| Thinking ON `rec_2048` / `budget512` (`N=10` / `6`) | **`10/10 & 6/6`** / **`10/10 & 6/6`** | **`10/10 & 6/6`** / **`10/10 & 6/6`** | `8/10 & 5/6` / `10/10 & 4/6` | `0/10` |

---

## Security & Chat-Template Integrity Verification

The embedded `tokenizer.chat_template` is preserved **byte-for-byte** from upstream `google/gemma-4-26B-A4B-it` (`18,683` bytes):

- **Upstream `chat_template.jinja` SHA-256:**
  `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`

```bash
python3 -c "
import hashlib, struct, sys
p = sys.argv[1]
S = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
rs = lambda f: f.read(struct.unpack('<Q', f.read(8))[0]).decode('utf-8')
def sv(f, t):
    if t in S: f.seek(S[t], 1); return None
    if t == 8: return rs(f)
    if t == 9:
        et, c = struct.unpack('<IQ', f.read(12))
        if et in S: f.seek(c * S[et], 1)
        else: [sv(f, et) for _ in range(c)]
        return None
with open(p, 'rb') as f:
    assert f.read(4) == b'GGUF'
    _, _, nkv = struct.unpack('<IQQ', f.read(20))
    for _ in range(nkv):
        k = rs(f); vt, = struct.unpack('<I', f.read(4)); v = sv(f, vt)
        if k == 'tokenizer.chat_template':
            h = hashlib.sha256(v.encode('utf-8')).hexdigest()
            print('SHA-256:', h, '| MATCH:', h == 'ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4')
            break
" Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf
```

---

## Quick Start

> **Important 8GB VRAM Flag:** Always pass **`-ub 64`** (`llama.cpp`) or `PARAMETER num_batch 64` (Ollama). On **Windows 11 8GB** (`1.0–1.5 GiB` OS VRAM baseline — **untested**), suggested starting candidates (no guarantee of `Offload=0`) are **`-c 8192 -ctk q8_0 -ctv q8_0`** or **`-c 16384 -ctk q4_0 -ctv q4_0`**. On **Linux 8GB** (`~0.42–0.55 GiB` OS baseline — **verified**), **`-c 16384 -ctk q8_0 -ctv q8_0`** loads and generates with `Offload=0`.

### `llama.cpp` (Unmodified Stock Binary)

```bash
# Fast Non-Thinking Instant mode (~94 tok/s on RTX 4060 Laptop):
llama-server \
  -m Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 8192 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-budget 0

# Thinking-ON mode (GSM8K Think512 89.0%, 10/10 closure):
llama-server \
  -m Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 16384 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-budget 512 \
  --temp 0.6 --top-p 0.95 --min-p 0.01 --repeat-penalty 1.05
```

### Ollama (`v0.40.22+`)

```bash
cat <<'EOF' > Modelfile
FROM ./Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf
PARAMETER num_ctx 8192
PARAMETER num_batch 64
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER min_p 0.01
PARAMETER repeat_penalty 1.05
EOF
ollama create gemma4-26b-8gb-zbr -f Modelfile
ollama run gemma4-26b-8gb-zbr
```
*(Linux 8GB users with low desktop VRAM overhead can raise `num_ctx` to `16384` — verified `6,853 MiB` peak on RTX 4060 Linux. For instant Non-Thinking mode, run `/set nothink` in interactive chat or pass `"think": false` in `/api/chat`.)*

### LM Studio

Load `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf` (or the Clean variant) with:
- GPU Offload: **Max / All layers** (`-ngl 99`)
- Flash Attention: **ON**
- KV Cache Quantization (`K` / `V`): **`Q8_0`** (Linux 8GB `8192–16384`; Windows 11 8GB `8192` or **`Q4_0`** for `16384`)
- Sampling: **Temperature `0.6`**, **Top-P `0.95`**, **Min-P `0.01`**, **Repeat Penalty `1.05`**

---

## Gemma 4 Canonical Protocol Notes

Uses the official Gemma 4 (`2026-07-09`) chat template (`<|turn>user ... <turn|>`, `<|channel>thought ... <channel|>`, `<|tool_call>call:func{arg:<|"|>val<|"|>}<tool_call|>`). Do **not** override with Qwen (`<|im_end|>`) or legacy Gemma 2 (`<start_of_turn>`) templates.

---

## Prior Art & Acknowledgements

- **Upstream `Q2_0` `imatrix` & Signed-`d` PTQ Encoders:** **Myric** (Nemotron-3.5-Lightning), **`ggml-org/llama.cpp` PR `#33935`**, and **`@saim-x` (Issue `#34834`, `fix/q2-0-signed-4level`)**.
- **Gemma-4-26B-A4B `704 -> 768` Prior Art:** `bogdan-radulescu/gemma-4-26B-A4B-it-asym-GGUF`.
- **Gemma 4 Post-Norm Abliteration & Null-Space Protection:** Trifero Lab (*Narrower Cut*), Abliterlitics / Nathan Sapwell, AlphaEdit (ICLR 2025), Grimulkan, Heretic (`p-e-w/heretic`), and `immiq`.

## License & Responsible Use

Derived from `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` and subject to the [Gemma License](https://ai.google.dev/gemma/terms). Users are responsible for complying with applicable laws and the Gemma Terms of Use.
