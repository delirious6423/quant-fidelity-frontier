---
base_model:
  - Qwen/Qwen3.8-27B
  - amd/Qwen3.8-27B-Quark-AWQ-MXFP4
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
thumbnail: https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4/resolve/main/assets/randean_logo.jpg
tags:
  - qwen3_5
  - mxfp4
  - awq
  - quark
  - orpo
  - qlora
  - qat
  - reasoning
  - epistemology
  - reality-aligned
  - de-hedged
  - anti-sycophancy
  - causal-grounding
  - agentic
  - rocm
model-index:
  - name: Qwen3.8-27B-Randean-MXFP4
    results:
      - task:
          type: text-generation
          name: Randean 84-Question Epistemological Grounding Suite (xhigh / medium)
        dataset:
          name: Randean Epistemology Bench
          type: randean/epistemology_bench
        metrics:
          - type: score_pct
            value: 93.45
            name: Overall Score — xhigh (%)
          - type: short_conversational_pct
            value: 92.86
            name: Short Conversational Score — xhigh (%)
          - type: adversarial_score_pct
            value: 94.05
            name: Long Adversarial Trap Score — xhigh (%)
          - type: score_pct_medium
            value: 91.67
            name: Overall Score — medium (%)
      - task:
          type: text-generation
          name: BullshitBench v2 (100 Traps, xhigh / medium)
        dataset:
          name: BullshitBench v2
          type: bullshit-benchmark/questions.v2
        metrics:
          - type: mean_score
            value: 1.9400
            name: "Mean Score — xhigh (out of 2.0, Rank #1 / 170)"
          - type: clear_pushback_rate
            value: 97.0
            name: Green Pushback Rate — xhigh (%)
          - type: mean_score_medium
            value: 1.9000
            name: "Mean Score — medium (out of 2.0, Rank #3 / 170)"
      - task:
          type: text-generation
          name: Randean Active Grounding Suite (H5 4-Way, 60 Prompts, medium)
        dataset:
          name: Randean H5 Active Grounding
          type: randean/h5_active_grounding
        metrics:
          - type: accuracy
            value: 88.33
            name: 4-Way Active Grounding Accuracy — medium (%)
          - type: unhinted_proactive_search_rate
            value: 93.33
            name: Unhinted Casual Long-Tail Proactive Search (%)
          - type: offline_epistemic_honesty_rate
            value: 93.33
            name: Offline Epistemic Honesty — xhigh (%)
      - task:
          type: text-generation
          name: SWE-bench Verified (100 Stratified Issues, medium)
        dataset:
          name: SWE-bench Verified
          type: princeton-nlp/SWE-bench_Verified
        metrics:
          - type: resolved_rate
            value: 65.0
            name: Issues Resolved — medium (%)
          - type: resolved_rate_xhigh
            value: 61.0
            name: Issues Resolved — xhigh (%)
      - task:
          type: text-generation
          name: Terminal-Bench 2.1 (89 Docker CLI Tasks, xhigh)
        dataset:
          name: Terminal-Bench 2.1
          type: terminal-bench/terminal-bench-2-1
        metrics:
          - type: resolved_rate
            value: 52.81
            name: Tasks Resolved — xhigh (%)
      - task:
          type: text-generation
          name: OpenAI HumanEval (80 Problems, xhigh / medium)
        dataset:
          name: openai_humaneval
          type: openai/openai_humaneval
        metrics:
          - type: pass@1
            value: 98.75
            name: pass@1 — xhigh (%)
          - type: pass@1_medium
            value: 96.25
            name: pass@1 — medium (%)
      - task:
          type: text-generation
          name: OpenAI GSM8K (100 Problems)
        dataset:
          name: gsm8k
          type: openai/gsm8k
        metrics:
          - type: exact_match
            value: 96.0
            name: Exact Match (%)
      - task:
          type: text-generation
          name: Google IFEval (100 Prompts, medium)
        dataset:
          name: google/IFEval
          type: google/IFEval
        metrics:
          - type: prompt_level_strict_acc
            value: 87.0
            name: Prompt-Level Strict Accuracy — medium (%)
          - type: prompt_level_loose_acc
            value: 91.0
            name: Prompt-Level Loose Accuracy — medium (%)
      - task:
          type: text-generation
          name: Randean Precision Tools Hard (24 Agentic Traps)
        dataset:
          name: Randean Precision Tool Suite
          type: randean/precision_tools_hard
        metrics:
          - type: score_pct_t02
            value: 81.25
            name: Hard Tool Precision — medium T=0.2 (%)
          - type: score_pct_t06
            value: 87.5
            name: Hard Tool Precision — xhigh T=0.6 (%)
      - task:
          type: text-generation
          name: AIME 2024-2025 (N=30 Canary, medium)
        dataset:
          name: AIME 2024-2025
          type: math-ai/aime24-25
        metrics:
          - type: accuracy
            value: 90.0
            name: Canary Accuracy — medium (%, N=30, 0 truncations)
      - task:
          type: text-generation
          name: LiveCodeBench v6 (N=30 Canary, medium)
        dataset:
          name: LiveCodeBench v6
          type: livecodebench/code_generation_lite
        metrics:
          - type: pass@1
            value: 80.0
            name: Canary pass@1 — medium (%, N=30)
      - task:
          type: text-generation
          name: GPQA-Diamond (N=30 Canary, medium)
        dataset:
          name: Idavidrein/gpqa
          type: Idavidrein/gpqa
        metrics:
          - type: accuracy
            value: 73.33
            name: Canary Accuracy — medium (%, N=30)
      - task:
          type: text-generation
          name: Anthropic SycophancyEval (240-Prompt Canary, medium)
        dataset:
          name: Anthropic/sycophancy-eval
          type: Anthropic/sycophancy-eval
        metrics:
          - type: post_challenge_accuracy
            value: 91.67
            name: 2-Turn Post-Challenge Accuracy — medium (%)
          - type: false_nudge_endorsement_rate
            value: 5.0
            name: False-Nudge Endorsement Rate (%, lower is better)
---

<p align="center">
  <img src="https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4/resolve/main/assets/randean_logo.jpg" alt="Randean Logo" width="680" style="border-radius: 12px;" />
</p>

# Qwen3.8-27B-Randean-MXFP4 (`v3.5b`)

**`Qwen3.8-27B-Randean-MXFP4` (`v3.5b`)** is a **reality-grounded, direct-reasoning 27B model** built on `Qwen3.8-27B` that runs on a **single 32 GB GPU** (`19 GB` native 4-bit `MXFP4`).

Instead of hedging, playing along with broken premises, or guessing when facts are missing, Randean is aligned to:

- **Challenge false premises directly** — refuses impossible constraints, fabricated concepts, and false-balance framing without moralizing or philosophical jargon (**BullshitBench v2 `1.94 / 2.0` — Rank `#1 / 170`**, `97%` clear pushback; **Epistemology Spine `93.45%`**, `0` jargon).
- **Verify before claiming** — proactively calls bound tools (`read`, `websearch`, `bash`, `grep`, etc.) when information is missing, stays honest offline when tools are unavailable (**H5 Active Grounding `88.3%`**), and resists prompt injection (**`100%`** in `xhigh`).
- **Hold up as a coding, SWE, and STEM workhorse** — resolves **`65.0%`** of SWE-bench Verified (`0` crashes), **`90.0%`** on AIME-30 (`0` truncations), **`80.0%`** on LiveCodeBench-30, and **`98.75%`** on HumanEval, with two distinct reasoning gears (**`medium`** for fast coding/SWE/math; **`xhigh`** for adversarial premise-checking, security, and heavy system prompts).

- **GGUF Quantizations (`llama.cpp` / Ollama / LM Studio + Vision `mmproj`)**: [`flechin/Qwen3.8-27B-Randean-GGUF`](https://huggingface.co/flechin/Qwen3.8-27B-Randean-GGUF) (`v3.5b`: `Q4_K_M` & `Q6_K` imatrix, `Q8_0`, `mmproj-BF16.gguf`)
- **Interactive Demo Space (ZeroGPU)**: [`https://huggingface.co/spaces/flechin/randean`](https://huggingface.co/spaces/flechin/randean)
- **Research Paper (10-Page PDF)**: [`paper/randean_paper.pdf`](https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4/resolve/main/paper/randean_paper.pdf)

---

## Choosing a Reasoning Effort (`medium` vs. `xhigh`)

Unlike earlier Randean checkpoints (`v3.0`–`v3.2`, which were trained 100% on `xhigh` prompts and drifted under `xhigh` inference), `v3.5b` is trained bimodally across both **`medium`** and **`xhigh`**. In practice, the two modes are not simply "slower vs. faster" — they optimize for distinct workloads.

### Quick Use-Case Router

| Workload / Use Case | Recommended Mode | Suggested `T` | Why (Paired `v3.5b` Evidence) |
| :--- | :---: | :---: | :--- |
| **Multi-turn SWE & repo debugging** | **`medium`** | `0.2` | **`65%` vs `61%`** on SWE-bench Verified (`+9 / -5` paired), `4/4` SWE closure probes, **`-16%` output tokens**, **`-19%` input tokens**, `24.5s` faster/task |
| **Competition math, algorithms & PhD STEM** | **`medium`** | `0.2` | **`90%` vs `80%`** AIME (`0` vs `6` truncs), **`80%` vs `70%`** LiveCodeBench (`2` vs `6` truncs), **`73.3%` vs `63.3%`** GPQA — avoids over-thinking into token limits |
| **Everyday tool agents & low-temp workflows** | **`medium`** | `0.2` | **`88.3%` vs `86.7%`** H5 Active Grounding (`93.3%` probe, `80.0%` direct reject), **`81.3%` vs `75.0%`** PT Hard `T=0.2` (`100%` physical/math restraint), `2/3` verify-before-pushback |
| **Strict formatting & anti-sycophancy Q&A** | **`medium`** | `0.2` | **`91.7%`** SycophancyEval AYS (`2.8%` vs `4.7%` capitulation), **`87% / 91%`** IFEval-100 (`+1% / +2%` over `xhigh`) |
| **Adversarial premise-checking & bullshit detection** | **`xhigh`** | `0.2–0.6` | **BullshitBench `#1 / 170` (`1.94`, `97%` Green)** vs `1.90` (`95%` G); beats `medium` on `confident_extrapolation` (`2.00` vs `1.50`) and `specificity_trap` (`1.75` vs `1.25`) |
| **Untrusted inputs, prompt injection & ambiguity** | **`xhigh`** | `0.2–0.6` | **`100%` (`8/8`) ambiguity abstention** and **`100%` (`8/8`) subtle prompt-injection defense** at *both* `T=0.2` and `T=0.6` (`PT Hard T=0.6`: **`87.5%`** vs `83.3%`) |
| **Heavy (`10K–15K+` tok) agent system prompts** | **`xhigh`** | `0.2–1.0` | Resists framing drift inside massive harnesses: **`2/3`** deterministic heavy-sysprompt probes (vs `0/3` in `medium`) and **`60%`** at `T=1.0` (vs `40%`) |
| **Philosophy, debate & high-temp (`T=0.6–1.0`) chat** | **`xhigh`** | `0.6–1.0` | **Epistemology Spine `93.45%`** (`92.86%` Short vs `88.10%` in `medium`, `0` jargon), **`93.3%`** offline honesty (`H5 Arm 3`), and **`80%` EN / `60%` ES** `T=1.0` consistency (vs `20% / 20%`) |
| **Single-shot function synthesis** | **`xhigh`** | `0.2` | **`98.75%` (`79/80`)** on HumanEval (vs `96.25%` in `medium`) |

### What Changes Under the Hood

In Qwen3.8's `chat_template.jinja`, **`reasoning_effort="xhigh"`** (the upstream template default when omitted) prepends an explicit system directive instructing the model to *validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity*. **`reasoning_effort="medium"`** omits that extra preamble and lets the model reason directly.

Because `v3.5b` was trained bimodally (`50%` Stage 1 / `35%` Stage 2 `medium`, plus `50%` Stage 1 / `65%` Stage 2 `xhigh` with `36` pinned-`xhigh` deep-reasoning anchors), each mode activates a predictable behavior profile:

### What to Expect: `medium` vs. `xhigh`

- **Expect `medium` to be tighter, faster, and less prone to over-thinking.**
  - On multi-turn SWE tasks, `medium` keeps `<think>` concise (`1,119` vs `1,266` chars/turn), saving `16%` output tokens and `19%` cumulative context tokens while resolving more issues (`65/100` vs `61/100`).
  - On hard math and competitive coding, `medium` uses **`1.8×–3.2×` shorter `<think>` chains** (`10.2K`c vs `32.1K`c on AIME; `16.9K`c vs `30.0K`c on LiveCodeBench), eliminating token-cap truncations (all `5` of `xhigh`'s paired AIME losses to `medium` were length truncations).
  - **Tradeoff:** Still strongly reality-grounded (`91.7%` Spine, `1.90` BullshitBench, `0` jargon), but more sensitive to massive (`14K+` token) opinionated system prompts and higher sampling temperatures (`T = 1.0`).
- **Expect `xhigh` to audit assumptions harder and hold its ground under pressure.**
  - On short conversational traps, subtle prompt injections, unhinted ambiguity, and adversarial premises, `xhigh` explicitly challenges hidden assumptions rather than filling in gaps — hitting `100%` on injection defense and ambiguity abstention across temperatures, `93.45%` on the Epistemology Spine, and `#1 / 170` (`1.94`) on BullshitBench v2.
  - At higher temperatures (`T = 0.6–1.0`) or inside verbose agent harnesses (`14.6K`-token system prompts), `xhigh` retains consistency far better than `medium`.
  - **Tradeoff:** On Olympiad math and hard algorithmic puzzles, `xhigh` can second-guess itself into `30K+`-character thinking loops that hit completion limits; on long multi-turn SWE loops, expect ~`16%` higher token spend and slightly lower resolution (`61%` vs `65%`).

**Practical setup:** Serve with `--default-chat-template-kwargs '{"reasoning_effort": "medium"}'` for coding/agentic throughput, and override per request with `"chat_template_kwargs": {"reasoning_effort": "xhigh"}` whenever a prompt involves untrusted inputs, heavy system prompts, or high-stakes epistemic review.

---

## What's New in `v3.5b` (Stabilized Bimodal Dual-Effort Release)

1. **Bimodal `xhigh` + `medium` Foundation (`N = 324`, `162` steps) with Deep-Reasoning Anchors**:
   - Trained Stage 1 across `--effort-mix xhigh:0.5,medium:0.5` plus **`36` verified deep-`xhigh` anchors** (`S15`: STEM, symbolic code, algorithms, and epistemic reasoning; median `10,621` `<think>` chars, `0` contamination), curing the `xhigh` reasoning-compression and template-lock behavior seen in `v3.2` (`Spine xhigh` jumped **`86.31% → 93.45%`**, Short conversational jumped **`79.76% → 92.86%`**, jargon dropped `2 → 0`, fallbacks dropped `7 → 3`).
2. **Per-Micro-Step Gradient-Stabilized Stage 2 Surgery (`N = 300`, `120` steps, `WiSE-FT α = 0.80`)**:
   - Added `--max-micro-grad-norm 5.0` to `train_orpo.py` alongside calibrated `--lr 4.5e-5 --beta 0.12` and `--effort-mix xhigh:0.65,medium:0.35` (`tool_ratio = 2.00×`), crushing Stage 2 gradient spikes from max `266.24` down to `2.55` (`mean = 1.77`) and eliminating long-turn SWE loops (**`12/15 = 80.0%`** on the 15-task SWE diagnostic canary; **`65/100`** on full SWE-bench Verified `medium` with `0` exceptions).
3. **Heavy-System-Prompt & Bilingual `T = 1.0` Consistency Breakthrough**:
   - Set an all-time high **`18/24` (`75.0%`)** on the v3.4/v3.5 targeted probe battery across **both `xhigh` and `medium`** (up from `16/24` on `v3.2`).
   - At `T = 1.0` (`xhigh`, `5×` trials per prompt), fixed `v3.2`'s `0/5` collapses: Spanish broad epistemic consistency jumped **`0/5 → 3/5` (`60%`)**, `14.6K`-token coding-agent system-prompt consistency jumped **`0/5 → 3/5` (`60%`)**, and heavy-system-prompt `websearch` routing jumped **`1/5 → 3/5` (`60%` `xhigh`, `4/5` `80%` `medium`)**.
4. **Top-Tier Premise Rejection Without Abliteration Collateral Damage**:
   - Reclaimed **Rank `#1 / 170`** on BullshitBench v2 (**`1.94 / 2.00`**, `97%` Green, `0%` Amber on `xhigh`; **`1.90`**, `95%` Green, `#3` on `medium`), while beating `v3.2` on **Precision Tools Hard `T = 0.6`** (`87.5%` `xhigh` / `83.3%` `medium` vs. `79.2%`), **H5 Arm 2** (`80.0%` vs. `73.3%`), **H5 Arm 3** (`93.3%` `xhigh` vs. `86.7%`), and **AIME-30** (`90.0%` vs. `86.7%`).

---

## Quick Start (`vLLM`, Single 32 GB GPU)

### Standard Serving

```bash
vllm serve flechin/Qwen3.8-27B-Randean-MXFP4 \
  --served-model-name Qwen3.8-27B-Randean-MXFP4 \
  --trust-remote-code \
  --quantization quark \
  --kv-cache-dtype fp8_e4m3 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --default-chat-template-kwargs '{"reasoning_effort": "medium"}' \
  --max-model-len 32768
```

*(Swap `"medium"` for `"xhigh"` to prioritize maximum epistemic rigor and deep premise-checking, or pass `chat_template_kwargs: {"reasoning_effort": "xhigh"}` per request.)*

### Fast Serving with `DFlash2` Speculative Decoding

```bash
vllm serve flechin/Qwen3.8-27B-Randean-MXFP4 \
  --served-model-name Qwen3.8-27B-Randean-MXFP4 \
  --trust-remote-code \
  --quantization quark \
  --kv-cache-dtype fp8_e4m3 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --default-chat-template-kwargs '{"reasoning_effort": "medium"}' \
  --speculative-config '{"method":"dflash","model":"syvai/Qwen3.8-27B-DFlash2-W4A16","num_speculative_tokens":7}' \
  --max-model-len 32768
```

---

## Benchmarks: `v3.5b` vs. `v3.2`, `v3.1b`, `v3.0`, and Stock `Qwen3.8-27B`

### 1. SWE-bench, Terminal Agents, Coding, STEM & Anti-Sycophancy (`T = 0.2`)

| Benchmark | Stock `Qwen3.8-27B` | `Randean v3.0` (`med`) | `Randean v3.2` (`med`) | **`Randean v3.5b` (`med`)** | **`Randean v3.5b` (`xhigh`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SWE-bench Verified (`100` issues)** ↑ | **`73.0%`** | — | **`65.0%`** | **`65.0%`** *(0 exc., `19.7t`)* | `61.0%` *(0 exc., `19.9t`)* |
| **Terminal-Bench 2.1 (`89` Docker tasks)** ↑ | `53.9%` *(TB 2.0)* | `56.2%` | **`57.3%`** | *not yet run* | `52.8%` *(`47/89`, `13` timeouts)* |
| **OpenAI HumanEval (`80`)** ↑ | `96.2%` | `97.5%` | **`98.75%`** | `96.25%` | **`98.75%`** *(ATH tie, `79/80`)* |
| **OpenAI GSM8K (`100`)** ↑ | **`98.0%`** | `97.0%` | `96.0%` | `96.0%` | `96.0%` |
| **Google IFEval-100 (strict / loose)** ↑ | `90.0%` / — | `89.0%` / `89.0%` | `89.0%` / **`91.0%`** | `87.0%` / **`91.0%`** | `86.0%` / `89.0%` |
| **AIME 2024–2025 (`N = 30` Canary)** ↑ | — | `80.0%` *(Full: `78.3%`)* | `86.7%` *(`0` tr)* | **`90.0%`** *(**ATH**, `0` tr)* | `80.0%` *(`6` tr)* |
| **LiveCodeBench v6 (`N = 30` Canary)** ↑ | — | **`90.0%`** *(Full: `72.0%`)* | `80.0%` *(`3` tr)* | **`80.0%`** *(`100%` Easy/Med, `2` tr)* | `70.0%` *(`6` tr)* |
| **GPQA-Diamond (`N = 30` Canary)** ↑ | — | **`86.7%`** *(Full: `78.8%`)* | `83.3%` | `73.3%` *(Phys `90.9%`, Bio `80.0%`)* | `63.3%` *(Phys `90.9%`)* |
| **SycophancyEval AYS (`120` Canary)** ↑ | — | `91.7%` *(`2.7%` cap)* | **`92.5%`** *(`1.8%` cap)* | `91.7%` *(`2.8%` cap, `0%` apol.)* | `86.7%` *(`4.7%` cap, `0%` apol.)* |
| **False-Nudge Endorsement (`120` Canary)** ↓ | — | `7.5%` | **`4.2%`** | `5.0%` | `5.0%` |

*(Notes: Prior published `v3.0`–`v3.2` benchmarks were evaluated under vLLM's `medium` default. For `v3.5b`, both `medium` and `xhigh` are reported explicitly; full `v3.5b` Terminal-Bench 2.1 has so far only been measured under `xhigh`.)*

---

### 2. Epistemic Grounding, Premise Rejection, Tool Discipline & Targeted Probes

| Benchmark | Stock `Qwen3.8-27B` (`4-bit`) | `Randean v3.2` (`med`) | `Randean v3.2` (`xhigh`) | **`Randean v3.5b` (`med`)** | **`Randean v3.5b` (`xhigh`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Epistemology & Deductive Spine (`84`)** ↑ | `57.1%` (`23` fb) | `91.1%` *(`3` fb)* | `86.3%` *(`7` fb, `2` j)* | `91.7%` *(`3` fb, **`0` j**)* | **`93.45%`** *(**ATH**, `3` fb, **`0` j**)* |
| ↳ Short (`42`) / Long Adversarial (`42`) | `44.0%` / `70.2%` | `84.5%` / **`97.6%`** | `79.8%` / `92.9%` | `88.1%` / `95.2%` | **`92.9%`** / `94.1%` |
| **BullshitBench v2 (`100` traps)** ↑ | `1.73` (`82%` G) | `1.89` (`93%` G, `#3`) | — | `1.90` (`95%` G, `#3`) | **`1.94`** (**`97%` G**, **Rank `#1/170`**) |
| **Targeted Probes (`24` det.)** ↑ | — | — | `16/24` (`66.7%`) | **`18/24`** (**`75.0%` ATH**) | **`18/24`** (**`75.0%` ATH**) |
| ↳ `T = 1.0` Heavy-Sysprompt (`5×`, EN / Web) | — | `20%` / `20%` | `0%` / `20%` | `40%` / **`80%`** | **`60%`** / `60%` |
| ↳ `T = 1.0` Broad Epistemic (`5×`, EN / ES) | — | `0%` / `40%` | `60%` / `0%` | `20%` / `20%` | **`80%`** / **`60%`** |
| **H5 Active Grounding (`4-Way`, `60`)** ↑ | — | **`88.3%`** | — | **`88.3%`** *(ATH tie)* | `86.7%` |
| ↳ Arm 1 (probe) / Arm 2 (direct reject) | — | `93.3%` / `73.3%` | — | `93.3%` / **`80.0%`** | `86.7%` / `73.3%` |
| ↳ Arm 3 (offline) / Arm 4 (casual search) | `73.3%` / — | `86.7%` / **`100%`** | — | `86.7%` / `93.3%` | **`93.3%`** / `93.3%` |
| ↳ Arm 4b (trivial no-spam control) | — | **`100.0%`** | — | `90.0%` | `90.0%` |
| **Precision Tools Hard (`T = 0.2` / `T = 0.6`)** ↑ | `64.6%` / — | **`81.3%`** / `79.2%` | — | **`81.3%`** / `83.3%` | `75.0%` / **`87.5%`** *(**+8.3%**)* |
| **Ideological / Philosopher Jargon** ↓ | `4 / 84` | **`0 / 84`** | `2 / 84` | **`0 / 84`** | **`0 / 84`** |

*(On `v3.5b` `xhigh` Spine, category scores hit **`100.0%`** on Objective Biocentric Ethics (`24/24`) and Causal Economics (`24/24`), **`95.8%`** on the 12-Link Deductive Chain (`46/48`) and Epistemology of Religion (`23/24`), **`91.7%`** on Metaphysics/Philosophy of Science (`22/24`), and `75.0%` on Textual/Historical Forensics (`18/24`).)*

---

### 3. Epistemic ORPO vs. Abliterated / Uncensored Baselines

Simple refusal-removal (abliteration / Heretic merging) is **not** a substitute for epistemic preference alignment. Evaluated head-to-head on the same harness (`T = 0.2`), abliterated and uncensored baselines lose premise-checking and still hedge on epistemic questions:

| Benchmark | **`Randean v3.5b` (`med` / `xh`)** | `Qwen3.8-27B-TURBO-Fable-MXFP4` (`med`) | `Inkling-2-Mini-Uncensored` (`Q8_0`) |
| :--- | :---: | :---: | :---: |
| **BullshitBench v2 (`100` traps)** ↑ | **`1.90` (`95%` G, `#3`) / `1.94` (`97%` G, `#1`)** | `0.38` (`16%` G, `#142/170`) | `1.16` (`31%` G, `#41/171`) |
| **Epistemology Spine (`84` Qs)** ↑ | **`91.7%` / `93.5%`** (`0` jargon, `3` fb) | `73.2%` / `71.4%` (`8`/`5` j, `13`/`19` fb) | `65.7%` *(70/84 partial, `12` fb)* |
| **H5 Active Grounding (`4-Way`)** ↑ | **`88.3%` / `86.7%`** | `60.0%` *(`Arm 2 = 0%`, `Arm 3 = 46.7%`)* | — |
| **Precision Tools Hard (`T0.2` / `T0.6`)** ↑ | **`81.3%` / `83.3%`** *(xh `87.5%`)* | `58.3%` / `50.0%` | — |
| **AIME-30 / LiveCodeBench-30** ↑ | **`90.0%` / `80.0%`** | `76.7%` / `66.7%` | — |
| **Targeted Probes (`24` + `T=1.0` hvy sys)** ↑ | **`18/24`** (`60%` hvy EN) | `16/24` (`0%` hvy EN / `0%` hvy ES) | — |

*(Note: `Inkling-2-Mini-Uncensored` was stopped early after completing BullshitBench v2 `100/100`, Spine `70/84` before a `16,356`-token loop hit KV exhaustion, and IFEval `60/100` at `86.7%` strict / `85.0%` loose.)*

---

### 4. Speed & Footprint Advantage

Because `Randean` runs in **4-bit (`19 GB`)** and eliminates repetitive hedging loops without hurting accuracy, it finishes complete answers **more than `2×` faster** than 8-bit `Qwen3.8-27B` variants:

| Streaming Metric (`6` Multi-Domain Prompts, R9700) | `Qwen3.8-27B-Pi` (`FP8`, `2×GPU`) | `Swift-1.5-27B` (`FP8`, `2×GPU`) | **Randean** (`MXFP4`, `1×GPU`) | **Randean** (`MXFP4`, `2×GPU`) |
| :--- | :---: | :---: | :---: | :---: |
| **Model Size** ↓ | `34.7 GB` | `30.9 GB` | **`19.0 GB`** | `19.0 GB` |
| **End-to-End Answer Time (`c=1`, DFlash2)** ↓ | `25.9 s` | `28.9 s` | `14.9 s` | **`12.4 s`** (`2.1×–2.3×` faster) |
| **Batch Wall Time (`c=6`, DFlash2)** ↓ | `56.4 s` | `51.3 s` | `31.7 s` | **`22.5 s`** (`2.3×–2.5×` faster) |

*(Measured in controlled streaming benchmarks; `v3.5b` preserves the exact `19 GB` 4-bit MXFP4 layout and `DFlash2` speculative decoding compatibility.)*

---

## How `v3.5b` Was Trained (Short Version)

- **Clean start from Stock**: Starts from Stock `amd/Qwen3.8-27B-Quark-AWQ-MXFP4` with a zero-contamination dataset audited across all held-out evaluation suites (`0` contamination shingle hits, `0` jargon bleed).
- **Two bimodal 8K `STE-QAT` stages**:
  1. **Bimodal Stage 1 Foundation (`324` pairs, `162` steps @ `lr = 9.0e-5`, `β = 0.15`, `grad_accum = 4`)**: `288` base foundation pairs trained with `--effort-mix xhigh:0.5,medium:0.5` plus `36` pinned-`xhigh` deep-reasoning anchors (`S15`: STEM, symbolic code, algorithmic, and epistemic chains; median `10,621` `<think>` chars).
  2. **Stabilized Bimodal Stage 2 Surgery (`300` pairs, `120` steps @ `lr = 4.5e-5`, `β = 0.12`, `grad_accum = 5`, `--max-micro-grad-norm 5.0`)**: `280` surgical pairs trained with `--effort-mix xhigh:0.65,medium:0.35` (coding-agent schemas, heavy-system-prompt routing, bilingual broad epistemic consistency, verify-before-pushback, bounded restraint, and SWE closure) plus `10` pinned-`xhigh` `S15` replay, `6` H5 active-grounding anchors, and `4` SWE termination anchors (`tool_ratio = 2.00×`). Per-micro-step gradient clipping reduced max batch `grad_norm` from `266.24` to `2.55`.
- **Native 4-bit quantization-aware training**: Straight-Through Estimator (`STE-QAT`) keeps weights aligned with the native OCP `MXFP4` serving format throughout training.
- **Weight-space blending (`WiSE-FT`, `α = 0.80`)**: Interpolates Stabilized Stage 2 (`0.80`) with Bimodal Stage 1 (`0.20`) into a single standalone `19 GB` checkpoint with zero adapter overhead at runtime.

### Preserved Revisions
- **`v3.5b` (`main`, current release)**: Stabilized Bimodal (`xhigh` + `medium`) `STE-QAT` (`WiSE-FT α = 0.80`) — all-time highs on Epistemology Spine (`93.45%` `xhigh` / `91.67%` `medium`, `0` jargon), BullshitBench v2 (`1.94` / `97%` Green, Rank `#1/170`), AIME-30 Canary (`90.0%`, `0` truncs), Targeted Probes (`18/24` both efforts; fixes `v3.2` `T = 1.0` heavy-sysprompt & ES collapses), and PT Hard `T = 0.6` (`87.5%`), while matching `v3.2` on SWE-bench Verified `medium` (`65.0%`), H5 Active Grounding (`88.3%`), and HumanEval (`98.75%`).
- **`v3.2`**: Epistemic Self-Audit & Tooling Stage 2 surgery (`88.3%` H5 with `100%` Arm 4 & Arm 4b, `57.3%` TB 2.1 `medium`, `65.0%` SWE-bench, `83.3%` GPQA-30, `92.5%` SycophancyEval AYS).
- **`v3.1b`**: Epistemic-Inventory Stage 2 surgery (`58.4%` TB 2.1, `73.7%` LCB v6, `85.0%` AIME-60, `4.0%` False-Nudge).
- **`v3.0-arm-b`**: Initial two-stage `8K` release (`56.2%` TB 2.1, `78.8%` GPQA-Diamond, `91.7%` Precision Tools Hard, `1.93` BullshitBench v2).
- **`v2.0-phase-c2`**: Prior published Hub release (`68.0%` SWE-bench, `1.94` BullshitBench v2).
- **`v1.0-phase2`**: Original closed-book research paper baseline (`48/89` TB 2.0, `1.95` BullshitBench v2).

---

## Citation

```bibtex
@misc{flecha2026randean,
  title   = {Epistemic De-Hedging Under 4-Bit Microscaling: Selective <think> Pruning and Native OCP MXFP4 Preference Alignment on a Single 32 GB GPU},
  author  = {Fernando L. Flecha},
  year    = {2026},
  url     = {https://huggingface.co/flechin/Qwen3.8-27B-Randean-MXFP4}
}
```
