---
license: mit
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash-1017
pipeline_tag: image-text-to-text
language:
  - en
tags:
  - gewu-w
  - weierstrass
  - math
  - mathematical-reasoning
  - conjecture-counterexample
  - codex-harness
  - post-training
  - long-context
  - sglang
---

<div align="center">

<img src="assets/gewu-w-logo.png" width="340" alt="Gewu-W (Gewu-Weierstrass)">

**Gewu-W (Gewu-Weierstrass)** — *A Mathematical Specialist Model for Conjecture Disproof and Explicit Counterexample Construction*

OntoVira Team

<p align="center">
  <a href="https://huggingface.co/ontovira/Gewu-W" style="display: inline; white-space: nowrap;"><img src="assets/icons/huggingface.svg" width="18" height="18" style="display: inline-block; vertical-align: -3px; margin: 0;" alt=""> <b>Model</b></a>
  &nbsp;·&nbsp;
  <a href="#evaluation-results" style="display: inline; white-space: nowrap;">📊 <span>Evaluation Results</span></a>
  &nbsp;·&nbsp;
  <a href="#quickstart" style="display: inline; white-space: nowrap;">⚡ <span>Quickstart</span></a>
  &nbsp;·&nbsp;
  <a href="#license" style="display: inline; white-space: nowrap;">📜 <span>MIT License</span></a>
</p>

</div>

## Introduction

**Gewu-W** (**Gewu-Weierstrass**) is a mathematical specialist model built for **mathematical conjecture disproof and explicit counterexample construction**. The **"W"** in **Gewu-W** pays tribute to **Karl Weierstrass** (1815–1897)—celebrated for rigorizing mathematical analysis and constructing the classic **Weierstrass function**, everywhere continuous yet nowhere differentiable, one of the most iconic counterexamples in mathematical history that overturned long-held analytical intuition—directly echoing the model's core identity as a **counterexample-finding specialist**.

Post-trained from [**DeepSeek-V4.1-Flash-1017**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (1M context window) on **high-quality frontier mathematical research trajectories** collected under the **Codex harness**, **Gewu-W** achieves substantial improvements on the Codex-based **Gewu Conjecture Bench** under zero problem overlap, while generalizing cleanly to elite competition mathematics (*MathArena APEX 2025*) and **scientific computing** (*SciCode-Verified*).

![Gewu-W Core Reasoning Benchmark Performance](assets/gewu_w_core_benchmarks.png)

## Highlights

- **Frontier Mathematical Research Trajectories in Codex Harness.** Training data originates from authentic long-horizon agent trajectories solving open-ended research-grade mathematical tasks inside the **Codex harness**, capturing the complete research loop across literature review, proposition reduction, candidate counterexample construction, and programmatic verification via terminal tool execution.
- **Breakthrough Performance on Hard Conjecture Disproof.** On the Hard split (12 problems) of *Gewu Conjecture Bench*, **Gewu-W** lifts **Best@4** by **+25.00 pp** to **83.33% (10/12)**—leading **Qwen 4 Max (50.00%, 6/12)** by **+33.33 pp** (+4 problems solved) and narrowing the Best@4 gap to proprietary flagship **GPT-6.1 Sol (100.00%)** down to **2 problems**.
- **Cross-Branch Generalization Under Zero Problem Overlap.** Without direct task-specific training samples on downstream benchmarks, **Gewu-W** reaches **100.00% Best@4** (**77.08% Avg@1**, **+10.42 pp**) on *MathArena APEX 2025* and **89.06% Avg@1** (**+5.47 pp**, **94.43%** sub-step pass rate) on *SciCode-Verified*, while keeping 1M long-context comprehension (*LongBench v2* **69.53%**) consistent with the base model.
- **Adaptive Compute & Closed-Loop Computational Verification.** Trajectory statistics on *Gewu Conjecture Bench* show deeper exploratory and verification effort on hard conjectures (**+18.2%** terminal commands and **+26.2%** search calls, e.g., verifying algebraic identities via SymPy) alongside **55.7%** faster convergence on medium conjectures.

## Quickstart

### Download Weights

```bash
export MODEL_PATH="$HOME/models/Gewu-W"
hf download ontovira/Gewu-W --local-dir "$MODEL_PATH"
```

### Serving with SGLang

Serve with an **SGLang** release supporting `deepseek_v41` (e.g., `lmsysorg/sglang:v0.5.21-cu130` or newer):

```bash
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name Gewu-W \
  --tp-size 8 \
  --context-length 1048576 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000
```

### OpenAI-Compatible API Call

For mathematical reasoning and agentic tool use (such as **Codex** paired with Best-of-N sampling), we recommend `reasoning_effort="max"`, `temperature=1.0`, and `top_p=0.95`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Gewu-W",
    "reasoning_effort": "max",
    "temperature": 1.0,
    "top_p": 0.95,
    "max_tokens": 65536,
    "messages": [
      {
        "role": "user",
        "content": "Determine whether the following mathematical conjecture holds; if false, construct an explicit counterexample together with a verification script and rigorous disproof..."
      }
    ]
  }'
```

## Evaluation Results

All evaluations enable `reasoning_effort=max`. `Avg@1` denotes mean accuracy across 4 independent runs per problem, and `Best@4` denotes the fraction of problems solved at least once across 4 runs. **Gewu Conjecture Bench** evaluates 30 research-grade mathematical conjecture problems (18 Medium + 12 Hard) inside the **Codex harness**, requiring explicit counterexample construction satisfying all hypotheses and a rigorous disproof; all other benchmarks follow standard single-turn evaluation.

| Benchmark | Capability Dimension | **Gewu-W Avg@1** | **Gewu-W Best@4** | Post-Training Gain & Highlights |
| --- | --- | ---: | ---: | --- |
| **Gewu Conjecture Bench (Hard, 12)** | Frontier conjecture disproof & counterexamples | **41.67%** | **83.33%** | Hard split Best@4 **+25.00 pp** |
| **Gewu Conjecture Bench (Medium, 18)** | Frontier conjecture disproof & counterexamples | **56.94%** | **88.89%** | Medium split Best@4 **+11.11 pp** |
| **MathArena APEX 2025 (12)** | Elite competition mathematical reasoning | **77.08%** | **100.00%** | Avg@1 **+10.42 pp**, 100% Best@4 coverage |
| **SciCode-Verified** | Scientific computing programming | **89.06%** | **96.88%** | Avg@1 **+5.47 pp** (94.43% step pass rate) |

![Gewu Conjecture Bench Cross-Model Comparison](assets/gewu_conjecture_bench_comparison.png)

On the most discriminating **Hard split (12 problems)**, **Gewu-W** leads **Qwen 4 Max** on both metrics: **Avg@1** reaches **41.67%** (**+4.17 pp** over Qwen 4 Max), and **Best@4** climbs to **83.33% (10/12 problems)**, outperforming open-weight baselines and leading **Qwen 4 Max (50.00%, 6/12 problems) by +33.33 pp** (+4 problems solved) while narrowing the Best@4 gap to proprietary flagship **GPT-6.1 Sol (100.00%)** down to **2 problems**.

## Model Specification

| Attribute | Gewu-W (Gewu-Weierstrass) |
| --- | --- |
| Base checkpoint | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| Architecture | Mixture-of-Experts (`deepseek_v41`) |
| Eponym | Karl Weierstrass (1815–1897), pioneer of counterexample-driven analysis |
| Maximum context | 1,048,576 tokens (1M) |
| Core specialty | Mathematical conjecture disproof, explicit counterexample construction, scientific coding |
| Recommended harness | Codex / code-execution agent harnesses with `reasoning_effort="max"` & Best-of-N |

## License

**Gewu-W** is released under the [MIT License](LICENSE), following the MIT license terms of [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
