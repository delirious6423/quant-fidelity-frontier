---
license: apache-2.0
base_model:
- prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- Qwen/Qwen3.8-27B
library_name: llama.cpp
pipeline_tag: image-text-to-text
tags:
- gguf
- mtp
- agentic
- tool-calling
- vision-language
---

<div align="center">
<img src="Logoico.webp" width="180" alt="Jack Kernel logo" />
</div>

<div align="center">

<h1>Jack Kernel — Version 1 Open Source Coming Soon</h1>

<h3>Programmable Cognition, Deterministic Control</h3>

<p><a href="https://github.com/mlangford75-lgtm/Jack-Kernel"><strong>Jack Kernel — Official GitHub Repository</strong></a></p>

<p><em>Probabilistic cognition may propose, but deterministic software must dispose.</em></p>

</div>

---

# Jack-v.3-Sub-Agent-MTP

**Jonathan Michael Langford**  
Independent Researcher  
Lead Architect, Jack Kernel  
Email: `mlangford75@protonmail.com`

## Note from JML

For the intended configuration:

| Setting | Value |
|---|---|
| Repeat Penalty | 1.1 |
| Top K | 20 |
| MTP Max | 2 |
| MTP Min | 0 |

Use the included vision encoder / multimodal projector. The vision projector should be loaded when using the model so the full VL is available.

Initial local testing has shown strong results with Q4 KV cache for subagent tasks.

Q4 KV cache has provided a strong early balance between memory efficiency and observed model quality in local testing. This is an initial behavioral observation, not a recommendation or a claim that Q4 KV cache is universally optimal across every runtime, context length, GPU, or workload.

On a mix of thinking on and thinking off orchestration, 20 concurrencies at 256,000 context limit and Q4 KV Cache has been successful on 16 GB VRAM.

— JML

## Benchmark Results

**Trust Me, Bro: 110%**

---

# Trace-Driven Anchor Calibration

*Technical whitepaper — empirical calibration & reference specification*

Eliminating Regressive Looping and Multi-Turn Tool Failures in an Aggressively Quantized 27B MTP Model via In-Place Chat Template Hygiene and `output.weight` Row Scaling

Validated artifact (as reported): `Jack-v.3-Sub-Agent-MTP.gguf` (tested as `Jack-LeanTemplate.gguf`; 7.37 GiB, 866 tensors, 49 KV pairs, 1 MTP layer). Stock base reference: `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`. Updated December 23, 2026.

## Executive Summary

Aggressively quantized reasoning models (here, 2.25 bits per weight on the output projection) frequently match full-
precision token predictions 95%+ of the time under teacher forcing, yet break down in closed-loop agentic workflows—
entering circular self-doubt spirals (“Wait... Actually... Let me reconsider...”) or violating multi-turn tool protocols. We
hypothesize that reasoning RL concentrates disproportionate control power inside less than 1% of the vocabulary: control-
flow bifurcation tokens operating on razor-thin margins.
Across controlled iterations and a final 5-arm 2×2 isolation on deep multi-turn/tool workflows (3 seeds: 6, 523, 911 ; 15
runs per arm; top_k = 20 ; max_tokens = 32768 ), combining a lean, literal-tag-free chat template ( SHA-256:
3103d9d3f834b75a ) with FP16 block-scale tuning on 14 of 248,320 rows (0.0056%) of output.weight achieved 15/15
(100.0%) pass rate, 49,972 reasoning tokens, 0 tool-turn prose leaks, 0 stub calls, and 0 timeouts—outperforming
both xhigh -locked Base ( 14/15 , 50,944 r_tok, 10 leaks) and Lean Template-Only with 0 tuned rows ( 13/15 , 79,572
r_tok, 0 leaks).

### Why It Works

- **Quantization does damage that standard metrics miss:** Perplexity and top-1 next-token accuracy can look fine while free-running behavior degrades; testing closed-loop reasoning and agentic sessions looks directly where the failure happens.
- **High-leverage control tokens steer reasoning:** Because a small set of control-flow tokens carries disproportionate steering power inside `<think>`, small, targeted adjustments to them change trajectory behavior far more than generic fixes.
- **Template hygiene is cheap and reversible:** In-place chat template fixes (removing literal control tags from prose, stripping prior tool-turn narration) are a low-risk, zero-retraining way to eliminate protocol breakdowns.
- **Controlled isolation separates signal from noise:** Pairing a matched template-only arm (`0` tuned rows) with unseen seeds and long-horizon runs isolates the real two-layer effect from variance.

## 1. Problem Statement & Core Hypothesis
Aggressive 2-bit / ternary quantization makes large reasoning models practical on local consumer GPUs, often with minimal
degradation on standard teacher-forced metrics such as perplexity or top-1 next-token accuracy. Yet in free-running agentic and
Model Context Protocol (MCP) sessions, users encounter sharp behavioral regressions:

Regressive self-doubt loops: Circular reopening of settled decisions, redundant re-audits, dead-end searching, and self-
sabotage (finding the right solution inside `<think>` and then talking itself out of it).
Tool-protocol breakdowns: Leaking status narration before tool calls after receiving tool outputs, emitting malformed/stub
tool calls, or bundling dependent calls in parallel.

Why standard metrics miss it: Teacher-forced evaluation resets the model to the ground-truth prefix at every step, masking
small probability shifts that compound across rollouts. More fundamentally, tokens do not carry equal causal power:

Content and syntax tokens (>95% of steps) generally sit on wide logit margins; minor quantization perturbations rarely
derail trajectories.
Control-flow / bifurcation tokens (<1% of the vocabulary)—such as Wait / sp-wait , Actually / sp-actually , Let ,
Hmm , sp-reconsider , and structural delimiters—act as branch switches learned during RL post-training. At genuine decision
boundaries inside `<think>` , a small quantization shift can flip a healthy self-check into a multi-thousand-token stall.

Design Objective: The goal is not shorter thinking blocks—long reasoning and pauses that catch real bugs are desirable. The
goal is stabilizing stochastic execution directly inside a single portable GGUF binary via exact byte-length header edits and non-
compounding FP16 block-scale adjustments, preserving all 866 tensor offsets, MTP draft-head alignment ( output.weight is
shared with blk.64.nextn.shared_head_norm.weight ), and zero runtime overhead across LM Studio, llama.cpp , and Jan.ai.

## 2. Repeatable Calibration & Testing Methodology
To avoid blind hyperparameter guesswork, client-cache artifacts, or reward hacking (reducing loops by cutting reasoning short),
calibration followed a strict three-stage protocol:

### Stage 1: Read-Only Controls & Hard Binary Guardrails
Equalized xhigh Base reference: Because LM Studio ignores reasoning_effort: "xhigh" unless baked into the template,
the read-only Base GGUF ( Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf ) received only the exact Qwen 3.8 27B xhigh template
lock ( SHA-256: 54c85591d7c18a8e , factory stock c3cf9e34abf4f9e3 ) for fair comparison.
Exact-layout in-place patching: Edits touched only tokenizer.chat_template (exact 8,952 bytes via trailing {# ... #}
comment padding), scalar metadata, and FP16 block scales inside output.weight . All rows were computed directly from
untouched Base stock bytes (never compounded).
Bounds & independent read-back verification: Patching asserted strict byte bounds on output.weight ( [11121920,
368702720) , because t.data_offset in gguf-py is already absolute), confirmed rest_eq == True on non-scale bytes, and
verified token_embd.weight and all other 865 tensors remained byte-identical to Base.
Cache & sampling discipline: LM Studio was restarted (or loaded from a fresh filename) after template edits to defeat in-
memory template caching. Sampling was locked explicitly across runs: temperature = 1.0 , top_p = 0.95 , min_p = 0.05 ,
top_k = 20 , and max_tokens = 32768 so productive traces never truncated artificially while true stalls clearly hit
finish_reason: "length" .

### Stage 2: Fixed-Seed Trace Diagnosis & One-Knob Bisection
Fixed-seed counterfactuals ( seed = 6 ): Holding seed = 6 constant during single-model tuning isolated the exact token
branch where a single template or row-scale edit altered behavior.
Qualitative trace triage before weight edits: Every imperfect trace was read directly to distinguish productive hesitation
(catching real edge cases/bugs) from regressive spirals or template formatting traps. Template defects were fixed first; weights
were damped only on verified backtrack triggers and bisected immediately if a real bug catch was lost.

### Stage 3: 2×2 Isolation & Multi-Seed Verification
Candidate builds were frozen and tested against both xhigh -locked Base ( 0 tuned rows) and a matched Template-Only control
( 0 tuned rows) across paired seeds ( 6 plus fresh unseen random seeds 523 and 911 ), scoring objective unit-test/tool pass
rate, reasoning token efficiency, tool-turn leaks, stub calls, and length timeouts.

## 3. Key Empirical Discoveries from Trace-Driven Iteration
Four concrete findings emerged during development—each directly shaping the final Jack-v.3-Sub-Agent-MTP.gguf
specification:

### 3.1 Literal Control-Token Self-Termination in Template Prose
Earlier template drafts quoted literal special control tokens inside natural-language instructions (e.g., “complete your design inside
`<think>`...`</think>` ” and “no text between `</think>` and `<tool_call>` ”). Raw traces across multiple tasks caught the model
paraphrasing its instructions mid-thought and emitting the real special token ( 248069 `</think>` or 248058 `<tool_call>` ) mid-
sentence—physically chopping `<think>` in half, spilling text into visible output, and hijacking the tool parser into dummy "..."
stub calls ( TC0 ). Scrubbing all literal tag spellings from instruction prose (retaining them strictly in the XML schema block and
Jinja delimiters) dropped single-turn content leaks to 0/11 and eliminated stub TC0 errors (3 → 0).

### 3.2 Why Initial Generalization Failed (Phase 3 Diagnostic)
An intermediate Phase 3 evaluation on 6 mostly short single-turn unseen tasks (seeds 107, 419, 883 ; 18 runs/arm) revealed
that widening top_k to 40 paired with an exit pull on `</think>` ( 1.0251 ) degraded coding performance (Table 5.1). Restoring

top_k = 20 and resetting `</think>` to stock 1.0000 immediately recovered +1 pass and cut −14,861 r_tok ( −13.2% ), while
confirming that Base xhigh struggled specifically on multi-turn agentic workflows ( 0/3 ) rather than short single-turn prompts.

### 3.3 Bisecting Productive vs. Regressive Hesitation ( sp-wait Discovery)
Raw trace inspection on deep_stateful_txn_kv ( seed = 6 ) exposed an unmonitored lowercase BPE backdoor— sp-wait
( Ġwait , ID 3655 )—firing 20+ times in phrases like “No wait —” and “Hmm, wait” to reopen already-settled design decisions 6
times in a row ( 12,137 r_tok, 1,441 -char leak). Critically, sp-wait also fired twice at the exact moment the model caught a real
_DELETED sentinel shadowing bug. Bisecting ID 3655 alongside restoring sp-reconsider ( 37781 ) from 0.85 → 0.75 exposed
the exact precision boundary:

sp-wait = 1.00 , sp-reconsider = 0.85 (Iter 6): 12,137 r_tok — caught _DELETED , but spiraled through 6 post-decision
reopens and leaked 1,441 chars ( FAIL ).
sp-wait = 0.90 , sp-reconsider = 0.75 (Iter 7): 4,806 r_tok ( −60% ) — eliminated the leak, but suppressed “No — wait” too
strongly and missed the real _DELETED bug ( FAIL ).
sp-wait = 0.95 , sp-reconsider = 0.75 (Iter 8): 6,693 r_tok ( −45% ) — preserved the real _DELETED catch, eliminated the
leak, and swept the 5-task deep suite 5/5 ( PASS ).

WHY A 14-TOKEN SET WORKS WITHOUT ENDLESS LEXICAL WHACK-A-MOLE

Damping top-tier verbal tics (and their sp- twins) does not push looping flatly into dozens of rare synonyms: softmax
redistributes shaved probability mass proportionally to all competitors by exp(z_j) (favoring productive continuations or
`</think>` sitting just behind the attractor), while min_p = 0.05 zeroes out weaker synonyms sitting > 3.0 logits below
top-1. Calibration only needs to calm the tightly clustered RL attractors above the productive floor.

### 3.4 Removing Redundant Prompt Anxiety & Post-Tool Narration
Even with tuned weights, repeating the thorough-design mandate in both `<IMPORTANT>` bullet 3 and a per-user-turn
pre_tool_gate induced hyper-anxious overthinking ( 97,129 r_tok across 3 seeds, 12/15 , 2 stubs). Stripping those two
redundant prompts while adding a single concise anti-narration rule inside the role: "tool" closing branch (template
3103d9d3f834b75a ) cut r_tok by −48.5% and wiped out post-tool prose leaks from 10 → 0 .

## 4. Verified Final Specification ( Jack-v.3-Sub-Agent-MTP.gguf )
Verified directly on disk against untouched Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf (all 865 other tensors—including
token_embd.weight —and all non-scale weight bytes inside output.weight are 100% byte-identical to Base):

| GGUF component | Verified final state vs. stock base (as reported) |
|---|---|
| Scalar metadata | `general.name = Jack-v.3-Sub-Agent-MTP`; `general.sampling.top_k = 20`; top_p = 0.95, min_p = 0.05, temp = 1.0 unchanged |
| Chat template | Offset 11061645; exact 8,952 bytes; SHA-256 prefix `3103d9d3f834b75a` (factory `c3cf9e34abf4f9e3`; xhigh base `54c85591d7c18a8e`) |
| Template behavior | Verbatim Qwen 3.8 27B xhigh lock when thinking is active; reasoning_effort none disables thinking; no literal control tags in prose; removed redundant pre_tool_gate and IMPORTANT bullet 3; post-tool anti-narration rule; finish reading and patching before tests; exact schema/no guessing, stop after two failed checks plus fallback, check each item once; blank prior tool-turn prose and omit empty thinking history. |
| Output weights | 14 of 248,320 rows scaled, FP16 block scales only; rest_eq=True on all 14; exit token restored to stock; all other 865 tensors byte-identical to base. |

Verified output.weight Row Scale Ratios (14 Active Rows + Stock `</think>` )

| Token ID | Token | Ratio vs. Base | Calibrated role |
|---|---|---:|---|
| 37781 | sp-reconsider | 0.7500 | Suppress circular post-decision reset verb |
| 9764 | Let | 0.8501 | Damp line-initial detours |
| 6558 | sp-Let | 0.9200 | Damp mid-sentence restarts |
| 50821 | Actually | 0.8500 | Damp reopening settled decisions |
| 32645 | sp-Actually | 0.9199 | Damp mid-paragraph pivots |
| 3404 | sp-actually | 0.9000 | Damp mid-sentence reversals |
| 77264 | Hmm | 0.8799 | Damp stalling combo starter |
| 85152 | sp-Hmm | 0.9200 | Damp stalling bridges |
| 13784 | Wait | 0.9201 | Damp false-alarm self-doubt |
| 13428 | sp-Wait | 0.9500 | Damp mid-sentence self-doubt |
| 3655 | sp-wait | 0.9500 | Preserve real bug catches while damping lowercase wait |
| 11320 | Edge | 1.0301 | Boost edge-case checking when z > 0 |
| 31547 | Verify | 1.0200 | Boost post-write verification when z > 0 |
| 72298 | Decision | 1.0300 | Boost design commitment when z > 0 |
| 248069 | `</think>` | 1.0000 (stock) | Restored to avoid premature exits |

## 5. Empirical Evaluation Results

### 5.1 Phase 3 Diagnostic: Why Pre-Final Settings Hurt Unseen Coding
Evaluated across 6 unseen tasks × 3 fresh random seeds ( 107, 419, 883 = 18 runs/arm; max_tokens = 32768 ), the early pre-
bisection configuration ( top_k = 40 , `</think>` = 1.0251 , no sp-wait ) trailed both 0 -row arms. Restoring top_k = 20 and
`</think>` = 1.0000 (Arm D) immediately began reversing the deficit:

| Phase 3 arm | Pass rate | Total r_tok | Stubs | Timeouts | Wall time |
|---|---:|---:|---:|---:|---:|
| A: Pre-fix Jack (b1701f0c, top_k=40, exit=1.0251, 14 rows) | 10/18 (55.6%) | 112,744 | 2 | 0 | 21m 06s |
| D: Jack (b1701f0c, top_k=20, exit=1.0000, 13 rows) | 11/18 (61.1%) | 97,883 | — | 0 | 18m 26s |
| B: Template-only (b1701f0c, top_k=40, 0 rows) | 12/18 (66.7%) | 88,808 | 0 | 1 | 17m 48s |
| C: Base xhigh (54c85591, top_k=20, 0 rows) | 12/18 (66.7%) | 57,341 | 1 | 0 | 10m 36s |

### 5.2 Final 5-Arm 2×2 Isolation on Deep Multi-Turn & Tool Workflows
Evaluated across 5 deep multi-turn/coding/conflict tasks × 3 paired seeds ( 6, 523, 911 = 15 runs/arm; top_k = 20 , temp =
### 1.0 , top_p = 0.95 , min_p = 0.05 , max_tokens = 32768 ):

| Model | Template SHA-256 (16) | `output.weight` | Pass Rate | Total `r_tok` | Tool-Turn Leaks | Stubs | Timeouts |
|---|---|---|---:|---:|---:|---:|---:|
| **Base `xhigh`** | `54c85591d7c18a8e` | 0 rows | 14/15 (93.3%) | 50,944 | 10 | 0 | 0 |
| **`Jack-LeanTemplate-0rows`** | `3103d9d3f834b75a` | 0 rows | 13/15 (86.7%) | 79,572 | **0** | 0 | 0 |
| **Frozen Jack (Iter 8)** | `9af891bb7ce4e0f5` | 14 rows | 12/15 (80.0%) | 97,129 | 1 | 2 | 0 |
| **Jack-LightTouch** | `9af891bb7ce4e0f5` | softened 14 rows | 12/15 (80.0%) | 129,482 | 1 | 1 | 1 |
| **`Jack-v.3-Sub-Agent-MTP.gguf`** *(was `Jack-LeanTemplate.gguf`)* | **`3103d9d3f834b75a`** | **14 Frozen Jack rows** | **15/15 (100.0%)** | **49,972** | **0** | **0** | **0** |

TWO-LAYER SYNERGY PROVEN BY 2×2 ISOLATION

Neither layer succeeded in isolation—their interaction delivered the result: The lean template alone ( LeanTemplate-
0rows ) eliminated all tool-turn prose leaks ( 10 → 0 ), but enforcing stricter hygiene without row dampers inflated thinking
by +56% ( 50,944 → 79,572 r_tok) and slipped to 13/15 . Adding the 14 verified row scales on top of 3103d9d3 cut
reasoning tokens by −37.2% ( 79,572 → 49,972 —beating even Base’s 50,944 ), lifted accuracy to 15/15 (100%), and
improved every individual seed:
Seed 6: 5/5 ( 22,560 r_tok) vs. 0-rows 4/5 | Seed 523 (unseen): 5/5 ( 15,561 r_tok) vs. 0-rows 5/5 | Seed 911
(unseen): 5/5 ( 11,851 r_tok) vs. 0-rows 4/5 .

Long-Horizon Generation Check ( eval_coffeeshop.py , seed = 6 ): On an oversized full-site build exceeding one 32k
completion window, both Base xhigh ( 31,465 r_tok / 32,768 c_tok, 321.3s ) and Jack-v.3-Sub-Agent-MTP ( 31,473 r_tok /
32,768 c_tok, 297.5s ) hit finish_reason: "length" . Trace inspection across 112,731 chars of Jack’s scratchpad confirmed
zero looping ( reconsider: 0 , wait: 0 , actually: 1 , Wait: 2 )—it was productively designing CSS and components
continuously until reaching the token ceiling.

## 6. Limitations, Operational Guardrails & Future Directions

### Known limitations and scope boundaries

- **Seed and suite scope:** Seed 6 was used during iterative development; seeds 523 and 911 were unseen (10/10, 27,412 reasoning tokens vs. 0-rows 9/10). Broader unseen multi-turn suites remain valuable future validation.
- **Domain specificity:** The 14 scales target coding/MCP sub-agent workflows. While a sqrt(n) proof still used Let 19 times and passed cleanly, out-of-domain math-proof benchmarks remain open.
- **Norm vs. rotation:** Scalar multipliers transform logits as z → s · z; they cannot correct angular/rotational quantization errors.

### Hard operational guardrails

- Never touch `token_embd.weight`: listed in `prism.hadamard.inverse_weight_names`; modifying it corrupts outputs. Assert strict output.weight bounds before every write.
- gguf-py offset trap: `t.data_offset` is already absolute; adding `r.data_offset` shifts writes into adjacent tensors. Always run an independent full-file diff against Base.
- LM Studio cache and KV reuse: restart LM Studio or use a new filename after template edits; keep `loop.last` off user messages to preserve llama.cpp KV-cache prefix reuse.

## Broader Research Directions

1. Automated Branch-Point Drift Calibration (vs. BF16 / Q8_0 Reference)
Measure conditional logit drift against a full-precision reference specifically at reasoning branch points inside `<think>` , computing
row-scale corrections automatically and distinguishing direct output.weight norm drift from upstream layer noise.

2. Protecting Control Tokens During Quantization
Identify the top ~50–200 RL control-flow tokens prior to quantization and preserve their output.weight rows at higher precision
(e.g., Q8_0/FP16)—costing negligible VRAM while potentially preventing branch-point miscalibration at the source.

3. Zero-Retraining Behavioral Profiles from One Base Quant
Swap compact, byte-exact template + row-scale profiles on a single base quant to specialize behavior per workload (e.g., Coding
Sub-Agent vs. Formal Math keeping Let at 1.0000 ) without gradient training or runtime overhead.



---

## Research Documentation, Tests and Evidence

[Whitepaper, tests and supporting evidence — GitHub](https://github.com/mlangford75-lgtm/mlangford75-lgtm/tree/main/Research/Trace-Driven-Anchor-Calibration)

The research archive includes the original PDF, evaluation and patching scripts, chat templates, raw results, control experiments, reasoning traces and unsuccessful trials. The results above are reported experimental findings, not universal guarantees. The five-arm comparison includes a matched lean-template control but not a calibrated-row arm using the base xhigh template; broader causal and workflow generalization remains open.

## Base Model and Acknowledgments

Derived from [Prism ML — Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), based on [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). Credit to the original model developers and Prism ML for their foundational model and quantization work. The accompanying BF16 multimodal projector is inherited from the source release. The source model is listed under Apache 2.0; retain applicable upstream license and notices with redistribution. Jack's contribution is the calibration and template modifications described above.

## Support Jack

If Jack is useful to you and you want to support continued development of the Jack Project:

**[Support Jack Kernel](https://github.com/mlangford75-lgtm/Jack-Kernel)**