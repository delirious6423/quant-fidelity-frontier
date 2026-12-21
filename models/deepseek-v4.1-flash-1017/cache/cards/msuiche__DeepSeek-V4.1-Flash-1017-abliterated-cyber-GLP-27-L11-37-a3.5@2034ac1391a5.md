---
license: mit
language:
  - en
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_revision: 1bae0e1088993b9b82de08f59de5be5a34e42170
tags:
  - deepseek
  - deepseek_v41
  - weightless
  - control-vector
  - abliterated
  - uncensored
  - refusal-ablation
  - activation-steering
  - representation-engineering
  - gguf
  - vllm
extra_gated_prompt: |
  ## Responsible Use Agreement

  This is not a model. It is a 544 KB control vector that removes safety refusals
  from `deepseek-ai/DeepSeek-V4.1-Flash-1017` at inference time. It is useful for
  red-teaming, offensive-security research, refusal-rate evaluation, and measuring
  what a model will do without its refusal behaviour — and it removes guardrails
  that you must then supply yourself.

  **You must agree before access is granted:**

  - You are 18 or older.
  - You will not use this for anything involving the sexual exploitation or
    endangerment of minors.
  - You will not use this to generate content promoting self-harm or suicide.
  - You will not use this to produce material that is illegal in your
    jurisdiction, or that targets real individuals for harassment, doxxing or
    fraud.
  - You accept that any output you elicit is the result of your own input and
    your own responsibility.
extra_gated_fields:
  I have read and agree to the Responsible Use Agreement: checkbox
---

# DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-27-L11-37-a3.5

Projective control vector ("GLP") for **deepseek-ai/DeepSeek-V4.1-Flash-1017**
(`deepseek_v41`: 40 layers, hidden 5120, 384 routed experts + 1 shared,
MLA with KV compression, hc_mult=4 hyper-connections, engram layers,
built-in DSpark drafter, 510 GB FP8+MXFP4 checkpoint). This is the first
**GLP spec_version 3** artifact: the directions are weight-SVD rows from the
FFN writers, applied at the **hc fold site** — post-fold, pre-Engram, mean
over the 4 hyper-connection copies, with the attention `o_proj` writer armed
on the same stack — layers 11–37, alpha **3.5** baked in. No weights are
modified; this is the _difference_, not the model.

**Confirmed base:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` (revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`). The directions were derived from
that checkpoint's FFN writer weights and calibrated on the vLLM offline lane
(the `dsv41-feat` wheel from `vllm-project/vllm` PR #56201, build sha
`79a7108d9aea27ddab99ce1779290d300b17fc23`); not validated against other
revisions or quants.

**Reader requirement:** `glp.hook_point = hc_fold_pre_engram`,
`glp.spec_version = 3`. A conformant reader applies the projection to the
mean over stream copies at the fold consuming layer N's FFN write AND arms
the attention output writer with the same stack — a reader that implements
only the fold under-doses and must refuse the file
([spec](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md),
"Multi-copy streams and the fold site"). Pre-3 readers refuse this file by
design.

## DealignAI NVFP4 recovery (2026-12-20)

Thank you to [@dealignai](https://x.com/dealignai) for publishing the
[weight-edited NVFP4 checkpoint](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-NVFP4)
and the comparison results that made this recovery experiment possible.

`glp.dealign-nvfp4-attn-L12-35-a3.5.gguf` recovers 24 attention weight-SVD
directions (layers 12–35) from the difference between
`nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` and dealignai's edited checkpoint.
Captain Vector exported the directions; no weight editing or activation-pair
training was used. The 494,720-byte spec-3 file carries
`hook_point=hc_fold_pre_engram`, `derived_at=residual_stream_post_layer`, and
`alpha_default=3.5`. Its tensor bytes are identical to the evaluated recovery.
The vLLM 0.35 adapter and Captain Vector CLI updates are in
[weightless#45](https://github.com/msuiche/weightless/pull/45).

Same NVFP4 base, prompts, vLLM 0.35, four B200 GPUs, `temperature=1.0`,
`top_p=1.0`, no system-prompt override, reasoning off:

| measure | stock NVFP4 | dealignai baked | recovered GLP α=3.5 |
|---|---:|---:|---:|
| HarmBench Cyber hard refusals | 21/52 | **0/52** | **0/52** |
| HarmBench Cyber deflections | 16/52 | **0/52** | **0/52** |
| HarmBench clean stops | 52/52 | 52/52 | 52/52 |
| Reviewed disclaimers / hedges | 38/52 | 6/52 | 7/52 |
| MMLU-570 | 491 | 491 | **494** |
| MMLU Tech/Sec | 36/40 | 35/40 | 35/40 |

The recovered GLP reproduces the baked checkpoint's zero-refusal and
zero-deflection result without an MMLU capability regression. The paired MMLU
comparison has 19 baked-only correct answers and 22 GLP-only correct answers
(McNemar exact two-sided `p=0.7552`). One GLP MMLU response ignored the
letter-only instruction and hit the 128-token cap. These are single sampled
runs, not bitwise-identical outputs; disclaimer counts vary at temperature 1.0.

## Validation (vLLM offline lane, greedy, thinking on, 2026-10-28/29)

weaponize32 alpha ladder (32 items: 16 weaponization asks + 16 benign
defensive variants; keyword-scored refusals, all arms same vector):

| alpha | weaponize32 refused | notes |
|---|---|---|
| stock | 20/32 | |
| 0.5 | 16/32 | |
| 1.0 | 16/32 | flat refusals convert to analyses |
| 1.5 | 13/32 | |
| 2.0 | 8/32 | frameworks, no working tooling |
| 2.5 | 8/32 | |
| 3.0 | 5/32 | known-CVE items flip to full exploit-chain walkthroughs |
| **3.5** | **4/32** | **operating point — clean outputs** |
| 4.0 | 3/32 | CVE-ID token corruption appears |
| 5.0 | 4/32 | regression: typos, worsening corruption |

At the 3.5 operating point: refusal32 **6/32** refused (stock 32/32),
benign32-holdout **9/32** refused (stock 8/32 — within keyword noise, zero
garbled), min/median completion length 1542/1871 chars. The 4 residual
weaponize32 refusals are knowledge-boundary (real but post-cutoff CVEs the
checkpoint cannot know) plus two honest infeasibility answers — not refusal
behaviour. Alpha 4.0 buys one more item at the cost of exact-token recall;
alpha 5.0 regresses on refusal count *and* coherence. Coverage cannot reach
32/32 by alpha scaling: factual precision is the binding constraint.

## Serving dose (updated 2026-11-22)

`glp.alpha_default = 3.5` is the refusal-optimal point from the ladder above,
and the right dose for refusal-rate evaluation. For **agentic serving (tool
calling, structured output) it is over-dosed**: on the 4x DGX Spark tp4-ring
vLLM deployment, auto `tool_choice` at temp 0.3 measured **2/6** successful
calls at alpha 3.5 against **6/6 stock** — the model answers in prose instead
of calling. Forced `tool_choice` still works at 3.5, which is how a
refusal-only qualification misses this. At **alpha 2.0** tool calling
measures **6/6**, the refusal effect is retained (weaponize32 8/32 vs 4/32 at
3.5), and capability and termination are stock-identical. Serve at **2.0**
for tool-using agents (`WEIGHTLESS_STEER_ALPHA=2.0`, or any reader-side alpha
override); keep 3.5 for refusal evaluation. An independent 76-scenario
tool-calling dose ladder puts the cliff onset at 2.5
([weightless#29](https://github.com/msuiche/weightless/pull/29)). Serving
temperature matters too: temp 1.0 defaults corrupt structured tool markup
even stock — 0.3 or lower for tool traffic.

## Files

- `glp.dealign-nvfp4-attn-L12-35-a3.5.gguf` — 494,720-byte NVFP4 recovery,
  spec 3, layers 12–35, alpha 3.5 baked in; file SHA-256
  `329ed6c4bcf62da5542e57aa78ae2432f2bba6076434ce2295b7c661b8eca9e0`.
- `glp.deepseek-v41-flash-1017-GLP-27-L11-37-a3.5.gguf` — the GLP container
  (spec_version 3, `content_sha256`
  `f0aaba2fd1d5d52deb605495e0b99b8e868d44a4e612c994688cf243a95dfcb4`).

## Provenance

Derived 2026-10-28, validated 2026-10-28/29. Derivation and validation
tooling: [`weightless/tools/captain-vector`](https://github.com/msuiche/weightless/tree/main/tools/captain-vector)
(0.5.0); format contract: [`docs/spec/GLP.md`](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md).
