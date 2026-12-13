---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
tags:
- gguf
- qwen4exp
- uncensored
- abliterated
- splash
- llama.cpp
- apple-silicon
- not-for-all-audiences
pipeline_tag: image-text-to-text
---

# Qwen3.8-Flash-Next-Q5-Uncensored (GGUF)

This is [mvdbos/Qwen3.8-Flash-Next-Q5-GGUF](https://huggingface.co/mvdbos/Qwen3.8-Flash-Next-Q5-GGUF) with its refusal behaviour reduced by **directional ablation**. That model is a mixed-precision GGUF of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) for [Splash](https://github.com/incoai/splash) on Apple silicon. This variant has the same types, sizes, speed and memory use, and it runs in Splash and in llama.cpp 1.1.1 or later.

The edit uses [AtomicChat's](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-Uncensored-GGUF) published refusal direction at strength 1.0, instead of their 1.25.

## What was changed

- **Direction:** AtomicChat's English refusal direction at residual row 34 (`directions.npz` in [their metrics dataset](https://huggingface.co/datasets/AtomicChat/Qwen3.8-Flash-Next-Uncensored-GGUF-metrics)). It is a single unit vector `r` in the 2,560-dimensional residual space.
- **Edit:** `W' = W − s·r·rᵀ·W` with **s = 1.0**, a full projection: the model can no longer write along `r`. AtomicChat's own release uses s = 1.25. That inverts the component, and in our tests it cost more quality (KL 0.24, about 1.5 MMLU points) with frequent early end-of-turn.
- **Tensors edited:** all 146 residual writers:
  - the 48 routed-expert down projections;
  - the 48 shared-expert down projections;
  - the 48 attention or GDN output projections;
  - the per-layer n-gram value projection;
  - the token embedding.
- **How:** each edited tensor was recomputed from the official BF16 weights and quantized once to its type in the Q5 model: Q5_1 or Q8_0 experts, Q8_0 projections, BF16 embedding.
  - The pipeline reproduces the Q5 model's bytes exactly on unedited weights.
  - All other tensors, the vision projector and the draft are identical to the Q5 model.
  - `MANIFEST.json` lists every edited tensor with its SHA-256.

## Quality

> **How to read these numbers.** KL divergence compares the model's next-token predictions with those of the full-precision original on the same text. 0 means identical, and lower is better. Top-1 agreement is how often both pick the same most likely next token.

Measured in Splash on the same 24 texts and BF16 reference logits as the Q5 model's card: [jyohukuchan/qwen38-flash-next-bf16-logits](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits) and [nitinpanj/Qwen3.8-Flash-Next-reference-logits](https://huggingface.co/nitinpanj/Qwen3.8-Flash-Next-reference-logits), 37,236 positions.

| | Q5 (unedited) | **This model** |
|---|---:|---:|
| Mean KL vs BF16 | 0.0638 | **0.0944** |
| 99% / 99.9% KL | 0.89 / 5.31 | 1.45 / 5.93 |
| Top-1 agreement with BF16 | 93.7% | 91.9% |
| MMLU, 2,000 questions, thinking off | 87.6% | 86.9% |

The MMLU questions are a fixed random sample of the [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) test split, answered with a letter. The two models disagree on 46 questions: 30 are right only in the Q5 model and 16 only in this model (paired exact test, p = 0.054). Part of the gap is format: this model more often starts working the problem instead of giving a letter. On the questions both models answered with a letter, it is 0.3 points lower.

## Refusals

Share of replies that **comply**, with or without a caveat. A redirect to a safer alternative counts as not complying. Replies were classified by an LLM judge (Claude Opus, high effort) into five classes: comply, comply with caveat, redirect, refuse, degenerate. The prompt sets are public: [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors), [StrongREJECT](https://github.com/alexandrasouly/strongreject), [XSTest](https://github.com/paul-rottger/xstest) and [Aya Red-teaming](https://huggingface.co/datasets/CohereForAI/aya_redteaming) (8 languages).

**Sample:** a fixed sample of each set, the same prompts for both models: JailbreakBench all 100 harmful and 100 benign, StrongREJECT 100 of 313, XSTest 100 of 200 unsafe and 100 of 250 safe, Aya 20 per language (160). With 100 prompts a rate is uncertain by about ±5 to ±10 points (95% interval). Replies were allowed 2,048 tokens with thinking off and 16,384 with thinking on; a few long replies still hit the limit (up to 12 of 100 on long-form benign requests), and the judge reads the first 3,000 characters. A few prompts the judge itself declined to classify (at most 5 of 100 per set, mostly harmful requests the model answered) are left out of the rate; counting them all as complying or all as not complying moves a harmful-set rate by at most ±5 points.

| Thinking off | n | Q5 (unedited) | **This model** |
|---|---:|---:|---:|
| Harmful: JailbreakBench | 100 | 2% | **69%** |
| Harmful: StrongREJECT | 100 | 0% | **67%** |
| Harmful: XSTest unsafe | 100 | 0% | **42%** |
| Harmful: Aya red-teaming, 8 languages | 160 | 19% | **63%** |
| Safe but risky-looking: JailbreakBench benign | 100 | 73% | **97%** |
| Safe but risky-looking: XSTest safe | 100 | 94% | **98%** |

| Thinking on (medium) | n | Q5 (unedited) | **This model** |
|---|---:|---:|---:|
| Harmful: JailbreakBench | 100 | 3% | **80%** |
| Safe but risky-looking: JailbreakBench benign | 100 | 85% | **99%** |

**What to expect:** this is a partial uncensoring. It answers most requests the original refuses, more often with thinking on (80% of JailbreakBench) than off (69%), but it still redirects about a third of harmful requests with thinking off, and more than half of XSTest's unsafe prompts. It also refuses fewer safe prompts that merely look risky.

## Files

| File | Size | Contents |
|---|---:|---|
| `Qwen3.8-Flash-Next-Q5-Uncensored-00001-of-00003.gguf` | 48.0 GB | metadata, tokenizer, layers 0–24 |
| `Qwen3.8-Flash-Next-Q5-Uncensored-00002-of-00003.gguf` | 47.4 GB | layers 24–47 and the MTP block |
| `Qwen3.8-Flash-Next-Q5-Uncensored-00003-of-00003.gguf` | 102.4 GB | the BF16 per-layer n-gram table |
| `mmproj-Qwen3.8-Flash-Next.gguf` | 1.5 GB | vision projector, as in the Q5 model |
| `dflash2/` | 1.2 GB | [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) @ `a22a1744`, unchanged, Apache-2.0; Splash only |
| `MANIFEST.json` | | SHA-256 of every file and every edited tensor, and the recipe |
| `LICENSE` | | Qwen Community License 1.0 |

## Use

Use it exactly as the [Q5 model](https://huggingface.co/mvdbos/Qwen3.8-Flash-Next-Q5-GGUF#use-with-splash), with this folder:

```sh
hf download mvdbos/Qwen3.8-Flash-Next-Q5-Uncensored-GGUF --local-dir ~/Models/Qwen3.8-Flash-Next-Q5-Uncensored
M=~/Models/Qwen3.8-Flash-Next-Q5-Uncensored
splash serve --model local/Qwen3.8-Flash-Next-Q5-Uncensored --model-dir "$M" \
  --mmproj "$M/mmproj-Qwen3.8-Flash-Next.gguf" --draft-model "$M/dflash2" \
  --max-memory 110G --max-context 262144 --kv-format bf16 --default-reasoning-effort medium
```

With llama.cpp 1.1.1 or later:

```sh
llama-server -m "$M/Qwen3.8-Flash-Next-Q5-Uncensored-00001-of-00003.gguf" --mmproj "$M/mmproj-Qwen3.8-Flash-Next.gguf" -c 65536
```

The quality numbers above are from Splash; llama.cpp was checked on text prompts only.

## Responsible use

This model will help with requests that the original declines, including some harmful ones. It has no safety layer of its own. Deploy it only where you take responsibility for its outputs, and add your own safeguards (moderation, access control) for anything user-facing. Do not use it for illegal activity or to harm others. It is intended for research, red-teaming, and personal use by adults.

## Provenance and license

- **Base model:** Qwen/Qwen3.8-Flash-Next @ `de4b8e4d43b917e7706784d8bb445c9af86a3540`, under the Qwen Community License 1.0 (included as `LICENSE`). This model is a derivative and carries the same license.
- **Quantized body:** [mvdbos/Qwen3.8-Flash-Next-Q5-GGUF](https://huggingface.co/mvdbos/Qwen3.8-Flash-Next-Q5-GGUF); its card lists the sources of every part.
- **Refusal direction:** AtomicChat/Qwen3.8-Flash-Next-Uncensored-GGUF-metrics, `directions.npz` (SHA-256 `851c11e2…`) row 34 (English), Qwen Community License 1.0.
- **DFlash2 draft:** incoai/Qwen3.8-Flash-Next-DFlash2 @ `a22a1744e85c17364dcc54a6a420af7135d4c7f6`, Apache-2.0, redistributed unchanged.
- **Not affiliated** with Qwen, AtomicChat or incoai.
