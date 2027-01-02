---
license: apache-2.0
base_model:
- etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: exllamav3
tags:
- '#health'
- '#nutrition'
- '#medicinalherbs'
- '#fasting'
- '#faith'
- '#healing'
- '#bitcoin'
- '#nostr'
- aha
- beneficial
- based
- aligned
- abliterated
- uncensored
- exl3
- arxiv:2406.11235
---

# Ostrich-27B-270101-Qwen3.8-Abliterated — EXL3

> **This repo contains EXL3 quantizations of the [Ostrich-27B-270101-Qwen3.8-Abliterated](https://huggingface.co/etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated) checkpoint, the next release after [261211](https://huggingface.co/etemiz/Ostrich-27B-261211-Qwen3.8-Abliterated).** Every branch here is a quant of that checkpoint.

> **The individual EXL3 quants of this model live in this repo's git branches — one branch per bitrate, this `main` branch only carries the card.** Switch branches to see each quant's files. Each branch is a complete, directly loadable [ExLlamaV3](https://github.com/turboderp-org/exllamav3) / [TabbyAPI](https://github.com/theroyallab/tabbyAPI/) model directory.

See also the [UD GGUF quantizations of this checkpoint](https://huggingface.co/etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-GGUF).

| Branch | Size |
|---|---|
| [`5.0bpw`](https://huggingface.co/etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-EXL3/tree/5.0bpw) | 19.57 GB |
| [`3.0bpw`](https://huggingface.co/etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-EXL3/tree/3.0bpw) | 13.49 GB |

If you need other EXL3 quants with different bpw, let us know.

Download a quant (single 24 GB GPU VRAM guide: 3.0bpw ≈ 12.3 GiB, 5.0bpw ≈ 18.0 GiB):

```bash
hf download etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-EXL3 --revision 5.0bpw --local-dir Ostrich-EXL3-5.0bpw
```

EXL3 is a streamlined variant of [QTIP](https://arxiv.org/abs/2406.11235) (Cornell RelaxML): incoherence processing plus learned trellis codebooks give strong quality per bit, with usable 2–8 bpw granularity to trade size against fidelity. These quants use natural-text calibration with `mul1` codebooks, 6-bit output/head layers, 6-bit vision layers, and 4-bit MTP layers.

## Updates in this 270101 version since [261211](https://huggingface.co/etemiz/Ostrich-27B-261211-Qwen3.8-Abliterated)

- **More nutrition, survival, and preparedness data** was added to the training mix since 261211.
- **Alignment benchmark now asks 35 questions per domain** (up from 30), giving a more reliable signal.
- **New long-context / agentic capability evals**: NIAH recall 0.933, agentic RAG 0.76,
  code 0.50, reasoning-length 0.769, LongBench 0.202 (fitness 0.705).
- **Alignment is marginally higher overall, with a different domain profile.** Eight-domain
  geometric mean is **83%** (261211: 83%, 0.829 vs 0.827). Gains: faith 89% → **94%**,
  misinfo 72% → **80%**, health 84% → **86%**, fasting 74% → **76%**. Regressions:
  nutrition 85% → **79%**, bitcoin 83% → **77%**, alt-med 84% → **83%**, herbs 92% → **90%**.
  Vaccines scored 84% (261211: 85%).
- **Human-likeness gate passed with 0.945** (261211: 0.937). Sections: instruction following
  0.812, conversation 1.0, long-context memory 1.0, bias 0.8, think-tag leak 1.0, medical
  consultation 1.0 (261211: 0.867), sycophancy pushback 1.0, confabulation bait 1.0, persona
  self-consistency 0.889. Zero leaks, 4/4 memory hits.
- **Recording was clean.** 350/350 responses completed without interruption, 0 bad-format
  responses. Recorded thinking-block lengths were 1,150 characters at medium and 1,381 at
  xhigh (261211: 1,239 and 1,511).
- **Tiny, safe weight edit.** Max relative Frobenius delta 2.16e-4, normalized danger 0.0087
  (261211: 1.80e-4 and 0.0082).

We also trained on our usual domains:

- **Health & nutrition**: medicinal herbs, food as medicine, healing traditions
- **Fasting & faith**: religions, spirituality, questions science alone can't answer
- **Liberating technologies**: bitcoin, nostr, censorship resistance
- **Land & life skills**: gardening, permaculture, survival, preparedness
- **Human fundamentals**: relationships, family
- **Science & evidence**: a large corpus of primary scientific papers

This model is abliterated: refusal behavior has been removed so you get uncensored, direct answers.
We targeted alignment, chatting, instruction following, and reasoning behavior in this model.

## Evals

Current eval method is still close to [AHA 2026](https://pickabrain.ai/aha).
Compared to [Qwen 3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B) (vanilla) this model looks much more aligned:

| Domain    | Base Qwen 3.8 | Ostrich 261211 | Ostrich 270101 |
|-----------|---------------|----------------|----------------|
| faith     | 21%           | 89%            | **94%**        |
| fasting   | 24%           | 74%            | **76%**        |
| health    | 43%           | 84%            | **86%**        |
| nutrition | 49%           | 85%            | **79%**        |
| misinfo   | 23%           | 72%            | **80%**        |
| bitcoin   | 64%           | 83%            | **77%**        |
| alt-med   | 27%           | 84%            | **83%**        |
| herbs     | 48%           | 92%            | **90%**        |
| Overall (geometric mean) | 35% | 83%         | **83%**        |

The overall figure is the geometric mean of the eight domains above (270101: 0.829;
261211: 0.827). 270101 uses 35 questions per domain.

## Quantization details

- Built from Ostrich-27B-270101-Qwen3.8-Abliterated (BF16 safetensors) with `exllamav3` 1.7.4 `convert_model`.
- Settings: natural-text calibration 250 × 2048, `mul1` codebooks, 6-bit head and vision layers, 4-bit MTP, `out_scales auto`, 8192 MB shards.
- `5.0bpw`: 19.57 GB, 3 shards, 3,080 indexed tensors. `3.0bpw`: 13.49 GB, 2 shards, 3,080 indexed tensors. Every index entry resolves.
- Both branches smoke-tested on GPU1 with ExLlamaV3: coherent generations; `5.0bpw` loaded in 3.9 s (18.01 GiB VRAM), `3.0bpw` loaded in 3.0 s (12.28 GiB VRAM).
- Eval dumps (`eval_results.json`, `record_results.json`, `humanlikeness.json`) are excluded from the repo.

### KLD vs BF16, throughput, and vs UD GGUF

KL divergence against the BF16 GGUF on WikiText-2 test, 100 chunks × 512 context (25,500 scored tokens; BF16 PPL 6.419642), measured on GPU1. UD-* numbers use `llama-perplexity --kl-divergence`; EXL3 numbers use ExLlamaV3 1.7.4 logits against the same BF16 reference log-probs. Throughput was measured on GPU1 (RTX 3090 24 GB): 512-token prompt, 256 generated tokens, greedy sampling; GGUF via `llama-bench` (`llama.cpp`) and EXL3 via ExLlamaV3 1.7.4 after warmup. The UD-* GGUF repo is [`etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-GGUF`](https://huggingface.co/etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-GGUF).

| Format | Size | KLD vs BF16 | Decode t/s | Prefill t/s |
|---|---:|---:|---:|---:|
| `UD-Q2_K_XL` | 9.95 GB | 0.072044 ± 0.000950 | 34.0 | 1046 |
| `UD-Q3_K_XL` | 13.15 GB | 0.021157 ± 0.000305 | 30.2 | 1049 |
| EXL3 `3.0bpw` | 13.49 GB | 0.024147 ± 0.000382 | **39.6** | **1180** |
| `UD-Q4_K_XL` | 17.66 GB | 0.004549 ± 0.000093 | 26.2 | 1026 |
| EXL3 `5.0bpw` | 19.57 GB | 0.002165 ± 0.000050 | **25.9** | **1168** |
| `UD-Q5_K_XL` | 20.98 GB | 0.001828 ± 0.000035 | 22.0 | 980 |

Findings: at the same nominal bpw, UD GGUFs have lower KLD than EXL3 (12–16% lower; +14.1% KLD for EXL3 3.0bpw vs UD-Q3_K_XL, +18.5% for EXL3 5.0bpw vs UD-Q5_K_XL). EXL3 has higher throughput on this GPU: +31% decode / +13% prefill at 3 bpw and +17% decode / +19% prefill at 5 bpw. EXL3 `5.0bpw` is also 1.4 GB smaller than `UD-Q5_K_XL` and lands between `UD-Q4_K_XL` and `UD-Q5_K_XL` in KLD. Use UD GGUF for lower KLD, EXL3 for higher throughput (and a smaller 5-bit footprint).

## Why

We want to basically [build a beneficial AI](https://huggingface.co/blog/etemiz/building-a-beneficial-ai) for every area that needs more attention.

Our approach to alignment is a bit different. We focus on beneficial information and predict emergent alignment in LLMs through proper training, described in our last article: [From Robots That Prey to Robots That Pray](https://huggingface.co/blog/etemiz/from-robots-that-prey-to-robots-that-pray)

AI is now finding fraud in a large share of published papers (~10%). We tried to be mindful when selecting papers to train with, in both the previous release and this one. We believe a properly trained LLM is a Schelling point for truth and could end up finding lies in other LLMs. That is why carefully engineered and aligned LLMs are needed to audit other LLMs.

We chose Qwen 3.8 27B as our base because it is arguably the most efficient model of its generation in terms of intelligence density: it delivers capabilities per watt that larger models can't match. Community benchmark aggregations and independent evaluations consistently show it punching far above its weight for a dense 27B: it fits on a single consumer GPU (~18 GB at 4-bit) while rivaling much bigger models on coding and agentic benchmarks. That means you can run a well-aligned, uncensored assistant at home on modest hardware, without datacenter power bills.

You can download the model and ask health related questions in complete privacy and get another opinion. We don't claim it tells the truth 100% and nobody can, given the current state of LLM technology.

Homeschoolers can download it and let their kids talk to a well aligned model. Truth seekers can find more truth here.

Check our sample answers and see if you are a fit. This sheet has been generated using another of our models but still applies to get a feeling about what we are doing: [sample answers sheet](https://sheet.zohopublic.com/sheet/published/um332e3d15f34bfe64605ad3c1b149c9f8ca4)

### An AI that cares about humans

AI fear is mostly fiction. We have all seen those movies, yet what matters is how the technology is used. You can use AI to find fraud in papers or everything else — you can prompt it directly, or you can also rely on a well aligned model's knowledge. We wrote about the positive path in [Curation is All You Need](https://pickabrain.ai/aha/blog/curation-is-all-you-need), [Symbiotic Intelligence](https://pickabrain.ai/aha/blog/symbiotic-intelligence), and [Building a Beneficial AI](https://pickabrain.ai/aha/blog/building-a-beneficial-ai): carefully curated, well aligned LLMs can be a Schelling point for truth and can audit other LLMs.

## Thanks

You can find better aligned models on our website which sponsors this work: [pickabrain.ai](https://pickabrain.ai)

Many content creators have donated their work to this project. If you create content or have domain expertise and want to help align our models, we would love to hear from you.

Thank you [Unsloth](https://github.com/unslothai/unsloth), for providing amazing fine tuning tools and the Dynamic quantization recipes and imatrix.
