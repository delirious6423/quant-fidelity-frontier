---
license: apache-2.0
base_model:
- etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- imatrix
- unsloth
- ostrich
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
---

# Ostrich-27B-270101-Qwen3.8-Abliterated — GGUF (Unsloth Dynamic UD series)

GGUF quantizations of the [Ostrich-27B-270101-Qwen3.8-Abliterated](https://huggingface.co/etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated) checkpoint, the
next release after [261211](https://huggingface.co/etemiz/Ostrich-27B-261211-Qwen3.8-Abliterated).

See also the [EXL3 quantizations of this checkpoint](https://huggingface.co/etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-EXL3).

## Main GGUFs

UD-* choices mirror the per-tensor allocation of
[`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF).
All files have 866 tensors (including MTP) and preserve the F32 norm tensors.

| File | Size | Notes |
|---|---:|---|
| `Ostrich-27B-270101-Qwen3.8-Abliterated-UD-Q2_K_XL.gguf` | 9.95 GB | Unsloth-style UD-Q2_K_XL tensor allocation |
| `Ostrich-27B-270101-Qwen3.8-Abliterated-UD-Q3_K_XL.gguf` | 13.15 GB | Unsloth-style UD-Q3_K_XL tensor allocation |
| `Ostrich-27B-270101-Qwen3.8-Abliterated-UD-Q4_K_XL.gguf` | 17.66 GB | Unsloth-style UD-Q4_K_XL tensor allocation |
| `Ostrich-27B-270101-Qwen3.8-Abliterated-UD-Q5_K_XL.gguf` | 20.98 GB | Unsloth-style UD-Q5_K_XL tensor allocation |

If you need other quant sizes, let us know.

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

- Built from a BF16 GGUF converted from the safetensors checkpoint with upstream `llama.cpp`
  `convert_hf_to_gguf.py` (text: 866 tensors including the MTP layer).
- Per-tensor type maps for all four UD-* quants were extracted directly from
  `unsloth/Qwen3.8-27B-GGUF` headers; tensor names and shapes match 866/866.
- Quantized with `unsloth/Qwen3.8-27B-GGUF`'s `imatrix_unsloth.gguf` (496 entries, 1,251
  chunks). Output sizes match Unsloth's originals (UD-Q4_K_XL: 17.659 GB).
- The raw BF16 and vanilla quants are not included. Vanilla Q2_K / Q3_K_M / Q4_K_M / Q5_K_M
  (plain `llama-quantize`, no imatrix) were built only as the KLD baseline.

### KLD vs BF16

KL divergence against the BF16 GGUF on WikiText-2 test, 100 chunks × 512 context
(25,500 scored tokens; BF16 PPL 6.4196), measured with `llama-perplexity --kl-divergence`
on GPU1. UD-* drops KLD substantially at every level:

| Level | Vanilla KLD | Vanilla size | UD-* KLD | UD-* size | KLD drop |
|---|---:|---:|---:|---:|---:|
| Q2 | 0.193099 | 10.86 GB | **0.072044** | 9.95 GB | **-62.7%** |
| Q3 | 0.041197 | 13.50 GB | **0.021157** | 13.15 GB | **-48.6%** |
| Q4 | 0.012216 | 16.81 GB | **0.004549** | 17.66 GB | **-62.8%** |
| Q5 | 0.004378 | 19.54 GB | **0.001828** | 20.98 GB | **-58.2%** |

All four UD-* GGUFs and the vanilla baselines also passed a 24-probe generation health
screening on GPU1 (0 loops, 0 garbage, 0 empty, 0 thinking failures, 0 truncation,
0 language drift).

### UD GGUF vs EXL3: KLD and throughput

We also compared the UD-* GGUFs against EXL3 quantizations of the same 270101 checkpoint at 3.0 and 5.0 bpw (repo: [etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-EXL3](https://huggingface.co/etemiz/Ostrich-27B-270101-Qwen3.8-Abliterated-EXL3)). KLD uses the same BF16 reference log-probs and same WikiText-2 100 × 512 evaluation on GPU1; EXL3 logits were measured with ExLlamaV3 1.7.4. Throughput was measured on GPU1 (RTX 3090 24 GB): 512-token prompt, 256 generated tokens, greedy sampling; GGUF via `llama-bench` (`llama.cpp`) and EXL3 via ExLlamaV3 1.7.4 after warmup.

| Format | Size | KLD vs BF16 | Decode t/s | Prefill t/s |
|---|---:|---:|---:|---:|
| `UD-Q2_K_XL` | 9.95 GB | 0.072044 ± 0.000950 | 34.0 | 1046 |
| `UD-Q3_K_XL` | 13.15 GB | 0.021157 ± 0.000305 | 30.2 | 1049 |
| EXL3 `3.0bpw` | 13.49 GB | 0.024147 ± 0.000382 | **39.6** | **1180** |
| `UD-Q4_K_XL` | 17.66 GB | 0.004549 ± 0.000093 | 26.2 | 1026 |
| EXL3 `5.0bpw` | 19.57 GB | 0.002165 ± 0.000050 | **25.9** | **1168** |
| `UD-Q5_K_XL` | 20.98 GB | 0.001828 ± 0.000035 | 22.0 | 980 |

Findings: at the same nominal bpw, UD GGUFs have lower KLD than EXL3 (12–16% lower; +14.1% KLD for EXL3 3.0bpw vs UD-Q3_K_XL, +18.5% for EXL3 5.0bpw vs UD-Q5_K_XL). EXL3 has higher throughput on this GPU: +31% decode / +13% prefill at 3 bpw and +17% decode / +19% prefill at 5 bpw. EXL3 `5.0bpw` is also 1.4 GB smaller than `UD-Q5_K_XL` and lands between `UD-Q4_K_XL` and `UD-Q5_K_XL` in KLD. Use UD GGUF for lower KLD, EXL3 for higher throughput (and a smaller 5-bit footprint). Both EXL3 quants also passed a short GPU1 generation smoke test.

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
