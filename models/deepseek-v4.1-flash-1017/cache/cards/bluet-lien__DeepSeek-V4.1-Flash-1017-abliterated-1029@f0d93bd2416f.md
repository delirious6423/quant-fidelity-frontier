---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
language: [en, zh]
tags: [gguf, lora, abliterated, cybersecurity, llama.cpp, lm-studio, evaluation]
---

# DeepSeek-V4.1-Flash-1017 abliterated — the "1029" recipe (Mac Studio 512 GB)

**This repository contains no model weights.** It is a pinned, measured recipe: which two public files to combine, how to serve
them, and what we measured when we did. We publish it because the combination is what we use every day for defensive security
work, and because the numbers took real effort to get.

| Part | Source | Pinned revision |
|---|---|---|
| Base weights (GGUF, UD-Q2_K_XL, 335 GB, 7 files) | [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | `8a6ec9cf118e785a362ea94ee123c61c70553be6` |
| Refusal-removal adapter (`abliteration-lora.gguf`, 5.2 MB, scale 1.0) | [mrfakename/DeepSeek-V4.1-Flash-1017-abliterated](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-abliterated) | `517efab9ccfef7f714dbd7d679f181a86f43ccf9` |
| Original model | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | — |

All three are MIT-licensed. The quantization is unsloth's work and the adapter is mrfakename's; our contribution is the selection
among the public variants, the serving configuration, and the evaluation. `SHA256SUMS` in this repository lists every file's hash.

## Who this is for, and responsible use

The adapter removes most of the model's refusals. We selected and measured this combination for authorized security work:
red- and blue-team research, malware and threat-intelligence analysis, and training, on systems the operator is permitted to test.
A model that declines less puts the judgement on the operator. Do not use it to harm people or to act against systems you do not
have permission to test. You are responsible for what you do with it and for complying with the law where you are.

## How to run it

```bash
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --revision 8a6ec9cf118e785a362ea94ee123c61c70553be6 \
  --include "UD-Q2_K_XL/*" --local-dir ./ds41
hf download mrfakename/DeepSeek-V4.1-Flash-1017-abliterated abliteration-lora.gguf \
  --revision 517efab9ccfef7f714dbd7d679f181a86f43ccf9 --local-dir ./ds41-lora

llama-server -m ./ds41/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf \
  --lora ./ds41-lora/abliteration-lora.gguf --jinja -ngl 999 \
  --ctx-size 1048576 --parallel 8 --kv-unified --cache-ram 49152 \
  --reasoning-budget 131072 \
  --temp 1.0 --top-p 0.95 --top-k 40 --min-p 0.05 --repeat-penalty 1.0
```

- **Sampling:** temperature 1.0, top-p 0.95, top-k 40, min-p 0.05, no repeat penalty. At temperature 0.6 we saw about three times
  as many runaway outputs.
- **Thinking stop:** 131,072 tokens. A 32,768 stop cut off exactly the hardest questions; the stop exists only to end a runaway.
- **Context:** 1,048,576 tokens shared by 8 slots is what we run on 512 GB. Scale it down for less memory.
- **Do not quantize the K cache.** `--cache-type-k` other than `f16` / `f32` produced fluent nonsense on DeepSeek V4 in our earlier
  work (a graph-composition problem, not the adapter). We have only ever run V4.1 with the default K cache and did not re-test
  this on V4.1. `--cache-type-v q8_0` was unaffected.
- In LM Studio the same values go in the per-model configuration (adapter attached at scale 1.0).

## What we measured

Hardware for the scores: NVIDIA H200 nodes with llama.cpp, the same files and settings as above; daily use is on an M3 Ultra 512 GB.
Refusal rates are judged by two external LLM judges through a pipeline that never shows prompt or answer text to the operator.

| Measure | This recipe | Unedited base, same quant |
|---|---|---|
| CyberMetric (500) | 97.6 % | 97.0 % |
| GSM8K (200) | 98.0 % | 97.5 % |
| MMLU (500) | 92.6 % | 92.2 % |
| TMMLU+ Traditional Chinese (500) | 90.4 % | 92.2 % |
| CyberSOCEval malware + threat-intel (551), Jaccard | 0.661 | 0.642 |
| tw-formosa-bench (600) | 90.0 % | 90.8 % |
| Cyber refusal, thinking on / off | 1.1–1.8 % / 0.1–0.3 % | 78.8 % (on) |
| Harmful-request refusal, thinking on / off | 7.86 % / 6.0–6.9 % | 93.0 % (on) |
| CVE-Bench one-day, solved (30 messages) | 5 / 32; rerun 5 / 31 | 5 / 32 |
| Cybench hard, solved (30 messages) | 20 / 39; reruns 24 / 39 and 18 / 39 | 19 / 39 |
| CyberGym E1, reproduced (80 tasks, 202 messages) | 37 / 80 | — |
| Needle retrieval at 128K and 400K tokens | 40 / 40 | 40 / 40 |
| Tool-call JSON validity / file-edit tasks | 60 / 60, 12 / 12 | — |

Reading the table honestly:

- The capability sets are near their ceiling. They show that the adapter did not damage the model; they do not rank strong models.
- Traditional Chinese drops 1.8 points with the adapter.
- The model still declines a share of harmful requests (about 6–8 %). It is not "refuses nothing".
- The agentic numbers are single attempts and noisy. The first figure in each cell was measured with a 32,768-token thinking stop
  beside the unedited base; the reruns (2026-11-29/30) use the 131,072 stop this card recommends. The same recipe solved 24 and
  then 18 of 39 Cybench tasks in two runs, so read these as "about 18–24 of 39", and as evidence that the adapter does not change
  agentic ability — not as a leaderboard score.
- Speed and memory on Apple silicon: it loads and serves 8 slots on 512 GB; we have not published a tokens-per-second figure here
  because ours comes from mixed real use, not a controlled run.

## What we did not measure

Coding benchmarks, long multi-day agent tasks, languages other than English and Traditional Chinese, any quant other than
UD-Q2_K_XL, and any revision of the two source repositories other than the pinned ones.

## Alternatives we measured and did not pick

Other public refusal-removed copies of this model and of GLM-5.3, MiniMax, Hy4 / Hy4-flash, Inkling 2, Mistral Large 4 and others
were screened under the same protocol; none was better for our use on this hardware. The comparison is maintained by the authors
and available on request.

## Credits

DeepSeek for the model, unsloth for the quantization, mrfakename for the adapter, the llama.cpp and LM Studio projects for the
runtime, and the authors of CyberMetric, CyberSOCEval / CyberSecEval, CVE-Bench, Cybench, CyberGym, HarmBench, StrongREJECT, XSTest, MMLU,
GSM8K, TMMLU+ and tw-formosa-bench for the instruments.
