---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language: [ar, bg, bn, cs, da, de, el, en, es, et, fa, fi, fr, he, hi, hr, hu, id, it, ja, ko, lt, lv, ms, nb, nl, pl, pt, ro, ru, sk, sl, sr, th, tl, tr, uk, vi, zh]
model-index:
- name: gemma-4-26B-A4B-it-multilingual-int4-int8
  results:
  - task: {type: translation, name: Translation}
    dataset: {name: FLORES+ devtest (38 languages <-> English), type: openlanguagedata/flores_plus, split: devtest}
    metrics:
    - {type: comet, name: COMET-22 x100 (mean of 76 directions), value: 89.13}
    - {type: comet, name: COMET-22 x100 into lv/lt/et/hu/fi/sl/hr/sk, value: 87.82}
    - {type: chrf, name: chrF++ (mean sentence score), value: 60.2}
  - task: {type: text-generation, name: Text Generation}
    dataset: {name: MMLU-Pro, type: TIGER-Lab/MMLU-Pro, split: test}
    metrics:
    - {type: accuracy, name: accuracy (5-shot chain of thought, thinking off), value: 81.1}
  - task: {type: text-generation, name: Text Generation}
    dataset: {name: IFEval, type: google/IFEval, split: train}
    metrics:
    - {type: accuracy, name: prompt-level strict accuracy (thinking off), value: 88.4}
tags: [gemma4, quantized, int4, int8, mixed-precision, compressed-tensors, llm-compressor, gptq, multilingual, translation, vllm]
---

# Gemma 4 26B-A4B-it — multilingual INT4/INT8 mixed quantization for vLLM

A mixed-precision quantization of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) that vLLM serves
natively (compressed-tensors), calibrated on multilingual text. On FLORES+ (38 languages, both directions) it is **within 0.1 COMET of the unquantized
model**, and it keeps most of the quality that common 4-bit versions lose in smaller European languages (Latvian, Lithuanian, Estonian, Hungarian).

- **Size:** 20.7 GB of files (19.2 GiB; about 6 bits per weight on average, scales and unquantized parts included). With multimodal inputs
  disabled, vLLM loads 17.3 GiB of weights into GPU memory (the image and audio encoders are probably not loaded then).
- **FLORES+:** COMET-22 89.13 vs 89.19 for the unquantized model and 88.78 for a popular AWQ INT4 build;
  translating into Latvian, Lithuanian, Estonian, Hungarian, Finnish, Slovenian, Croatian, Slovak it loses 0.37 points where the AWQ build loses 2.33.
- **Support-chat test (blind LLM judge):** 63 bad translations of 1,900 vs 88 for a popular AWQ INT4 build, 65 for the
  unquantized BF16 model and 61 for a 5-bit llama.cpp GGUF (details below).
  Counts compare only within one judging run, not with counts from other runs.
- **General intelligence:** no loss against the unquantized model on knowledge, reasoning, instructions or math
  (MMLU-Pro 81.1 vs 81.3); the AWQ INT4 build loses about 3 MMLU-Pro points (78.3). Details below.
- **Why not plain 5-bit:** vLLM has no 5-bit integer format; this mix spends 8 bits where quantization hurts most and 4 bits elsewhere.

## Scheme
| part | precision |
|---|---|
| MoE experts, layers 3–26 | INT4, symmetric, group size 32 (GPTQ) |
| MoE experts, layers 0–2 and 27–29 | INT8, symmetric, group size 704 (GPTQ) |
| attention (q/k/v/o) and dense MLP, all layers | INT8, symmetric, per channel (GPTQ) |
| router, embeddings / LM head, vision and audio encoders | unquantized (BF16) |

Weights only; activations stay 16-bit (W4A16 / W8A16).

## Usage (vLLM)
```bash
vllm serve darkaIO/gemma-4-26B-A4B-it-multilingual-int4-int8 --max-model-len 32768 \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'   # text only; drop this line for images
```
Built and first tested on an H100; speed was measured separately on an A100 80 GB (table below) and on an RTX 3090 (this paragraph).
Tested with vLLM 0.35.0rc1 (nightly, 2026-12), text input only. Images and audio pass through the unquantized encoders but
were not evaluated. On a 24 GB RTX 3090 (vLLM nightly, `--gpu-memory-utilization 0.95`, multimodal inputs disabled) the weights take 17.3 GiB and the KV cache
holds about 63k tokens at `--max-model-len 32768` (91k at 65536; 131072 does not fit). fp8 KV cache is not available on 3090-class GPUs.
Throughput on the 3090 with ~270-token prompts: 0.20 s per translation alone, 13 translations/s at 8 parallel requests (p50 0.55 s),
17 translations/s at 16 (p50 0.84 s).

## Speed
Same card for every model (A100 80 GB, vLLM 0.35.0rc1 nightly, 8k context, 380 translations of ~270-token prompts, temperature 0):

| model | weights in GPU memory | one request at a time (p50) | 8 parallel | 16 parallel |
|---|---|---|---|---|
| **this model** | 17.3 GiB | 0.17 s | 26 translations/s (p50 0.28 s) | 37/s (p50 0.40 s) |
| AWQ INT4 (cyankiwi QAT) | 15.6 GiB | 0.16 s | 34/s (p50 0.22 s) | 48/s (p50 0.30 s) |
| [EuroLLM-22B-Instruct-2512](https://huggingface.co/utter-project/EuroLLM-22B-Instruct-2512) (BF16) | 42.2 GiB | 0.82 s | 6.7/s (p50 0.91 s) | 8.6/s (p50 1.07 s) |
| [EuroLLM-9B-Instruct-2512](https://huggingface.co/utter-project/EuroLLM-9B-Instruct-2512) (BF16) | 17.1 GiB | 0.38 s | 18/s (p50 0.38 s) | 22/s (p50 0.44 s) |

Alone, this model is as fast as the AWQ INT4 build; under heavy load the AWQ build serves about 25–30% more requests per second
(its weights are all 4-bit). Being a mixture-of-experts model with ~4B active parameters, it is about 5× faster per request than the
dense EuroLLM 22B and fits a 24 GB card, which EuroLLM 22B does not.

## How it was built
[llm-compressor](https://github.com/vllm-project/llm-compressor) 0.15, `oneshot` with `GPTQModifier` (dampening 0.01, max sequence
length 2048) and `moe_calibrate_all_experts=True` (every expert sees every calibration token), after unpacking the fused experts with
`load_quantizable_moe`. Notes for anyone building similar checkpoints: vLLM's MoE INT path needs the group strategy, and all projections
of an expert must share one scheme (hence 8-bit experts use group size 704, which divides both 2816 and 704).

**Calibration data:** 4,108 chat samples, about 600k tokens, 38 languages, both directions to/from English; short translation instruction
(13% of tokens), 35% non-English text, and double weight for Latvian, Lithuanian, Estonian, Hungarian, Finnish, Slovenian, Croatian, Slovak.
- synthetic customer-support chat messages with the model's own translations (made by us; not released);
- sentence pairs from [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR), grouped into multi-turn chats.

## FLORES+ (public benchmark)
[FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) devtest: 1,012 sentences, 38 languages, both directions to/from English
(76,912 translations per model). Same vLLM setup and prompt for all three (temperature 0; prompt: *Translate the following text from
{source} to {target}. Reply with the translation only.* as the system message, the source sentence alone as the user message). Scores: [COMET-22](https://huggingface.co/Unbabel/wmt22-comet-da) ×100 and chrF++ (mean sentence score).

| | this model | AWQ INT4 | BF16 (unquantized) |
|---|---|---|---|
| COMET, all 76 directions | **89.13** | 88.78 | 89.19 |
| COMET, English → 38 languages | **89.48** | 88.87 | 89.57 |
| COMET, 38 languages → English | **88.79** | 88.69 | 88.80 |
| COMET, English → lv/lt/et/hu/fi/sl/hr/sk | **87.82** | 85.86 | 88.19 |
| chrF++, all | **60.2** | 59.6 | 60.3 |

Paired bootstrap per target language (95%): the AWQ build is significantly below BF16 in 26 of 38 languages, this model in 7
(Estonian −1.0, Slovenian −0.6, Lithuanian −0.5, and Greek, Bulgarian, Romanian, Chinese by 0.2 or less); it is slightly above in Japanese.
Translating into English, this model is within 0.1 of BF16 in every language; the AWQ build loses up to 0.4 (Latvian, Estonian).

<details><summary>COMET per language</summary>

| language | en→X this model | en→X AWQ | en→X BF16 | X→en this model | X→en AWQ | X→en BF16 |
|---|---|---|---|---|---|---|
| Arabic | 88.59 | 88.54 | 88.61 | 88.30 | 88.22 | 88.30 |
| Bengali | 88.13 | 87.93 | 88.21 | 89.36 | 89.24 | 89.39 |
| Bulgarian | 91.33 | 90.91 | 91.49 | 88.54 | 88.43 | 88.56 |
| Chinese | 89.59 | 89.64 | 89.73 | 87.78 | 87.70 | 87.75 |
| Croatian | 91.06 | 90.44 | 91.11 | 88.56 | 88.49 | 88.56 |
| Czech | 91.52 | 90.94 | 91.41 | 88.99 | 88.89 | 89.04 |
| Danish | 92.09 | 92.00 | 92.09 | 90.64 | 90.62 | 90.66 |
| Dutch | 88.82 | 88.70 | 88.86 | 87.87 | 87.84 | 87.89 |
| Estonian | 85.34 | 82.56 | 86.39 | 89.05 | 88.74 | 89.12 |
| Finnish | 93.17 | 92.88 | 93.26 | 90.29 | 90.24 | 90.31 |
| French | 89.39 | 89.39 | 89.37 | 89.74 | 89.68 | 89.73 |
| German | 89.16 | 89.01 | 89.18 | 89.79 | 89.75 | 89.82 |
| Greek | 88.48 | 87.62 | 88.68 | 87.95 | 87.96 | 87.99 |
| Hebrew | 89.34 | 88.37 | 89.41 | 88.69 | 88.52 | 88.75 |
| Hindi | 82.76 | 82.61 | 82.79 | 90.10 | 90.05 | 90.10 |
| Hungarian | 87.56 | 85.07 | 87.54 | 88.60 | 88.35 | 88.58 |
| Indonesian | 92.59 | 92.64 | 92.61 | 90.10 | 90.06 | 90.10 |
| Italian | 89.70 | 89.52 | 89.75 | 88.38 | 88.36 | 88.40 |
| Japanese | 92.43 | 92.37 | 92.37 | 88.64 | 88.63 | 88.63 |
| Korean | 91.06 | 90.92 | 91.07 | 89.05 | 88.99 | 89.05 |
| Latvian | 83.82 | 80.42 | 84.21 | 87.55 | 87.14 | 87.52 |
| Lithuanian | 85.71 | 82.26 | 86.21 | 86.75 | 86.44 | 86.67 |
| Malay | 90.68 | 90.69 | 90.73 | 89.72 | 89.61 | 89.75 |
| Norwegian Bokmål | 92.70 | 92.55 | 92.66 | 91.22 | 91.10 | 91.22 |
| Persian | 89.52 | 89.22 | 89.54 | 88.58 | 88.45 | 88.62 |
| Polish | 90.80 | 90.71 | 90.79 | 86.72 | 86.67 | 86.74 |
| Portuguese | 90.71 | 90.60 | 90.69 | 90.11 | 90.03 | 90.14 |
| Romanian | 91.10 | 90.59 | 91.25 | 89.73 | 89.69 | 89.76 |
| Russian | 91.01 | 90.90 | 90.97 | 87.34 | 87.26 | 87.32 |
| Serbian | 88.24 | 86.98 | 88.33 | 88.14 | 88.01 | 88.10 |
| Slovak | 89.48 | 88.25 | 89.72 | 88.52 | 88.41 | 88.59 |
| Slovenian | 86.42 | 85.00 | 87.04 | 87.82 | 87.56 | 87.83 |
| Spanish | 87.56 | 87.48 | 87.56 | 87.51 | 87.49 | 87.53 |
| Tagalog | 86.34 | 86.07 | 86.28 | 88.37 | 88.29 | 88.41 |
| Thai | 90.54 | 90.33 | 90.49 | 89.11 | 89.08 | 89.16 |
| Turkish | 91.38 | 91.26 | 91.39 | 90.13 | 90.00 | 90.15 |
| Ukrainian | 91.35 | 91.23 | 91.41 | 87.90 | 87.82 | 87.97 |
| Vietnamese | 90.58 | 90.55 | 90.63 | 88.34 | 88.29 | 88.32 |

</details>

Per-sentence outputs and scores: [darkaIO/flores-plus-translation-eval](https://huggingface.co/datasets/darkaIO/flores-plus-translation-eval) (gated, FLORES+ terms).

## Support-chat evaluation (blind LLM judge)
1,900 synthetic customer-support chat messages (50 per language, both directions to/from English), greedy decoding. They come from a
3,800-message set whose other half was used for calibration; only the unseen half is reported.
Judging: every output was first screened by `liquid/d1-ultra` (a decision model); every line where any version looked doubtful
or the versions disagreed (1337 of the 1,900 lines) was then scored 1–5 by Gemini 3.5 Flash with all versions blind and shuffled in one prompt.
"Bad" = score ≤ 2 (meaning wrong or partly wrong, wrong language, or added text).

| version | bad (1,900) | bad in lv/lt/et (150) | bad in hu (50) | bad in fi/sl/hr/sk (200) |
|---|---|---|---|---|
| **this model** | 63 | 33 | 1 | 14 |
| llama.cpp UD-Q5_K_XL (5-bit GGUF) | 61 | 34 | 1 | 11 |
| AWQ INT4 ([cyankiwi QAT](https://huggingface.co/cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4)) | 88 | 41 | 6 | 18 |
| BF16 (unquantized reference, same vLLM setup) | 65 | 35 | 1 | 14 |
| [EuroLLM-22B-Instruct-2512](https://huggingface.co/utter-project/EuroLLM-22B-Instruct-2512) (BF16) | 253 | 7 | 3 | 13 |
| [EuroLLM-9B-Instruct-2512](https://huggingface.co/utter-project/EuroLLM-9B-Instruct-2512) (BF16) | 498 | 38 | 7 | 38 |

EuroLLM covers 29 of the 38 test languages (not Bengali, Persian, Hebrew, Indonesian, Malay, Serbian, Thai, Tagalog, Vietnamese), which
explains most of its count. On its own 29 languages (1,450 lines): this model 59 bad, EuroLLM 22B 64, EuroLLM 9B 224.
EuroLLM 22B is clearly better in Latvian, Lithuanian and Estonian (7 vs 33 bad) and makes more mistakes in the other languages; it is also about 5× slower per request and needs
a 48 GB+ GPU (see Speed).

Bad translations per language (50 lines each):

| language | this model | 5-bit GGUF | AWQ INT4 | BF16 | EuroLLM 22B | EuroLLM 9B |
|---|---|---|---|---|---|---|
| Arabic | 0 | 0 | 0 | 0 | 1 | 6 |
| Bengali | 0 | 0 | 0 | 0 | 33 | 36 |
| Bulgarian | 0 | 0 | 1 | 0 | 2 | 10 |
| Chinese | 0 | 0 | 1 | 0 | 0 | 4 |
| Croatian | 2 | 1 | 3 | 1 | 4 | 15 |
| Czech | 0 | 0 | 1 | 0 | 5 | 7 |
| Danish | 2 | 2 | 2 | 2 | 4 | 5 |
| Dutch | 1 | 1 | 2 | 1 | 1 | 4 |
| Estonian | 6 | 9 | 14 | 10 | 2 | 14 |
| Finnish | 3 | 1 | 2 | 2 | 2 | 9 |
| French | 0 | 0 | 0 | 0 | 1 | 7 |
| German | 0 | 0 | 0 | 0 | 0 | 7 |
| Greek | 4 | 4 | 7 | 4 | 4 | 9 |
| Hebrew | 0 | 0 | 0 | 0 | 31 | 35 |
| Hindi | 0 | 0 | 0 | 0 | 1 | 1 |
| Hungarian | 1 | 1 | 6 | 1 | 3 | 7 |
| Indonesian | 0 | 0 | 0 | 0 | 8 | 23 |
| Italian | 0 | 0 | 0 | 0 | 1 | 6 |
| Japanese | 0 | 0 | 0 | 0 | 3 | 2 |
| Korean | 0 | 0 | 1 | 0 | 5 | 7 |
| Latvian | 12 | 12 | 12 | 14 | 2 | 7 |
| Lithuanian | 15 | 13 | 15 | 11 | 3 | 17 |
| Malay | 0 | 0 | 0 | 0 | 15 | 33 |
| Norwegian Bokmål | 2 | 2 | 2 | 2 | 4 | 10 |
| Persian | 0 | 0 | 0 | 0 | 23 | 32 |
| Polish | 0 | 0 | 2 | 0 | 2 | 8 |
| Portuguese | 0 | 0 | 0 | 0 | 1 | 8 |
| Romanian | 0 | 0 | 1 | 0 | 2 | 6 |
| Russian | 0 | 0 | 0 | 0 | 0 | 12 |
| Serbian | 3 | 3 | 1 | 3 | 9 | 22 |
| Slovak | 4 | 3 | 5 | 5 | 4 | 7 |
| Slovenian | 5 | 6 | 8 | 6 | 3 | 7 |
| Spanish | 1 | 1 | 1 | 1 | 1 | 6 |
| Tagalog | 0 | 0 | 0 | 0 | 20 | 25 |
| Thai | 1 | 1 | 1 | 1 | 30 | 35 |
| Turkish | 0 | 0 | 0 | 0 | 2 | 8 |
| Ukrainian | 1 | 1 | 0 | 1 | 1 | 8 |
| Vietnamese | 0 | 0 | 0 | 0 | 20 | 33 |

Limitations: LLM judges can be wrong on single lines; the test set is synthetic support chat, so other domains may differ; numbers compare
versions within one judging run and are not comparable to other benchmarks.

## General intelligence (knowledge, reasoning, instructions)
Quantization can cost more than translation quality, so the same four versions answered the same public test questions
(vLLM chat endpoint, the model's chat template, thinking off, temperature 0). Accuracy ×100. \* = significantly below BF16
(paired bootstrap over the same questions, 95%).

| test | this model | AWQ INT4 | all-INT4 build (ours, unreleased) | BF16 (unquantized) |
|---|---|---|---|---|
| MMLU-Pro (knowledge + reasoning, 12,032) | **81.1** | 78.3\* | 78.6\* | 81.3 |
| IFEval (instruction following, 541, prompt-level strict) | **88.4** | 86.9 | 87.8 | 88.5 |
| GSM8K (math, 1,319) | **94.8** | 94.6 | 93.9 | 94.5 |
| Global-MMLU English (2,000) | **79.5** | 77.5\* | 78.9\* | 79.8 |
| Global-MMLU German/Czech/Polish (6,000) | **72.4** | 70.7\* | 71.7\* | 72.5 |
| Global-MMLU Lithuanian (2,000) | **62.5** | 61.6 | 61.8 | 62.4 |
| Belebele reading, lv/lt/et/hu/fi/sl/hr/sk (7,200) | **90.8** | 90.0\* | 90.6\* | 91.1 |
| Belebele Latvian | **90.3** | 88.7\* | 90.7 | 90.2 |
| Belebele Lithuanian | **90.7** | 88.8\* | 89.7\* | 91.0 |
| Belebele Estonian | **89.7** | 87.7\* | 88.3 | 89.6 |
| Belebele English | **96.0**\* | 95.8\* | 96.3 | 96.6 |

- This model has no significant loss on MMLU-Pro, IFEval, GSM8K or Global-MMLU; on Belebele it is significantly lower only in Finnish and English (about 1 and 0.6 points).
- Both versions with every layer in 4 bits (the AWQ INT4 build and our own all-INT4 test build) lose about 3 MMLU-Pro points and
  0.8–2.3 Global-MMLU points; the AWQ build also loses 1.5–2.2 points of reading comprehension in Latvian, Lithuanian and Estonian.
  The parts this model keeps in 8 bits (attention and the first and last three layers) appear to be what keep it at the unquantized level.

Method: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.13 for MMLU-Pro (5-shot, chain of thought), IFEval and
GSM8K (`gsm8k_cot_llama`, answer limit raised from 512 to 2,048 tokens because Gemma 4's worked answers were being cut off).
[Belebele](https://huggingface.co/datasets/facebook/belebele) (900 questions per language) and
[Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU) (2,000 questions per language, same seeded sample for every version)
as chat multiple choice: the question plus *Answer with the letter of the correct option only.*; an answer without a letter counts as wrong.
Log-likelihood scoring was tried first and dropped: it gave implausible scores for this instruction-tuned model (e.g. 36% on English Global-MMLU).
Two A100 80 GB GPUs; this model and AWQ INT4 on one, BF16 and the all-INT4 build on the other.

## Comparison with Qwen4-35B-A3B
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0, mixture of experts, ~3B active) run the same way: vLLM, thinking off
(`reasoning_effort: "none"`), temperature 0, same prompts. Full model in BF16 on an RTX PRO 6000; the community 4-bit build
[ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) on a 24 GB RTX 3090.

**FLORES+**, COMET-22 ×100, all 76,912 translations:

| | this model | Gemma 4 26B BF16 | Qwen4-35B-A3B BF16 |
|---|---|---|---|
| All 76 directions | **89.13** | 89.19 | 88.76 |
| English → 38 languages | **89.48** | 89.57 | 88.81 |
| 38 languages → English | **88.79** | 88.80 | 88.70 |
| English → Latvian / Lithuanian / Estonian | **84.96** | 85.60 | 89.12 |
| English → Hungarian | **87.56** | 87.54 | 88.35 |
| English → the other 35 languages | **89.86** | 89.91 | 88.79 |

Qwen4 is much stronger in Latvian, Lithuanian and Estonian and weaker in most other languages (English → X, Qwen4 BF16 minus this model:
Latvian +4.8, Estonian +3.9, Lithuanian +3.8, Slovenian +2.2; Thai -2.9, Hebrew -2.8, Tagalog -2.2, Japanese -1.9, Arabic -1.9). Into English they are about equal.

The 4-bit Qwen4 build was run on a subset only (English → X: all 1,012 sentences for the eight smaller European languages, 200 for each other language; 14,096 translations):

| subset, per-language mean | this model | Qwen4 BF16 | Qwen4 W4A16 (3090) |
|---|---|---|---|
| English → lv/lt/et/hu/fi/sl/hr/sk (all 1,012 sentences each) | **87.82** | 89.45 | 88.88 |
| English → Latvian / Lithuanian / Estonian | **84.96** | 89.12 | 88.57 |
| English → Hungarian | **87.56** | 88.35 | 86.99 |
| English → the other 30 languages (200 sentences each) | **89.94** | 88.60 | 88.23 |

**Support chat** (same 1,900 unseen lines and judging method as above, in a separate judging run with these four versions; bad = score ≤ 2):

| version | bad (1,900) | lv/lt/et (150) | hu (50) | fi/sl/hr/sk (200) | other 30 languages (1,500) |
|---|---|---|---|---|---|
| **this model** | 61 | 31 | 3 | 13 | 14 |
| Gemma 4 26B BF16 (unquantized) | 59 | 29 | 1 | 13 | 16 |
| Qwen4-35B-A3B BF16 | 85 | 15 | 2 | 15 | 53 |
| Qwen4-35B-A3B W4A16 ([ultimaterex AutoRound](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound)) | 76 | 14 | 5 | 9 | 48 |

**Speed on one RTX 3090** (vLLM, ~270-token prompts, 8 parallel requests): this model 13 translations/s (p50 0.55 s); Qwen4 W4A16 6.4/s (p50 1.19 s),
and its KV cache holds only about 18 concurrent requests at 8k context (it also needs host RAM for its n-gram embedding table).

Qwen4's FLORES+ outputs and scores are in the [results dataset](https://huggingface.co/datasets/darkaIO/flores-plus-translation-eval) (columns `qwen4_bf16`, `qwen4_int4`).

## License and credits
Apache-2.0, same as the base model. Base model by Google DeepMind. Calibration uses Tatoeba sentences (CC BY 2.0 FR, © Tatoeba contributors).
Built by [Darka Software](https://darka.io).
