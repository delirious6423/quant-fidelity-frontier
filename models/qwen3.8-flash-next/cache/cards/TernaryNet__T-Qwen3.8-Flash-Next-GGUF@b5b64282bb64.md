---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
tags:
- ternary
- gguf
- llama.cpp
- moe
- quantized
---

# T-Qwen3.8-Flash-Next: ternary Qwen3.8 Flash Next for llama.cpp

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team, compressed for llama.cpp to 2.41
bits per weight: 37.81 GB of core weights, 96 % of them three- or five-level, plus the model's 28.8 GB n-gram table,
which can stay in system RAM. It runs on a single 48 GB GPU at the model's full 262,144-token context. At that context
it keeps 98.9 % of the original's average score across six reasoning, coding and knowledge benchmarks (Unsloth's
UD-IQ1_S: 97.7 %), scores 1.14 points above UD-IQ1_S at about the same size, and decodes 1.04-1.14x as fast on the same
build. The routed experts are stored as ternary and five-level weights in exact packed formats, run by TernaryNet's
llama.cpp fork. It also reads images, with the original's own vision encoder in its original precision, and ships the
original's multi-token-prediction layer as a draft model that makes single-request decoding 1.36x as fast.

## At a glance

| | T-Qwen3.8-Flash-Next | Unsloth UD-IQ1_S | Original |
|---|---|---|---|
| Core weights | 37.81 GB (2.41 bits per weight) | **37.57 GB** | about 252 GB (BF16) |
| Accuracy, mean of 6 benchmarks | **92.76** | 91.62 | 93.77 |
| Share of the original's score | **98.9 %** | 97.7 % | |
| Decode, 1 request, RTX PRO 6000 | **157 tokens/s** | 147 tokens/s | |
| Decode, 16 requests together | **741 tokens/s** | 665 tokens/s | |
| GPU memory, full 262k context | 44.8 GB (n-gram table in system RAM) | | |
| Image questions, RealWorldQA | 84.0 | | 85.9 |
| Decode, 1 request, with the draft model | **212 tokens/s** | | |

All three were benchmarked with the same harness and settings. Details below.

## Accuracy

Every answer could use the model's full 262,144-token context. Differences are paired by question, with standard errors
clustered by question in brackets:

| Benchmark | Samples | T-Qwen3.8 | UD-IQ1_S | vs UD-IQ1_S | Original | vs original |
|---|---|---|---|---|---|---|
| HMMT February 2026 | 8 | **96.97** | 96.21 | +0.76 (0.93) | 98.48 | −1.52 (0.90) |
| AIME 2025 | 8 | **100.00** | 99.17 | +0.83 (0.58) | 99.58 | +0.42 (0.42) |
| LiveCodeBench v6 | 2 | **87.14** | 82.86 | +4.29 (1.85) | 89.71 | −2.57 (1.58) |
| GPQA Diamond | 4 | **90.91** | 90.15 | +0.76 (1.03) | 92.30 | −1.39 (1.02) |
| MMLU-Pro (1,203-question subset) | 2 | **88.45** | 88.15 | +0.29 (0.51) | 89.11 | −0.67 (0.48) |
| IFEval (prompt-level strict) | 2 | 93.07 | **93.16** | −0.09 (0.67) | 93.44 | −0.37 (0.69) |
| **Average of the 6** | | **92.76** | 91.62 | **+1.14 (0.42)** | 93.77 | −1.02 (0.38) |

UD-IQ1_S is 2.15 points below the original on the same average (standard error 0.43), so this file's loss is under half
of UD-IQ1_S's; no single benchmark puts this file two standard errors below the original.

At shorter output limits (an answer cut at the limit counts as wrong), means of the same six:

| Output limit | T-Qwen3.8 | UD-IQ1_S | vs UD-IQ1_S | Original | vs original |
|---|---|---|---|---|---|
| 262,144 tokens (full context, above) | **92.76** | 91.62 | +1.14 (0.42) | 93.77 | −1.02 (0.38) |
| 65,536 tokens | **86.97** | 86.33 | +0.64 (0.50) | 88.95 | −1.99 (0.58) |
| 32,768 tokens | 77.19 | **77.47** | −0.28 (0.60) | 78.14 | −0.94 (0.68) |

Two runs of UD-IQ1_S on the same questions (on two server builds) differed by 0.9 points on the average at a
65,536-token budget, so read the difference from UD-IQ1_S as a small lead, not a decisive one. Most of it comes from
LiveCodeBench; on the other five benchmarks the average difference is +0.5.

How they were run: llama-server on TernaryNet's llama.cpp fork, the same build for all three; temperature 1.0, top-p
0.95, top-k 20, min-p 0.05 (the server's default), per-answer seeds, thinking on, the original's chat template, and the
same 4-bit n-gram table file for all three. "Original" is the original's 8-bit weights (Unsloth's Q8_0 GGUF), run in the
same way on the same questions and seeds, with the same 4-bit n-gram table as both files. Every answer was first
generated up to 65,536 tokens; an answer still unfinished there (178 of 5,134 for this file, 154 for UD-IQ1_S, 137 for
the original) was continued from its exact tokens up to 262,144. Two answers of this file and one of UD-IQ1_S were still
unfinished at 262,144 and count as wrong; none of the original's.

## Images

The vision encoder (`mmproj-T-Qwen3.8-Flash-Next-BF16.gguf`) is the original's vision tower and projector, converted
without quantisation (BF16 weights, F32 norms); its tensors are byte-identical to the encoder file in Unsloth's GGUF.
RealWorldQA, 765 questions, 2 samples each, thinking on, the same sampler and engine as above, the same encoder file for
both models and the original's 8-bit weights as in the accuracy table; the images were sent as PNG. The difference is
paired by question, with its standard error (clustered by question) in brackets:

| Benchmark | Samples | T-Qwen3.8 | Original | vs original |
|---|---|---|---|---|
| RealWorldQA | 2 | 84.0 | 85.9 | −1.9 (0.8) |

This file keeps 97.8 % of the original's score here. The original's model card reports 88.5 for RealWorldQA with Qwen's
own harness. The server in this release reads PNG and JPEG images; convert WebP images first.

## Speed

Tokens per second on one NVIDIA RTX PRO 6000, both files on release `t-qwen3.8-v2-4fa92f1` with the same n-gram table,
`llama-batched-bench`, 256 generated tokens per request, the better of two runs (one run for the 131,072-token rows):

| | T-Qwen3.8 | UD-IQ1_S |
|---|---|---|
| Decode, 1 request (512-token prompt) | **156.8** | 146.8 |
| Decode, 4 requests together | **404.5** | 356.2 |
| Decode, 16 requests together | **740.5** | 665.3 |
| Decode, 1 request after a 131,072-token prompt | **125.1** | 120.5 |
| Decode, 4 requests after 131,072-token prompts | **282.4** | 262.2 |
| Prompt processing, 16 prompts of 512 tokens | **5,237** | 4,855 |
| Prompt processing, one 131,072-token prompt | **4,381** | 4,125 |
| Decode, 1 request, with the draft model (5 prompts x 256 tokens, greedy) | **211.5** (plain: 155.5) | |

Most of the speed of both files comes from the fork's kernels, which also run UD-IQ1_S faster than stock llama.cpp; the
difference between the two columns is the files. Keeping the n-gram table in system RAM instead of on the GPU cost no
measurable speed with the earlier packing of these weights (decode 159 / 378 / 599 tokens/s at 1 / 4 / 16 requests
through llama-server, against 155 / 381 / 581 with the table on the GPU).

The draft model (`mtp-T-Qwen3.8-Flash-Next-Q8_0.gguf`) is the original's multi-token-prediction layer in 8-bit, with
its own copy of the embedding and output head. It drafts one token ahead and 82 % of drafted tokens are accepted, for
1.36x the single-request decode speed (the BF16 version measured 1.27x at the same acceptance). With it, greedy outputs
can differ from the plain run's: the model then checks two tokens per step, which rounds slightly differently, and in our
checks the first difference always came at a near-tie (the two most likely tokens within 0.3 nats of each other, where
the typical gap was 2 to 10 nats).

## Memory

| Setup | GPU memory | System RAM | Notes |
|---|---|---|---|
| One 48 GB GPU, n-gram table in system RAM | 38.7 GB at a 64k context; 44.8 GB at 262k (one conversation); 52.8 GB for two 262k conversations | room to cache the 28.8 GB table | full speed |
| One 96 GB GPU, everything on the GPU | the model, the table and six 262k conversations (84,565 of 97,887 MiB) | small | full speed |
| One GPU, routed experts in system RAM | 5.1 GB | about 63 GB for the experts and the table | see below |

The first and third rows were measured with the earlier packing of these weights, which is 0.37 GB larger; this file
needs slightly less. The n-gram table is read a few rows at a time, so it can also stay on a fast SSD and be read on
demand; the first prompts after a cold start are then slower.

With the routed experts in system RAM the CPU does the expert work. Decode in tokens/s, one RTX PRO 6000 and an AMD EPYC
9B45 (Zen 5):

| CPU cores | 8 | 32 |
|---|---|---|
| Release `t-qwen3.8-v2-4fa92f1`, with `--no-host` | **40.5** | **51.4** |
| The same, built for AVX2 only (CPUs without AVX-512) | **37.5** | |

Add `--no-host` so llama.cpp repacks the experts into the CPU kernels' layout. On Arm CPUs with dot-product instructions
the release has kernels for these weight types too; Arm speed was not measured.

## Quickstart

This file needs TernaryNet's llama.cpp fork:
[github.com/TernaryNet/llama.cpp](https://github.com/TernaryNet/llama.cpp), release
[`t-qwen3.8-v2-4fa92f1`](https://github.com/TernaryNet/llama.cpp/releases/tag/t-qwen3.8-v2-4fa92f1). Stock llama.cpp
cannot load it, and neither can earlier releases of the fork.

```bash
# 1. build the server
git clone -b t-qwen3.8-v2-4fa92f1 https://github.com/TernaryNet/llama.cpp && cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build -j --target llama-server

# 2. download the model and the n-gram table
hf download TernaryNet/T-Qwen3.8-Flash-Next-GGUF --local-dir .

# 3a. a 48 GB GPU: the n-gram table stays in system RAM
./build/bin/llama-server -m T-Qwen3.8-Flash-Next.gguf --ple T-Qwen3.8-Flash-Next-ngram-IQ4_NL.gguf_file \
  -ot "per_layer_token_embd=CPU" -ngl 999 -c 262144 -np 1 --jinja --temp 1.0 --top-p 0.95 --top-k 20

# 3b. a 96 GB GPU: everything on the GPU, several long conversations at once
./build/bin/llama-server -m T-Qwen3.8-Flash-Next.gguf --ple T-Qwen3.8-Flash-Next-ngram-IQ4_NL.gguf_file \
  -ngl 999 -c 1572864 -np 6 --jinja --temp 1.0 --top-p 0.95 --top-k 20

# images: add the vision encoder to either command
#   --mmproj mmproj-T-Qwen3.8-Flash-Next-BF16.gguf
# faster single-request decoding: add the draft model
#   -md mtp-T-Qwen3.8-Flash-Next-Q8_0.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 1
```

- `--ple` loads the n-gram table file beside the model.
- Answers on hard reasoning tasks are long (the median HMMT answer is about 24,000 tokens). Allow the full context.

## What is in the files

Four files: the model (`T-Qwen3.8-Flash-Next.gguf`), the n-gram table, the vision encoder and the draft model; checksums
in `SHA256SUMS`. The last two are optional.

| Weights | Format | Bits per weight | Share of the core weights |
|---|---|---|---|
| Routed experts, 257 of each layer's 512 | five-level codes {-2 .. 2}, one fp16 scale per 64 weights, 640-weight blocks (type P5_4) | 2.60 | 48.2 % |
| Routed experts, the other 255 | ternary codes {-1, 0, 1}, one fp16 scale per 64 weights, 640-weight blocks (type T3_7) | 1.85 | 47.8 % |
| Attention, linear attention, shared expert | 27-level codes, one fp16 scale per 128 weights (type U27_1) | 5.00 | 2.3 % |
| Embedding, output head, other matrices | Q8_0 | 8.50 | 1.6 % |
| Norms and other vectors | as in the original | | 0.06 % |
| **Core, all of the above** | | **2.41** | **125.7 billion weights, 37.81 GB** |
| n-gram table, in its own file | IQ4_NL (byte-identical to Unsloth's table) | 4.50 | 51.2 billion entries, 28.8 GB |
| Vision encoder, in its own file | the original's, BF16 (norms F32) | 16 | 449 million weights, 0.91 GB |
| Draft model, in its own file | the original's multi-token-prediction layer (512 experts) and a copy of the embedding and output head, Q8_0 | 8.50 | 3.88 billion weights, 4.14 GB |

The ternary and five-level experts sit in two stacks; the routing picks each expert from its own stack.

## Known properties

- The accuracy figures were measured with an earlier packing of the same weights (38.18 GB: the same codes and scales in
  128-weight blocks). On CUDA this file gives logits sha256-identical to that packing at every batch size checked (1, 2,
  3, 4, 9, 16 and 512 tokens per step), so the figures hold for this file. The CPU table was measured on that packing
  with the fork's earlier CPU kernels; on x86 this release repacks this file into exactly the same layout, bit for bit,
  so the CPU path computes the same products.
- One run per file. The UD-IQ1_S run-to-run difference above (0.9 points) is the best guide to how much a single run
  moves.
- Answers are long: longer than the original's on all six benchmarks, and four in ten HMMT answers pass 32,000 tokens.

## Licence and credit

The model is Qwen's Qwen3.8-Flash-Next, released under the Qwen Community License 1.0; these files are distributed
under the same licence, whose text is in `LICENSE`. Credit to the Qwen team for the model, and to Unsloth for UD-IQ1_S,
the 8-bit GGUF of the original used as the reference above, and the IQ4_NL n-gram table, which our own conversion
reproduces byte for byte.
