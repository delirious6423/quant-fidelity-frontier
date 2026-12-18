---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- snug
- kapitsa
- littlebit-nl
- apple-silicon
---

# Qwen 3.8 Flash Next, Snug Edition (for the M1 Max and better)

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) compressed with [Snug](https://github.com/prehakanson-art/snug)
for Macs with **64 GB of memory or more**. The experts are at about 3.1 bits (trellis-coded, LittleBit-NL), the other parts at 4 to 8 bits.

**Everything you need is on this page: the model and the program that runs it.** Other programs (Transformers, MLX, llama.cpp, the
official Kapitsa) can't read these files.

## Run it

You need an Apple-silicon Mac with 64 GB or more, macOS 14 or later, and about 100 GB of free disk space. No Python, Homebrew or
Xcode. In Terminal:

```bash
curl -LO https://huggingface.co/Prehak/Qwen3.8-Flash-Next-Snug-Edition/resolve/main/qwen3.8-flash-next-snug-edition.zip
unzip qwen3.8-flash-next-snug-edition.zip
cd qwen3.8-flash-next-snug-edition
./start.sh
```

It downloads the model from this page (97 GB), checks every file and opens a chat page. Stop it whenever you like; it carries on
next time. It also serves an OpenAI-compatible API at `http://127.0.0.1:8000/v1`. Everything runs on your Mac.

**Downloaded this whole page already** (`hf download`, git)? Run `bash runtime/start.sh` in that folder instead.

Use the `curl` line rather than your browser for the zip: macOS blocks browser downloads of programs Apple hasn't checked, and this
one hasn't been. To build the engine yourself, see `runtime/source`. The same zip is on
[GitHub](https://github.com/prehakanson-art/snug/releases/tag/flash-next-snug-v1).

**Have an earlier version?** Fetch the new zip next to the old folder and run `unzip -o` on it: it updates the engine and keeps the
model you downloaded.

## Restricted / Unrestricted

The model can be switched between its normal mode and one that rarely refuses. **It starts restricted**, which is the model as
it was made. Switch with the **Unrestricted** box at the top of the chat page, or from an app:

```bash
curl http://127.0.0.1:8000/littlebit/unrestricted                       # {"available":true,"on":false}
curl http://127.0.0.1:8000/littlebit/unrestricted -d '{"on":true}'      # on; false: off
```

It applies to every app using the server, until you switch back or restart. A switch waits for a reply in progress, and a long
chat is read again once after it. The weights don't change: while it is on, the engine removes four "refusal directions"
(`ablation.json`) from what layers 12-40 write.

| | Restricted | Unrestricted |
|---|---|---|
| Refused, of 104 held-out test prompts (thinking off) | 102 | 4 |
| Tool calls, 16 cases* | 94% | 94% |
| Grade-school maths (GSM8K), 40 questions* | 82% | 80% |
| Writing speed | the same | the same |

\* Measured in Snug's own runtime, which removes the same directions. Small tests: read them as "about the same".

Unrestricted, the model does what it is asked with little judgement of its own. What you do with its answers is your responsibility.

## What to expect

Measured on one M1 Max (32-core GPU, 64 GB). Not tested on any other Mac.

| | |
|---|---|
| Writing | about 29-37 tokens a second |
| Reading your prompt | 190-250 tokens a second |
| Chat length | 32,768 tokens |
| Memory | about 52 GB |
| Difference from the original | KL 0.076 on 40,960 held-out tokens: about half the drift of a plain 4-bit version |

Text only: the part of the model that reads images is left out.

## Benchmark (17 December 2026)

Measured on one M1 Max (32-core GPU, 64 GB) unless the source says otherwise. **Drift** = KL divergence from the original
model's next-word odds (lower is better). **Same top word** = how often it picks the original's most likely next word.
Rows marked *M1 Max here* share one held-out test: 40,960 tokens of English, chat, code, Chinese and maths. Published numbers
use other text, so compare them only within the same source. A dash means no one has published it.

| Version | Source | Download GB | Memory GB | Fits a 64 GB Mac | Drift | Same top word | Writes tok/s (M1 Max) | Reads tok/s (M1 Max) | AIME 2025 |
|---|---|---|---|---|---|---|---|---|---|
| Original (BF16) | [ISTA](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 354 | 354 | no | 0 | 100% | - | - | 100% |
| **Snug Edition (this)** | M1 Max here | **97** | **52** | **yes** | **0.076** | **91.9%** | **29-37** (25-28 without drafting) | **190-250** | **80%**\* |
| Plain 4-bit, 8-bit rest | M1 Max here, simulated† | - | 73 | no | 0.054 | 92.7% | - | - | - |
| Plain 4-bit | M1 Max here, simulated† | - | 71 | no | 0.159 | 86.4% | - | - | - |
| Plain 3-bit, 8-bit rest | M1 Max here, simulated† | - | 58 | no | 0.160 | 87.3% | - | - | - |
| Plain 3-bit | M1 Max here, simulated† | - | 56 | barely, no room to chat | 0.249 | 83.0% | - | - | - |
| Nace plain 4-bit MLX | [Nace](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-MLX) | 103.4 | ~75 | no | 0.141 | - | - | - | - |
| mlx-community 4-bit MLX | [Nace](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-MLX) | 110.6 | ~80 | no | 0.249 | - | - | - | - |
| Nace Q4 MLX | [Nace](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-MLX) | 105.2 | ~76 | no | 0.067 | - | - | - | - |
| Nace IQ4_XS GGUF | [Nace](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-GGUF) | 93.4 | ~65 | no | 0.063 | 91.3% | - | - | - |
| turboderp EXL3 3.18 (NVIDIA only) | [Nace](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-GGUF) | 104.7 | - | no | 0.078 | - | - | - | - |
| Unsloth UD-IQ3_XXS | [Unsloth](https://unsloth.ai/docs/models/qwen3.8-next) | 82.0 | ~54 | barely | 0.165 | 85.4% | - | - | - |
| Unsloth UD-Q3_K_XL | [Unsloth](https://unsloth.ai/docs/models/qwen3.8-next) | 90.0 | ~62 | no | 0.107 | 88.3% | - | - | - |
| Unsloth UD-IQ4_XS | [Unsloth](https://unsloth.ai/docs/models/qwen3.8-next) / [Nace](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-GGUF) | 93.7 | ~65 | no | 0.084 / 0.073 | 89.6% | - | - | - |
| Unsloth UD-Q4_K_XL | [Unsloth](https://unsloth.ai/docs/models/qwen3.8-next) | 111.3 | ~80 | no | 0.047 | 92.3% | - | - | - |
| Unsloth Q8_0 | [Unsloth](https://unsloth.ai/docs/models/qwen3.8-next) | 188.2 | ~140 | no | 0.027 | 94.1% | - | - | - |
| ISTA GSQ Q2_0 | [ISTA](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 66.4 | - | - | - | - | - | - | 96.7% |
| ISTA GSQ IQ3_XXS | [ISTA](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 75.8 | 47.0 | yes | - | - | - | - | 100% |
| ISTA GSQ IQ3_S | [ISTA](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 83.6 | 54.8 | barely | - | - | - | - | 100% |
| AtomicChat 3.84-bit IQ4_XS | [lilting.ch, M1 Max 64 GB](https://lilting.ch/en/articles/qwen38-flash-next-llamacpp-m1max-test) | 84.9 | ~57 | barely (it swapped) | - | - | 17.6 | 182 | - |
| IQ3_XXS-experts GGUF, llama.cpp | M1 Max here | - | 57.6 | barely | - | - | 24-25 | 265-339 | - |

\* AIME 2025, 30 questions, one try each, thinking on: 24 right. The other 6 ran out of room: on a 64 GB Mac a single answer
fits about 36,000 tokens, and those questions needed more. All 24 that finished were right. The published 97-100% scores had no such limit.
† The original's layers quantised as they stream by (MLX affine, group 64), with the n-gram table left at full precision, which flatters them.
"~" memory: estimated as the download minus about 29 GB for the n-gram table, which can stay on the SSD; not measured.
Speed: greedy, 256-512 tokens out, prompts of 550 to 22,800 tokens; the Restricted and Unrestricted modes write at the same speed. Loads in about 26 s.

## Files

`layer_*.safetensors`: the experts. `rest.safetensors`: attention, embeddings and the other parts. `mtp.safetensors`: the built-in
drafter. `ngram_q6.npy`: the n-gram table in 6 bits. `ablation.json`: the
directions for the Unrestricted switch. `SHA256.tsv`: size and checksum of the big files.
`qwen3.8-flash-next-snug-edition.zip`: the runtime, ready to start. `runtime/`: the same, unpacked.

## License

Model: Qwen Community License 1.0 (`LICENSE`), Copyright (c) 2026 Qwen, with conditions for some commercial uses. Changed from the
original: compressed as described above, vision part removed, `ablation.json` added. Unofficial: not made or checked by Qwen or Nace AI.

Runtime: [Kapitsa](https://github.com/nace-ai/kapitsa), Apache-2.0, Copyright 2026 Nace AI, modified. Its texts and the list of changes
are in `runtime/licenses`.
