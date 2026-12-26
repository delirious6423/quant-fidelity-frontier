---
license: apache-2.0
library_name: mtplx
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- mlx
- mtplx
- apple-silicon
- macos
- mac
- qwen
- qwen3.8
- qwen3.8-27b
- 27b
- speculative-decoding
- multi-token-prediction
- mtp
- 4-bit
- 8-bit
- vision
- image-text-to-text
- tool-calling
- coding
- agents
- local-ai
- local-llm
- llm
- chat
- quantized
- fp16
- m1
- m2
- m1-max
- m1-ultra
- m2-max
- m2-ultra
- macbook-pro
- mac-studio
- claude-code
- codex
- opencode
- pi
- hermes
---

# Qwen 3.8 27B for M1 and M2 Macs: Optimized Speed FP16 (4-bit and 8-bit, MLX)

Qwen 3.8 27B is Qwen's open-weight model for coding, reasoning and pictures, and this is the pack of it for coding: 20.70 GB for Macs with Apple Silicon, vision included. It runs with [MTPLX](https://mtplx.com) on M1 and M2 Macs with 64 GB of memory or more, and as a tight fit with 32 GB.

**[MTPLX](https://mtplx.com): the fastest way to run Qwen 3.8 on a Mac.**

This is a Qwen3.8-27B MLX pack for MTPLX, the fastest way to run Qwen 3.8 27B on a Mac. The original, [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), has 27 billion parameters, a draft head of its own and a context window of 262,144 tokens. All of its 27 billion parameters work on every token, so it is slower than a Mixture-of-Experts model of the same size.

## Which pack for which Mac

| Memory | M3, M4 or M5 | M1 or M2 |
|---|---|---|
| 64 GB or more | [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed), or [Optimized Quality](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality) for the closest match | [Optimized Speed FP16](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16), or [Optimized Quality FP16](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16) for the closest match |
| 48 GB | [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed) | no such Mac |
| 32 or 36 GB | [Bare Speed](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed); [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed) is a tight fit | [Bare Speed FP16](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed-FP16); [Optimized Speed FP16](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16) is a tight fit |
| 16 to 31 GB | [Bonsai 2 27B](https://huggingface.co/Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed), the same model in half the memory | [Qwen 3.5 9B FP16](https://huggingface.co/Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed-FP16) |

The MTPLX app and `mtplx start` read your chip and your memory and offer what fits. From 36 GB on they suggest [Qwen 4 35B-A3B](https://huggingface.co/Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16) first. MTPLX in comparison: [mtplx.com/compare](https://mtplx.com/compare/).

## Start in two commands

```bash
brew install youssofal/mtplx/mtplx
mtplx start claude-code --model Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16
```

The second command downloads the pack, starts it and opens Claude Code on it. `codex`, `opencode`, `pi` and `hermes` work the same way. You need the current MTPLX and macOS 14 or later; `pip install mtplx` works too.

- **As an app:** get MTPLX at [mtplx.com](https://mtplx.com), open it and pick **Qwen 3.8 27B Optimized Speed FP16**.
- **For any other program:** `mtplx serve --model Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16` offers the OpenAI and Anthropic APIs on `127.0.0.1:8000`.

Qwen's own sampling is the default: temperature 1.0, top-p 0.95, top-k 20. Reasoning effort can be low, medium or xhigh.

## Speed

No M1 or M2 has been measured with this pack yet. These are the figures of its BF16 twin on an M5 Max, which is quicker than any M1 or M2.

MacBook Pro with M5 Max and 128 GB of memory, MTPLX 3.2.0, 26 December 2026, the Mac already hot, one answer each, tokens a second:

| Test | MTPLX 3.2.0 |
|---|---:|
| A file of 300 lines written back with five changes | 122 |
| An edit as a tool call | 114 |
| New code | 41 |
| A chat answer | 23 |

On a cool M5 Max earlier versions wrote a coding task at 58.7 tokens a second (2.7.0), a chat answer of 3,000 tokens at 64.3 and a file it had just written at 87.6 (both 2.10.0).

Longest conversation MTPLX plans for this pack:

| Memory | Longest conversation |
|---|---:|
| 32 GB | 8,192 tokens |
| 64 GB or more | 262,144 tokens |

## Quality

Compared with Qwen's original in BF16. For the mean KL divergence 0 is identical; "same first word" is how often the most likely next word is the same. The mixed texts are 2,389 places of code, prose, JSON and other languages. Measured on the BF16 twins, which hold the same compressed weights.

| Pack | Download | Rounded to | Mean KL, coding texts | Mean KL, mixed texts | Same first word (top-1), mixed texts |
|---|---:|---|---:|---:|---:|
| [Bare Speed FP16](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed-FP16) | 16.31 GB | 4-bit | 0.0376 | not measured | not measured |
| **Optimized Speed FP16** | 20.70 GB | 4-bit, sensitive parts 8-bit | 0.0220 | 0.012 | 96.0% |
| [Optimized Quality FP16](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16) | 29.97 GB | 8-bit | 0.00105 | 0.0005 | 99.3% |

**What is rounded, and how:** Most of the model is 4-bit in groups of 32. What suffers most stays at 8 bits: the word table, the output, the 48 output matrices of the linear attention and the last 8 feed-forward blocks. The draft head is 4-bit in groups of 64. The convolutions, the norms and the vision tower (333 tensors) stay in 16 bits, here in FP16.

## What MTPLX does not do by default

- **Unchecked guesses.** MTPLX drafts up to three tokens ahead with the model's own draft head. Every drafted word is checked by the full model, by the exact rejection rule. A wrong draft costs a little time and is thrown away, so the answers keep the model's own odds.
- **Leaving out the pictures.** The whole vision tower is in the pack.
- **Trading exactness for speed.** That is S-Mode. It is off until you switch it on (`--s-mode`).

## Pictures, tools and coding agents

It reads screenshots, diagrams and photos, calls tools, and works with Claude Code, OpenCode, Codex, Pi and Hermes. A chat keeps what it has read: the next message reads only what is new.

## Questions

**Can my Mac run Qwen 3.8 27B?** With 32 GB of memory or more, yes. With 16 to 31 GB and an M3, M4 or M5 take [Bonsai 2 27B](https://huggingface.co/Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed): the same model, rebuilt by Prism ML with three-valued weights.

**Which of the three sizes should I take?** Optimized Speed for coding. [Bare Speed FP16](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed-FP16) leaves more memory for long chats on a 32 GB Mac, [Optimized Quality FP16](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16) is the closest to the original.

**What is the difference between the BF16 and the FP16 packs?** The GPUs of M3, M4 and M5 compute in BF16, those of M1 and M2 do not. The compressed weights are the same. MTPLX picks the right pack for your Mac.

**May I use it at work?** Yes. It is under Apache 2.0.

**Does drafting change the answers?** No. The full model decides on every word.

**Does it run in other MLX programs?** The pack is made for MTPLX. We have not tested it anywhere else.

## License

Apache 2.0, like the original. Made from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). MTPLX is an independent project. More models for your Mac: [all MTPLX packs](https://huggingface.co/Youssofal).
