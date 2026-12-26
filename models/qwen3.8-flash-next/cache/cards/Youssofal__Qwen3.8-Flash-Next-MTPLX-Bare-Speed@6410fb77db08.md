---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
library_name: mtplx
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
- mlx
- mtplx
- apple-silicon
- macos
- mac
- qwen
- qwen3.8
- qwen3.8-flash-next
- flash-next
- 125b
- moe
- mixture-of-experts
- speculative-decoding
- multi-token-prediction
- mtp
- 4-bit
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
- bf16
- m3
- m4
- m5
- m5-max
- m5-ultra
- macbook-pro
- mac-studio
- claude-code
- codex
- opencode
- pi
- hermes
---

# Qwen 3.8 Flash-Next for Mac: Bare Speed (4-bit, MLX)

Qwen 3.8 Flash-Next is Qwen's large open-weight model for coding, agents and pictures, and this is the smallest pack of it for Macs with Apple Silicon: 106.34 GB, vision included. It runs with [MTPLX](https://mtplx.com) on M3, M4 and M5 Macs with 128 GB of memory or more, as a tight fit with 96 GB, and from MTPLX 3.2 also with 64 GB, where part of it is read from the SSD.

**[MTPLX](https://mtplx.com) is the fastest way to run Qwen 3.8 Flash-Next locally on a Mac.**

**Flat 4-bit body, full BF16 vision intact, and native multi-token prediction in compiled Metal. Our fastest Flash-Next build for 96 GB to 512 GB Macs.**

The original, [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), is a Mixture-of-Experts model with 125 billion parameters, of which 6 billion work on each token. It is built like Qwen 4, with a table of 51 billion parameters for word sequences (the n-gram table), a draft head of its own and a context window of 262,144 tokens.

## Which Flash-Next for which Mac

| Memory | M3, M4 or M5 |
|---|---|
| 256 GB or more | [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed) or [Optimized Quality](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality) |
| 192 GB | [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed); [Optimized Quality](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality) is a tight fit |
| 128 GB | [Bare Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed); [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed) is a tight fit |
| 96 GB | [Bare Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed), a tight fit |
| 64 GB | [Bare Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed) with MTPLX 3.2 or later, partly from the SSD, at about 40% of full speed |
| less | does not fit, MTPLX offers smaller models |

There is no pack for M1 and M2. The MTPLX app and `mtplx start` read your chip and your memory, offer what fits, and say so before the download when a pack does not.

## Start in two commands

```bash
brew install youssofal/mtplx/mtplx
mtplx start claude-code --model Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed
```

The second command downloads the pack, starts it and opens Claude Code on it. `codex`, `opencode`, `pi` and `hermes` work the same way. You need MTPLX 3.0 or later (3.2 on a 64 GB Mac) and macOS 14 or later; `pip install mtplx` works too.

- **As an app:** get MTPLX at [mtplx.com](https://mtplx.com), open it and pick **Qwen 3.8 Flash-Next Bare Speed**.
- **For any other program:** `mtplx serve --model Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed` offers the OpenAI and Anthropic APIs on `127.0.0.1:8000`.

Qwen's own sampling is the default: temperature 1.0, top-p 0.95, top-k 20.

## Speed

MacBook Pro with M5 Max and 128 GB of memory, 26 December 2026, this pack, Lossless, Mac hot, one version after the other:

| Test | MTPLX 3.1.0 | MTPLX 3.2.0 |
|---|---:|---:|
| Writing in chats of 9,000 to 64,000 tokens, tokens a second | 33 to 35 | 42 to 50 |
| First word of the next turn there, seconds | 1.3 to 1.6 | 0.8 to 0.9 |
| Longest chat that fits, tokens | 102,280 | 251,536 |

Measured with MTPLX 3.0.0, in tokens a second:

| Mac | After 4,000 tokens of code | Long coding answer without a limit | The same in S-Mode (your choice) |
|---|---:|---:|---:|
| M5 Max, 128 GB | 84.0 | 79.6 | not measured |
| M5 Ultra, 80 GPU cores, 512 GB | 128.8 | 149.3 | 155.5 |

**On a 64 GB Mac** part of the experts stays on the SSD. An M5 Max held to that memory wrote 30 to 70 tokens a second in ordinary chats and 25 to 40 after 32,000 tokens; a conversation can have about 130,000 tokens. The app calls it about 40% of full speed. No real 64 GB Mac has been measured yet.

## Quality

| Pack | In short | Download | Memory at most | Experts and attention |
|---|---|---:|---:|---|
| **Bare Speed** | this pack | 106.34 GB | 78 GiB | 4-bit, groups of 64 |
| [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed) | finer 4-bit, sensitive parts 8-bit | 115.06 GB | 87 GiB | 4-bit, groups of 32 |
| [Optimized Quality](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality) | 8-bit throughout | 169.96 GB | 136 GiB | 8-bit |

**What is rounded, and how:** All experts, the attention, the word table and the output are 4-bit in groups of 64. The routers and the index of the sparse attention are 8-bit. The draft head is rounded in the same way. What steers the model stays in 16 bits: the norms, the hyper-connections and the convolutions of the linear attention. The vision tower (333 tensors) keeps the original BF16 values. The n-gram table is 4-bit in all three packs and takes 32 GB of the download; up to 128 GB of memory it stays on the SSD.

These packs use no Hadamard rotation and no GPTQ. How far they are from the original has not been measured yet, so there is no KL figure here.

## What MTPLX does not do by default

- **Unchecked guesses.** MTPLX drafts up to three tokens ahead with the model's own draft head. Every drafted word is checked by the full model, by the exact rejection rule. A wrong draft costs a little time and is thrown away, so the answers keep the model's own odds.
- **Leaving out the pictures.** The whole vision tower is in the pack.
- **Trading exactness for speed.** That is S-Mode. It is off until you switch it on (`--s-mode`).

## Pictures, tools and coding agents

It reads screenshots, diagrams and photos, calls tools, and works with Claude Code, OpenCode, Codex, Pi and Hermes. A chat keeps what it has read: the next message reads only what is new.

## Questions

**Can my Mac run Qwen 3.8 Flash-Next?** With an M3, M4 or M5 and 128 GB of memory, yes, and with 96 GB as a tight fit. With 64 GB it runs from MTPLX 3.2 on, partly from the SSD and slower. An M1 or M2 cannot run it.

**Which of the three sizes should I take?** Take Bare Speed with 64 to 128 GB of memory. [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed) rounds less; with 128 GB it is a tight fit, from 192 GB MTPLX offers it before the other two. [Optimized Quality](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality) is for 256 GB and more.

**How long can a conversation be?** The model's window is 262,144 tokens. With Bare Speed and MTPLX 3.2 a chat of 251,536 tokens fit on a 128 GB Mac.

**Does drafting change the answers?** No. The full model decides on every word.

**Does it run in other MLX programs?** The packs are made for MTPLX. We have not tested them anywhere else.

**May I use it at work?** Yes, inside your company and in most products. Offering the model as a service, or an AI assistant for coding or office work, needs a separate license from Qwen.

## License

Qwen Community License 1.0, in [LICENSE](LICENSE). It lets you use, change and share the model. If a product of yours has more than 100 million monthly users or 20 million US dollars of monthly revenue, it has to show the model's name; read section 2 if you sell access to the model or an AI assistant for coding or office work.

Made from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next); the original model card is in this repository as `README-upstream-qwen.md`. MTPLX is an independent project. More models for your Mac: [all MTPLX packs](https://huggingface.co/Youssofal).
