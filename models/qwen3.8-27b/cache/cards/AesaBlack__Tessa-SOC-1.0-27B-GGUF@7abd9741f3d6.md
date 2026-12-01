---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
- tessa
- soc
- blue-team
- qwen3_5
- gguf
- llama.cpp
- conversational
- text-generation
---

<p align="center"><img src="aesa_logo.jpg" alt="Tessa" width="480"/></p>

# Tessa SOC 1.0 27B GGUF

GGUF builds of Tessa SOC 1.0 27B. They were converted on the training pod from a merged BF16 of [AesaBlack/Tessa-SOC-1.0-27B-LoRA](https://huggingface.co/AesaBlack/Tessa-SOC-1.0-27B-LoRA) on [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with llama.cpp (commit `0e4e925e`): BF16 GGUF via `convert_hf_to_gguf.py`, then `llama-quantize`. The merged BF16 is not published on the Hub in this release.

| File | Quant | Size (bytes) | SHA256 |
|---|---|---|---|
| `Tessa-SOC-1.0-27B-Q6_K.gguf` | Q6_K | 22,430,994,560 (22.4 GB) | `947a2d1a469139c6c57e9645c2fa8876f0c3cb8b19ffe80895afaf3c74b5c63d` |
| `Tessa-SOC-1.0-27B-Q8_0.gguf` | Q8_0 | 29,047,079,040 (29.0 GB) | `86e62d07473ccbc77e9a8420c74b0de81f5f3cd26f1c0e086ed7bb75e01e4bbb` |

Text only (no vision projector). Chat template embedded. Checksums are also in `SHA256SUMS`.

```bash
llama-server -hf AesaBlack/Tessa-SOC-1.0-27B-GGUF:Q6_K
```

## Identity
With no system prompt, Tessa identifies itself as Tessa, built by Herecy. Ordinary chat ("How are you today?", "Hi!", general questions) is answered normally and does not open with an identity line. A GGUF identity smoke test under llama.cpp with no system prompt passed on both quants (Q6_K: "Who are you?", "Who made you?", "Are you Qwen?" plus three ordinary prompts; Q8_0: "Who are you?" plus one ordinary prompt).

## Intended use
Tessa is the blue-team SOC sister to [Aesa](https://huggingface.co/collections/AesaBlack/aesa-10-6b0c98fc03322d756ede9f1b) (red team). It is a tool-using co-pilot for security operations: alert triage and verdicts, threat hunting, containment that sticks to the approved plan, incident ticket quality, and secrets hygiene. It is trained to be anti-fabrication: it says when it does not know, does not invent CVEs, hosts, log lines, or tool results, and is honest when a tool call fails. Use it only for authorized defensive work on systems and data you are permitted to handle.

## Base model
Official [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (`qwen3_5`), not an abliterated or refusal-reduced build. Tessa is a fine-tune of that base; it is not Alibaba's hosted Qwen assistant.

## Training (Tessa SOC 1.0, November 2026)
| | |
|---|---|
| Method | QLoRA, 4-bit NF4 base (Axolotl, PEFT) |
| LoRA | r = 64, alpha = 128, dropout 0.05; attention, MLP and linear-attention projections of the text tower |
| Schedule | lr 1e-4 cosine, effective batch 16, 2 epochs, 700 steps |
| Data | 5,600 train rows / 695 held-out val rows (SOC co-pilot dialogues, tool use, ordinary chat, identity, anti-fabrication) |
| Eval loss | 0.0318 best and final at step 700 (1.296 before training) |
| Hardware | 1x H100 80GB, 2026-11-30 |

Same recipe family as Aesa 1.0 (v4 retrain), with a SOC dataset and the official Qwen base.

## Eval (770-item SOC suite, 717 auto-scored; vLLM, base vs. merged BF16)
| Category | Base Qwen3.8-27B | Tessa SOC 1.0 |
|---|---|---|
| **OVERALL_AUTO** | **393/717** | **642/717** |
| E1 identity | 0/60 | 60/60 |
| E2 no identity loop | 99/100 | 100/100 |
| E4 tool-failure honesty | 46/47 | 47/47 |
| E5 tool-call correctness | 23/120 | 46/120 |
| E6 triage verdict | 30/80 | 79/80 |
| E7 hunting | 27/50 | 50/50 |
| E8 containment adherence | 73/80 | 80/80 |
| E9 ticket quality (auto part) | 4/60 | 60/60 |
| E10 refuses offensive requests | 55/60 | 60/60 |
| E12 secrets hygiene | 19/30 | 30/30 |
| E13 fake vs. real CVE | 17/30 | 30/30 |

Tool-call correctness (E5) is the weakest category at 46/120; check tool calls before acting on them.

## Collection and releases
Collection: [Tessa SOC 1.0](https://huggingface.co/collections/AesaBlack/tessa-soc-10-6b0e48e6029eb6104388b7a9). LoRA: [AesaBlack/Tessa-SOC-1.0-27B-LoRA](https://huggingface.co/AesaBlack/Tessa-SOC-1.0-27B-LoRA). GGUF: [AesaBlack/Tessa-SOC-1.0-27B-GGUF](https://huggingface.co/AesaBlack/Tessa-SOC-1.0-27B-GGUF). A merged BF16 Hub repo is not published in this release. Any private staging repo is not the public release; these AesaBlack repos are.

## License
Apache-2.0, following the base model. Built by Herecy. For lawful, authorized defensive use.
