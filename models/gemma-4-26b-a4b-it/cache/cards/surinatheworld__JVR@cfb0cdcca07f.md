---
base_model:
- google/gemma-4-26B-A4B-it
- google/gemma-4-E4B-it
language:
- ja
- en
- vi
license: apache-2.0
tags:
- gguf
- gemma4
- manga
- translation
- jvr
- jvr-7
- jvr-7-lite
- jvr-9-quality
---

# JVR — Japanese–Vietnamese & English–Vietnamese Manga Translation Models (JVR 9 Quality & JVR 7)

**Language:** **English** · [Tiếng Việt](https://huggingface.co/surinatheworld/JVR/blob/main/README.vi.md)

This repository provides **JVR 9 Quality** (local in-browser **Japanese → Vietnamese** manga translation) alongside **JVR 7** and **JVR 7 Lite** (**Japanese → Vietnamese** and **English → Vietnamese** manga/comic translation locally in the browser on [Lilyzono](https://lilyzono.pages.dev/) or offline via `llama.cpp` at [lilyzono-rs/JVR](https://github.com/lilyzono-rs/JVR)).

## JVR 9 Quality (New · Japanese → Vietnamese)

- **Web Quick Start**: [Lilyzono](https://lilyzono.pages.dev/) → **Translation** *(Bản dịch)* → **JVR** → **JVR 9 Quality** → **Install JVR** *(Cài đặt JVR)*.
- **Local Execution**: Runs Japanese manga text OCR before translating into Vietnamese directly in the browser; first download is **6.72 GB**, with **≥ 12 GB RAM** recommended.
- **Architecture & Profile**: Uses Google's quantized **Gemma 4 12B IT QAT** weights (GGUF from Unsloth) with a custom translation prompt and a **768-token** reasoning profile (**not a new fine-tune**), supporting glossary terms, pronoun guidance, and numbered output.
- **Files & Links**:
  - Release folder: [`jvr9-quality/`](https://huggingface.co/surinatheworld/JVR/tree/main/jvr9-quality) (contains [`profile.json`](https://huggingface.co/surinatheworld/JVR/blob/main/jvr9-quality/profile.json), checksums [`SHA256SUMS`](jvr9-quality/SHA256SUMS), [`shards.json`](jvr9-quality/shards.json), and 4 split `.gguf` parts).
  - Single-file upstream weight used directly by Lilyzono: [Upstream GGUF 6.72 GB](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/resolve/980b060c40a8539ac159e0501a3e0f66a6365af3/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf).
- **Reference Evaluation**: Scored **7.75 / 10** on **40 Japanese manga bubbles** in blind AI-judged evaluation using local `llama.cpp`; this is not a human evaluation or a direct in-browser measurement.

## JVR 7 & JVR 7 Lite (Japanese → Vietnamese, English → Vietnamese)

For **JVR 7**, both variants live in the root directory of this repository — the browser runtime, `download_model.py`, or `llama.cpp` downloads only the **single `.gguf` file** you select:

| Version | GGUF File | Size | Recommended RAM | 160-Bubble Score *(JA→VI)* | Best For |
| --- | --- | ---: | ---: | ---: | --- |
| **JVR 7 Lite** | [`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`](gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf) | **~4.2 GB** (`3.93 GiB`) | ≥ 8 GB | 6.06 / 10 | Lilyzono Web, laptops & mainstream PCs |
| **JVR 7** | [`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`](gemma-4-26B-A4B-it-UD-Q4_K_M.gguf) | **~15.8 GB** (`15.78 GiB`) | ≥ 24 GB | **8.25 / 10** *(8.75 unseen)* | High-memory machines prioritizing peak quality |

## Quick Start (JVR 7)

- **Web App ([Lilyzono](https://lilyzono.pages.dev/))**: select the **JVR** tab → pick **JVR 7 Lite (~4.2 GB)** or **JVR 7 (~15.8 GB)** → click **Install JVR** / **Translate**.
- **Source Code & Offline CLI/Desktop (`llama.cpp`)**: see [lilyzono-rs/JVR](https://github.com/lilyzono-rs/JVR), install `llama-server` with `gemma4` support, and run `python jvr7/download_model.py --lite` (**JVR 7 Lite ~4.2 GB**) or `python jvr7/download_model.py` (**JVR 7 ~15.8 GB**).
- **Web JSON-schema mode (JVR 7)**: runs with `enable_thinking: false` (`g4_fast`, ~7.41/10 on 26B and ~6.06/10 on E4B QAT across 160 JA→VI bubbles); the `8.25/10` (`8.75/10` on the 40-bubble unseen split) score is measured in offline bounded-thinking mode (`g4_think768`).

## Provenance & License

- All GGUFs are unmodified quantized upstream weights from Google ([`gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), [`gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it), Gemma 4 12B IT QAT) and Unsloth ([`26B GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`E4B QAT GGUF`](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF), [`12B QAT GGUF`](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF)), not custom fine-tuned LoRA weights.
- For JVR 7, scores come from blind AI judge evaluations on 160 Japanese → Vietnamese bubbles; English → Vietnamese is offline smoke-tested and has not been benchmarked at the same scale.
- The root model card declares **Apache-2.0** (the unmodified GGUF embedded metadata keeps the legacy `gemma` field); see [LICENSE-JVR-7.txt](LICENSE-JVR-7.txt), [PROVENANCE.json](PROVENANCE.json), [SHA256SUMS.txt](SHA256SUMS.txt), and [`jvr9-quality/`](https://huggingface.co/surinatheworld/JVR/tree/main/jvr9-quality) ([LICENSE.txt](jvr9-quality/LICENSE.txt)).
