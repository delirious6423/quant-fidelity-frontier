---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
language:
- en
- fr
pipeline_tag: text-generation
tags:
- eclipse
- moonpack
- open-weight
- on-device
- beta
---

# 🌒 Eclipse V1 beta

**A giant AI, on a small computer.** By REDMOON Studio 🇫🇷

Eclipse V1 beta is based on [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and built on **Moonpack + Sunshine**, our own technologies (Sunshine is coming next). It is made to run on an ordinary computer.

- **177B parameters on a Mac with 8 GB of memory**
- **Nearly 6 times smaller:** 64.5 GB instead of 354 GB
- **Science pack included:** it brings Eclipse closer to the original, most of all in science. Eclipse turns it on by itself for science questions
- **Private:** once installed, it works offline and your conversations stay on your computer

![Eclipse beta: 64.5 GB instead of 354 GB, within one point of Qwen3.8-Flash-Next on four benchmarks](eclipse-benchmarks.png)

> **This is a beta.** It is slow on small computers, handles text only, and its menus are in French for now. You can talk to it in English.

## Install

One command installs everything: the model, the science pack and the program. The download is about 65 GB, and you need **70 GB of free disk space**. If it stops, run the same command again: it continues where it left off.

**Mac and Linux**, in the Terminal:

```bash
curl -fsSL https://huggingface.co/REDMOONSTUDIO/Eclipse-V1-beta/resolve/main/install.sh | sh
```

**Windows**, in PowerShell:

```powershell
irm https://huggingface.co/REDMOONSTUDIO/Eclipse-V1-beta/resolve/main/install.ps1 | iex
```

Everything goes into one folder named `Eclipse`, in your home folder. To uninstall, delete that folder.

## Will it run on my computer?

| | Recommended | Status |
|---|---|---|
| **Mac** | Apple chip (M1 or newer), 8 GB of memory, macOS 14 or newer | Tested on one Mac: M1, 8 GB, macOS 27 |
| **Windows PC** | NVIDIA card with 8 GB, 16 GB of memory, fast SSD | Tested with a 16 GB NVIDIA T4 and 34 GB of memory, not yet on a 16 GB PC |
| **Linux PC** | Same as Windows | Tested with 16 GB NVIDIA cards (T4, RTX A4000) |
| **AMD or Intel graphics** | | Should work, **not tested yet** |
| **No graphics card** | Processor from 2013 or newer (AVX2) | Works, but slow |

**A fast internal SSD matters a lot**, because the model is read from the disk while it writes. Close heavy apps such as your web browser on an 8 GB Mac.

### Measured speed

| Computer | Words per second (approx.) |
|---|---|
| Mac M1, 8 GB | 2.7 to 3 (about 2.5 on science questions) |
| Windows, NVIDIA T4, 34 GB of memory | 3.6 to 6.6 |
| Linux, RTX A4000, fast SSD, everything re-read from disk | 2.6 to 3.6 |
| Linux, RTX A4000, fast SSD, plenty of free memory | 8.9 to 10.2 |
| Linux, NVIDIA T4, slow disk | 0.8 to 1.4 |
| Windows, processor only | 1.1 |

"Words" are tokens here: a long word can count as several.

## How to use it

Type your question and press Enter. A few useful commands:

| Command | What it does |
|---|---|
| `/direct` | Answers right away (default, fastest) |
| `/reflechir` | Thinks a little before answering |
| `/max` | Thinks for a long time, 20 minutes or more on a small computer |
| `/nouveau` | Starts a new conversation |
| `/prive` | Stops saving this conversation and deletes its file |
| `/quitter` | Closes the program |
| `Ctrl + C` | Stops the current answer |

Conversations are saved only on your computer, in `Eclipse/conversations`.

## Results

Same questions and same settings for both models. GPQA was measured with the science pack, the three others without it. Scores are % correct, differences are in points with a 95% margin of error.

| Benchmark | Original | Eclipse beta | Difference |
|---|---|---|---|
| GPQA Diamond (198 questions) ¹ | 90.9 | 91.4 | +0.5 ± 2.2 |
| GSM8K, with thinking (1,319) | 97.9 | 97.3 | −0.6 ± 0.6 |
| HumanEval (164) | 97.0 | 97.0 | 0.0 ± 2.4 |
| IFBench (300) | 80.3 | 79.7 | −0.7 ± 3.8 |

¹ Measured with up to 131,072 tokens of thinking. With a limit of 32,768 tokens, the original scored 82.3 and Eclipse 77.3: Eclipse thinks longer (about 22% more tokens on average), so more of its answers were cut off. The app itself uses much shorter limits (see below).

**How to read this:** no score shows that Eclipse is better than the original. These tests are small, each was run once, and they were run by us on rented servers, not on a laptop. More benchmarks are coming after the beta.

## How we count

- **177B parameters:** 125.7 billion for the model itself, plus 51.2 billion for its word table (n-gram embedding).
- **354 GB:** only the parts of the original that Eclipse keeps. The full original download is 360 GB.
- **64.5 GB:** everything in Eclipse, science pack included. Without the pack, it is 58.6 GB.

## Limits

- **Slow** on small computers. An answer with `/max` can take 20 minutes or more.
- **Text only.** The original model also reads images, this beta does not.
- **Shorter thinking than in our tests:** the app stops an answer at 3,500 tokens and a conversation at 8,192. Very hard questions may be cut off.
- **It can be wrong.** Check important facts, and do not rely on it for medical, legal or financial decisions.
- Some small mistakes appear that the original does not make, for example on spelling details in French.
- Eclipse runs with its own program. It does not work with Transformers, Ollama or LM Studio.

## What is open, what is not

Eclipse is **open weight, not open source**: you can download and run the model for free, but the source code of Moonpack and of the Eclipse program is not published.

## What comes next

- 🌕 **Moonpack** makes a giant AI small enough for your computer. It is in this beta.
- ☀️ **Sunshine** will train it to go further. It is **not** in this beta. It is planned for the full version.
- 🌑 **Eclipse V2 beta**, based on DeepSeek V4.1, is planned.

## License and credits

- The model comes from **Qwen3.8-Flash-Next, by Qwen**. Its weights were **modified** (compressed) by REDMOON Studio. This is not an official Qwen release, and Qwen does not endorse it.
- The model is under the [Qwen Community License 1.0](LICENSE). Offering it as an online AI service or as a commercial AI work assistant requires a separate license from Qwen. Read the license before any commercial use.
- The program is built on MoEShift, llama.cpp and ggml (MIT). All notices are in [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt).
