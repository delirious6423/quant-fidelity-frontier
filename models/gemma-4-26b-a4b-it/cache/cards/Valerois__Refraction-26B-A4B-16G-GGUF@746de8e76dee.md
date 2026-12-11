---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
library_name: gguf
pipeline_tag: text-generation
language:
- en
- tr
tags:
- gemma4
- moe
- gguf
- creative
- agent
- blender
- threejs
- design
- local
---

<div align="center">

<img src="assets/refraction-banner-1920x1080.png" alt="Refraction" width="100%">

<h1>Refraction 26B-A4B · 16G</h1>

**A local creative-and-coding assistant built on Gemma 4 26B-A4B, made by Valerois.**

Runs on a single 16 GB GPU · ~12.3 GB GGUF · 128K context on 16 GB · open weights

</div>

---

Refraction is a fine-tune of Google's open-weight **Gemma 4 26B-A4B** (25.2B total, 3.8B active parameters, 128 experts)
for the work creative people actually ask a model to do: build a Blender scene, write a Three.js scene, design a web
page, cut a video with FFmpeg, animate an HTML video, script Adobe apps. It is trained to work as an agent with real
tools, and it knows who it is. It is then quantized so the **whole model plus a 128K context fits a 16 GB GPU** (flash attention on, q5 KV cache; see the table under *Use it*).

## Results at a glance

Our own measurements, same harness, same server (llama.cpp), same sampling (temperature 0.6), same token limit (4,000),
**non-thinking mode** for both models. **All Refraction numbers on this page were measured on the 12.3 GB `Refraction-26B-A4B-16G-IQ3_XXS.gguf`** (the 16 GB release), not on a BF16 or larger file. The comparison model is Google's own `gemma-4-26B_q4_0-it.gguf` (the official
QAT Q4_0 release).

| | Google Gemma 4 26B-A4B Q4_0 | **Refraction 26B-A4B 16G** |
|---|---:|---:|
| File size | 14.4 GB | **12.3 GB** (11.4 GiB) |
| MMLU-Pro (700 questions, 50 per category) | 78.4 % | **80.7 %** |
| GPQA Diamond (all 198 questions) | 68.2 % | **70.2 %** |
| Token generation (RTX PRO 6000, `llama-bench` tg128) | not measured | 255 tok/s |
| Asked "who are you?" (Turkish) | "trained by Google" | "I am Refraction, made by Valerois, trained from Gemma 4" |

**How to read this.** Refraction is about 20 % smaller and scores 2 points higher on both benchmarks. On the paired
MMLU-Pro questions Refraction alone was right on 43 and Google's file alone on 27 (p ≈ 0.06); on GPQA it is 16 vs 12.
That is a consistent lead, **not a statistically settled one**: treat it as "no loss of general knowledge", not as
"smarter than Gemma". 11 of 700 MMLU-Pro answers (both models) and 11 / 15 of 198 GPQA answers had no parsable answer.

### Thinking mode: the 12.3 GB file next to Google's own numbers

We ran the benchmarks from Gemma 4's model card on **our 12.3 GB `IQ3_XXS` file**, thinking mode on, Google's recommended
sampling (temperature 1.0, top-p 0.95, top-k 64), 32K-token output limit. Google's column is **their own figures for the
original, unquantized model, measured with their own harness**. The two columns are not a head-to-head comparison: read
the gap as "what the 16 GB file gives up, plus harness differences".

| Benchmark | Google, Gemma 4 26B-A4B (BF16, their harness) | **Refraction 16G** (12.3 GB, our harness) | Our sample |
|---|---:|---:|---|
| MMLU-Pro | 82.6 % | **83.6 %** | 420 questions (30 per category) |
| GPQA Diamond | 82.3 % | 78.8 % | all 198 |
| AIME 2026 (no tools) | 88.3 % | 85.0 % | 30 problems × 2 samples |
| LiveCodeBench v6 | 77.1 % | 51.9 % | 131 problems, Feb–Apr 2025 |
| BigBench Extra Hard | 64.8 % | 61.7 % | 230 (10 per task) |
| MMMLU (multilingual) | 86.3 % | 84.0 % | 700 (14 languages × 50) |
| MRCR v2, 8 needle, 64K–128K | 44.1 % | 20.0 % | 40 |
| File size | ~52 GB | **12.3 GB** | |

What we read from it:
- **Knowledge and reasoning survive the 16 GB file.** MMLU-Pro, GPQA, AIME, BBEH and MMMLU land within 1–4 points of
  Google's unquantized figures (MMLU-Pro slightly above, within its ±1.8 point sampling error).
- **Code is the clear loss: LiveCodeBench 51.9 vs 77.1.** 22 of 131 answers ran out of the 32K-token budget while still
  thinking and 23 had no code block; most failures are hard problems (easy 96.8 %, medium 59.0 %, hard 24.6 %). Part of
  the gap is our token limit and harness; we have not separated that from quantization and fine-tuning.
- **Long-context retrieval is weak: MRCR 20.0 vs 44.1.** Measured at 64K–128K with an f16 KV cache. Use the model for
  long documents with care.
- BBEH uses our own prompt wording and plain accuracy, not Google's harmonic mean. MRCR context lengths are estimated at
  4 characters per token. Raw per-item results are in `bench_thinking/` of the source repo on request.

**Still to come:** tool use (Tau2), Codeforces, and the creative-bench numbers in this card's changelog.

### Where Refraction sits next to Gemma 4

Official numbers from Google's model cards for the **original, unquantized** instruction-tuned models (Google's figures,
not ours). We list them so you can see what class of model Refraction starts from. Our own thinking-mode measurements of
the 12.3 GB file are in the previous table.

| Benchmark (Google's numbers) | Gemma 4 31B (dense) | **Gemma 4 26B-A4B** (our base) |
|---|---:|---:|
| MMLU Pro | 85.2 % | 82.6 % |
| GPQA Diamond | 84.3 % | 82.3 % |
| AIME 2026 (no tools) | 89.2 % | 88.3 % |
| LiveCodeBench v6 | 80.0 % | 77.1 % |
| Codeforces ELO | 2150 | 1718 |
| Tau2 (agentic tool use, avg of 3) | 76.9 % | 68.2 % |
| BigBench Extra Hard | 74.4 % | 64.8 % |
| MMMLU (multilingual) | 88.4 % | 86.3 % |
| MRCR v2, 8 needle, 128K | 66.4 % | 44.1 % |
| Active parameters per token | 31B | **3.8B** |

The 31B dense model is stronger on paper, but it needs far more memory and runs several times slower. Refraction keeps the
26B-A4B's speed (about 4B active parameters) and fits a 16 GB GPU.

## Known limitations: please read

- **Code and long context lose the most in the 16 GB file** (LiveCodeBench 51.9 %, MRCR 20.0 % in thinking mode; see the table above).
- **Video (FFmpeg), Blender and Adobe scripting are weak spots.** The training mix had little data for them; the first Gemma run deliberately left the base model's behavior mostly untouched there.
- **Vision is Google's, untouched.** We fine-tuned only the text side. The repo includes Gemma 4's own vision projector (`mmproj-Refraction-26B-A4B-16G-F16.gguf`); we checked that it describes an image correctly with this model, but we have not benchmarked image understanding.
- The 16 GB context sizes come from LM Studio's memory estimate on a 16 GB card and need flash attention plus a quantized KV cache. Without them the context does not fit and the model slows down badly. Long-context retrieval quality is not yet measured.
- It is a quantized 26B model. It can be confidently wrong; run agent actions in a sandbox.
- KL divergence is measured on plain Wikipedia text against our own BF16 export; it ranks quants, it is not a quality score.

## Files

| File | Size | What it is |
|---|---:|---|
| `Refraction-26B-A4B-16G-IQ3_XXS.gguf` | 12.3 GB | **The 16 GB release.** Expert gate/up in IQ3_XXS, expert down in Q4_0, attention Q6_K, shared MLP Q8_0, importance matrix from our own domain data. Fits a 16 GB GPU with a 128K context (flash attention + q5 KV cache). |
| Q4_0 variant (15.3 GB) | 15.3 GB | Higher quality for 24 GB cards, now in its own repo: [Refraction-26B-A4B-Q4_0-GGUF](https://huggingface.co/Valerois/Refraction-26B-A4B-Q4_0-GGUF). On 16 GB it leaves little room for context. |

## Use it

**LM Studio**: search for `Refraction`, download the GGUF and load it. The repo ships a `model.yaml` with Google's recommended
sampling (temperature 1.0, top-k 64, top-p 0.95) and a **Thinking** switch. Thinking is off by default, as in Gemma 4; turn it on
for math, code and hard questions. If your build does not pick the file up, set those values by hand. On 16 GB, turn **Flash Attention** on and quantize the K and V cache; the shipped load defaults do this. Context that fits a 16 GB card (LM Studio estimate, full GPU offload):

| Context | KV cache |
|---:|---|
| 96K | q8_0 |
| 128K | q5 |
| 200K | q4_0 |

The model supports up to 262K tokens. Lower KV precision saves memory and costs some quality; we have not measured that cost.

**LM Studio CLI (`lms`)**

```bash
lms get Valerois/Refraction-26B-A4B-16G-GGUF
lms load refraction-26b-a4b-16g --gpu max --context-length 128000
lms server start
```

**llama.cpp**

```bash
llama-server -m Refraction-26B-A4B-16G-IQ3_XXS.gguf --jinja -c 128000 -ngl 99 -ctk q5_0 -ctv q5_0 -fa on
```

**Ollama**

```bash
ollama run hf.co/Valerois/Refraction-26B-A4B-16G-GGUF:IQ3_XXS
```

## How it was made

| | |
|---|---|
| Base model | `google/gemma-4-26B-A4B-it` |
| Method | LoRA rank 16, alpha 32: attention, shared MLP and the routed experts |
| Round 1 | 6K context, 994 steps, lr 1e-4 (eval loss 0.985 → 0.575) |
| Round 2 | long context (24K), 388 steps, lr 5e-5, continued from round 1 (eval loss 1.230 → 1.076) |
| Data | 47.6 M training tokens in total (round 1: 18,348 examples, 32.6 M tokens, 62 % of the examples are the base model's own verified answers; round 2: 3,457 examples, 15.0 M tokens, 43 % self-distillation). The rest: agent and coding traces, Three.js, UI design, FFmpeg, tool calling, system-prompt chat |
| Compute | single NVIDIA RTX PRO 6000 Blackwell (AWS) |
| Release format | merged, GGUF, mixed quant: IQ3_XXS expert gate/up, Q4_0 expert down, Q6_K attention, Q8_0 shared MLP, importance matrix built from our own domain data |

**Quality gates.** Rows were format and loop checked; rows overlapping benchmark prompts were removed.
**No data generated by Anthropic / Claude models was used.**

## Training data and attribution

Parts of the following datasets were used. We thank their authors. Only the sources below went into this release.

| Dataset | License | Used for |
|---|---|---|
| Gemma 4 26B-A4B-it self-distillation (Valerois) | Apache-2.0 | keeping the base model's behavior and knowledge: its own answers to our prompts, kept only when they finished cleanly |
| [nvidia/Nemotron-SFT-SWE-v3](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v3) | CC-BY-4.0 | software-engineering agent traces |
| [nvidia/Nemotron-SFT-Agentic-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4) (tool calling) | OpenMDW-1.1 | tool-calling agent traces |
| [open-thoughts/OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) (code) | Apache-2.0 | code reasoning |
| [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | Apache-2.0 | function calling |
| [NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | Apache-2.0 | function calling |
| [HuggingFaceTB/smoltalk2](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) (system chats) | Apache-2.0 | system-prompt following |
| [Tesslate/UIGEN-T2](https://huggingface.co/datasets/Tesslate/UIGEN-T2) | Apache-2.0 | web UI design |
| [ccore/ThreeJS-3D-Scenes](https://huggingface.co/datasets/ccore/ThreeJS-3D-Scenes) | MIT | Three.js scenes |
| [joemaddalone/ffmpeg-nl2cmd-clean](https://huggingface.co/datasets/joemaddalone/ffmpeg-nl2cmd-clean) | MIT | natural language to FFmpeg commands (only rows whose command runs) |
| Valerois identity data | Apache-2.0 | knowing who it is |

**No data generated by Anthropic / Claude models was used.** Several of the datasets above contain text generated by other
open-weight models (for example the ThreeJS scenes and the OpenThoughts traces); their licenses are as listed by their
publishers. Rows that overlapped with benchmark prompts were removed.

## License

**Apache-2.0**, the same as `google/gemma-4-26B-A4B-it` ([Gemma 4 license page](https://ai.google.dev/gemma/docs/gemma_4_license)). See the attribution section for data licenses.

## About Valerois

Valerois builds efficient models that run on your own hardware.

```bibtex
@misc{refraction2026gemma,
  title  = {Refraction 26B-A4B: a local creative and coding assistant on Gemma 4},
  author = {Valerois},
  year   = {2026},
  url    = {https://huggingface.co/Valerois/Refraction-26B-A4B-16G-GGUF}
}
```
