---
pipeline_tag: text-generation
base_model:
- google/gemma-4-26B-A4B-it
license: apache-2.0
license_name: apache-license-2.0 
license_link: https://ai.google.dev/gemma/apache_2
library_name: Model Optimizer
tags:
- vocabulary-trimming
- english
- nepali
- romanized-nepali
- code
- emoji
- trimmed-vocab
- nvidia
- ModelOpt
- quantized
- NVFP4
- gemma4
- gemma4-26b-A4B-it
datasets:
- lbourdois/fineweb-2-trimming
- codeparrot/codeparrot-clean
- ise-uiuc/Magicoder-OSS-Instruct-75K
- m-a-p/CodeFeedback-Filtered-Instruction
- nvidia/OpenCodeReasoning
- meta-math/MetaMathQA
- open-r1/OpenR1-Math-220k
language:
- en
- ne
---

# luluw/Gemma-4-26B-A4B-NVFP4-en-ne-latin_ne-80k-trim

<div align="center">
  <img src=https://ai.google.dev/gemma/images/gemma4_banner.png>
</div>


<p align="center">
    <a href="https://huggingface.co/collections/google/gemma-4" target="_blank">Hugging Face</a> |
    <a href="https://github.com/google-gemma" target="_blank">GitHub</a> |
    <a href="https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/" target="_blank">Launch Blog</a> |
    <a href="https://ai.google.dev/gemma/docs/core" target="_blank">Documentation</a> |
    <a href="https://arxiv.org/abs/2607.02770" target="_blank">Technical Report</a>
    <br>
    <b>License</b>: <a href="https://ai.google.dev/gemma/docs/gemma_4_license" target="_blank">Apache 2.0</a> | <b>Authors</b>: <a href="https://deepmind.google/models/gemma/" target="_blank">Google DeepMind</a>
</p>

> This is [`nvidia/Gemma-4-26B-A4B-NVFP4`](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4) with its **vocabulary trimmed from 262,144 to 81,920 tokens**. The original model card follows unchanged below, apart from the vocabulary row in the architecture table.

| | Original | Trimmed |
|---|---|---|
| Vocabulary size | 262,144 | **81,920** |
| Tied embedding / output head | `[262144, 2816]` | `[81,920, 2816]` |
| Parameters removed | - | 507,510,784 |
| Checkpoint size | 18.78 GB | **17.77 GB** |
| NVFP4 experts, scales, router, attention, vision tower | - | bit-for-bit identical |
| Quantization config (`hf_quant_config.json`) | NVFP4 | unchanged |
| Embedding rows | trained | **copied**, no retraining |
| Tokenizer | SentencePiece-style BPE, byte fallback | pruned vocab + merges, byte fallback kept, no `<unk>` |
| Special / chat / thinking / tool-call / image / audio tokens | all | all kept, ids remapped in `config.json` and `generation_config.json` |
| Chat template | - | unchanged |

| Language / content | Status |
|---|---|
| English | kept |
| Nepali (Devanagari) | kept |
| Romanized Nepali (Latin script) | kept |
| Source code (Python, JS/TS, C/C++, Java, Go, Rust, shell, SQL, HTML/CSS, JSON/YAML/Markdown ...) | kept |
| Math / LaTeX, ASCII operators, Greek, math / arrow / box-drawing symbols | kept |
| Emoji (1,691 tokens incl. ZWJ, skin-tone, flag, keycap, tag pieces) | all kept |
| CJK, Cyrillic, Arabic, other Indic scripts, Thai, Hebrew, accents beyond Latin-1 ... | dropped (still encodable via byte fallback, but many more tokens) |

## Token selection
Forced: special tokens, ids named in the configs, 256 byte tokens, short ASCII, whitespace and operator runs, a code / SQL / shell / LaTeX keyword seed list, all emoji, and every token seen in chat-template renders. The rest was filled by weighted frequency (merge-closed), through a script gate that only allows ASCII, Latin-1, Greek, Devanagari, punctuation, math / symbols and emoji.

| Source | Weight | Origin |
|---|---|---|
| `eng` | 0.25 | lbourdois/fineweb-2-trimming |
| `nep` | 0.2 | lbourdois/fineweb-2-trimming |
| `nep_all` | 0.15 | archive |
| `code_py` | 0.1 | codeparrot/codeparrot-clean |
| `code_multi` | 0.1 | ise-uiuc/Magicoder-OSS-Instruct-75K |
| `code_instr` | 0.05 | m-a-p/CodeFeedback-Filtered-Instruction |
| `code_reason` | 0.1 | nvidia/OpenCodeReasoning |
| `code_stack` | 0.05 | data/markdown |
| `code_local` | 0.07 | local |
| `math_meta` | 0.04 | meta-math/MetaMathQA |
| `math_r1` | 0.06 | open-r1/OpenR1-Math-220k |
| `chat` | 0.05 | chat-template renders (generated) |

### Share of real token occurrences kept as-is
| Source | Occurrences kept | Unique tokens kept |
|---|---|---|
| English (FineWeb) | 98.17% | 58,612 / 93,203 |
| Nepali, Devanagari (FineWeb-2) | 99.47% | 24,832 / 37,088 |
| Nepali, custom archive (all splits) | 99.57% | 38,889 / 45,335 |
| Python | 99.44% | 43,381 / 57,794 |
| Multi-language code | 99.48% | 33,728 / 41,444 |
| Code instructions | 99.76% | 23,545 / 26,663 |
| Code reasoning | 99.94% | 13,378 / 14,244 |
| Shell / JSON / YAML / Markdown | 93.54% | 35,579 / 58,460 |
| Local code files | 99.64% | 29,496 / 33,748 |
| Math (MetaMath) | 99.81% | 12,489 / 13,573 |
| Math (OpenR1) | 99.76% | 11,291 / 12,730 |
| Chat-template renders | 100.00% | 228 / 228 |

### Tokens per 1,000 characters, original vs trimmed (held-out text; target ratio < 1.15)
| Source | Original | Trimmed | Ratio |
|---|---|---|---|
| English | 229.5 | 236.4 | 1.030 |
| Nepali (FineWeb-2) | 344.6 | 344.8 | 1.001 |
| Nepali (custom archive) | 291.9 | 294.3 | 1.008 |
| Python | 291.4 | 296.3 | 1.017 |
| Multi-language code | 246.4 | 250.1 | 1.015 |
| Code instructions | 256.5 | 259.0 | 1.010 |
| Code reasoning | 265.6 | 267.3 | 1.006 |
| Shell / JSON / YAML / Markdown | 308.4 | 384.0 | 1.245 |
| Local code files | 309.3 | 312.0 | 1.009 |
| Math (MetaMath) | 334.2 | 338.6 | 1.013 |
| Math (OpenR1) | 363.2 | 366.7 | 1.010 |
| Chat-template renders | 257.0 | 257.4 | 1.001 |

| Check | Result |
|---|---|
| Added / special tokens preserved | 24 / 24 |
| Chat-template rendering identical to original | 129 / 129 |
| Decode round trip on held-out text | identical on every source |
| Sources under the 1.15 fertility limit | all except shell / JSON / YAML / Markdown (non-English comments dropped on purpose) |
| Same split as original when all tokens survive | not always (about 1% more tokens, no text lost) |

## Usage
Same as the base model (NVIDIA Blackwell GPU, vLLM, TP=1):
```
vllm serve luluw/Gemma-4-26B-A4B-NVFP4-en-ne-latin_ne-80k-trimmed \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --enable-auto-tool-choice \
  --trust-remote-code
```

## Caveats
- Languages other than English / Nepali tokenize into raw bytes (many tokens per character) and answer worse. Image and audio markers survive, but non-English OCR-style output is costly.
- Draft / speculative-decoding checkpoints built for the original vocab are **not** compatible.
- Serving stacks that hard-code token ids (EOS ids 1, 106, 50 in the base model) must use the remapped ids from `config.json` / `generation_config.json` (done here).
- No retraining or quality benchmark was run on the trimmed model; a short fine-tune on English / Nepali / code data can recover small losses.

---

# Original model card (nvidia/Gemma-4-26B-A4B-NVFP4)

# Model Overview

## Description:
Gemma 4 26B IT is an open multimodal model built by Google DeepMind that handles text and image inputs, can process video as sequences of frames, and generates text output. It is designed to deliver frontier-level performance for reasoning, agentic workflows, coding, and multimodal understanding on consumer GPUs and workstations, with a 256K-token context window and support for over 140 languages. The model uses a hybrid attention mechanism that interleaves local sliding-window and full global attention, with unified Keys and Values in global layers and Proportional RoPE (p-RoPE) to support long-context performance. The NVIDIA Gemma 4 26B IT NVFP4 model is quantized with [NVIDIA Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer).

This model is ready for commercial/non-commercial use.  <br> 

# Third-Party Community Consideration
This model is not owned or developed by NVIDIA. This model has been developed and built to a third-party's requirements for this application and use case; see link to Non-NVIDIA [Gemma 4 26B IT Model Card](https://huggingface.co/google/gemma-4-26B-A4B-it)

## License and Terms of Use:
[Apache License 2.0  |  Gemma  |  Google AI for Developers](https://ai.google.dev/gemma/apache_2)

## Deployment Geography:
Global

## Use Case:
**Use Case:** Designed for text generation, chatbots and conversational AI, text summarization, image data extraction, reasoning, coding, multimodal understanding, function calling, and research or educational use.

## Release Date:
Hugging Face [04/30/2026] via https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4

## Model Architecture:
| Property | 26B A4B MoE |
| :---- | :---- |
| **Architecture Type:**| Transformers |
| **Total Parameters** | 25.2B |
| **Active Parameters** | 3.8B |
| **Layers** | 30 |
| **Sliding Window** | 1024 tokens |
| **Context Length** | 256K tokens |
| **Vocabulary Size** | 81,920 (trimmed from 262K, see below) |
| **Expert Count** | 8 active / 128 total and 1 shared |
| **Supported Modalities** | Text, Image |
| **Vision Encoder Parameters** | *~550M* |

The "A" in 26B A4B stands for "active parameters" in contrast to the total number of parameters the model contains. 


## Input:
**Input Type(s):** Processes Text, Image with variable aspect ratio and resolution support (all models), Video, and Audio (featured natively on the E2B and E4B models). <br>
**Input Format(s):** String, Red, Green, Blue (RGB), Video (MP4/WebM) <br>
**Input Parameters:** One-Dimensional (1D), Two-Dimensional (2D), Three-Dimensional (3D)<br>
**Other Properties Related to Input:** Supports variable image aspect ratios and resolutions, configurable visual token budgets of 70, 140, 280, 560, and 1120, and video inputs up to 60 seconds at one frame per second. <br>
**Input Context Length (ISL):** 256K


## Output:
**Output Type(s):** Text <br>
**Output Format:** String <br>
**Output Parameters:** 1D (One Dimensional): Sequences <br>
**Other Properties Related to Output:** Generates text responses for chat, reasoning, coding, multimodal understanding, and function-calling workflows. When thinking is enabled, model outputs reasoning tokens as well.

__Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions.__

## Software Integration:
**Supported Runtime Engine(s):** <br>
* vLLM <br>

**Supported Hardware Microarchitecture Compatibility:** <br>
NVIDIA Blackwell <br>

**Preferred Operating System(s):** <br>
* Linux <br>

## Model Version(s):
The model version is v1.0 which NVFP4 quantized with nvidia-modelopt **v0.43.0**  <br>

## Training, Testing, and Evaluation Datasets:

We calibrated the model using the dataset noted below, and performed evaluation using the benchmarks noted under Evaluation Datasets.
We did not perform training or testing for this Model Optimizer release. The methods noted under Training and Testing Datasets below represent the data collection and labeling methods used by the third-party to train and test the underlying Gemma 4 26B IT model.<br>

## Calibration Dataset:
**Link:** [cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail), [Nemotron-Post-Training-Dataset-v2](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2)  
**Data Collection Method by dataset:** Automated.  
**Labeling Method by dataset:** Automated.  
**Properties:** The `cnn_dailymail` dataset contains English-language news articles and summaries. `Nemotron-Post-Training-Dataset-v2` is a post-training dataset curated by NVIDIA containing multi-turn conversations across diverse topics.

**Training Dataset**
**Data Modality:** Text, Image, Audio, Other (Code)<br>
**Training Data Collection:** Automated<br>
**Training Labeling:** Undisclosed<br>
**Training Properties:** Large-scale multimodal pre-training data spanning web documents, code, images, and audio, with a cutoff date of January 2025 and coverage in over 140 languages. Data was filtered for CSAM, sensitive data, quality, and safety.<br>

**Testing Dataset**
**Testing Data Collection:** Undisclosed<br>
**Testing Labeling:** Undisclosed<br>
**Testing Properties:** Undisclosed<br>

## Evaluation Dataset:
**Data Collection Method by dataset:** Hybrid: Human, Automated <br>
**Labeling Method by dataset: Hybrid:** Human, Automated <br>
**Properties:** We evaluated the model on text-based reasoning and coding benchmarks: MMLU Pro is a multi-task language understanding benchmark with challenging multiple-choice questions across diverse academic domains; LiveCodeBench V6 contains competitive programming problems; SciCode evaluates scientific coding capabilities; IFEval is a benchmark that tests whether language models can follow explicit, verifiable formatting and structural constraints layered on top of content generation prompts; GPQA Diamond contains 448 graduate-level multiple-choice questions written by domain experts in biology, physics, and chemistry; AIME 2025 contains problems from the American Invitational Mathematics Examination; IFBench is a benchmark for evaluating instruction-following capabilities across diverse and structured task constraints.


## Inference:
**Engine:** vLLM <br>
**Test Hardware:** B200 <br>

## Post Training Quantization
This model was obtained by quantizing the weights and activations of Gemma-4-26B-IT-NVFP4 to NVFP4 data type (using the nvfp4_experts_only recipe), ready for inference with vLLM.  

## Usage

Currently for this model, vllm works with TP=1 only, it does support EP,there is an open issue in [vLLM](https://github.com/vllm-project/vllm/issues/39595) and [Flashinfer](https://github.com/flashinfer-ai/flashinfer/issues/3206). 
Additionally, the current MoE backend is either VLLM_CUTLASS or Marlin, to use the Flashinfer-TRTLLM there is an [open PR](https://github.com/vllm-project/vllm/pull/41050) in vLLM.

To serve this checkpoint with [vLLM](https://hub.docker.com/layers/vllm/vllm-openai/v0.20.0/images/sha256-77797441eae630c2e79eefa03957b3d61a278670f2a9928d64ce102e7a0790cc) and run the sample command below.

```
vllm serve nvidia/Gemma-4-26B-A4B-NVFP4 \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --enable-auto-tool-choice \
  --trust-remote-code
```


## Evaluation Results:

| Benchmark | Baseline (Full Precision) | NVFP4 |
|---|---|---|
| GPQA Diamond | 80.30% | 79.90% |
| AIME 2025 | 88.95% | 90.00% |
| MMLU Pro | 85.00% | 84.80% |
| LiveCodeBench (pass@1) | 80.50% | 79.80% |
| IFBench | 77.77% | 78.1% |
| IFEval | 96.60% | 96.40% |
> Baseline: [Gemma-4-26B-A4B-it-bf16](https://huggingface.co/google/gemma-4-26B-A4B-it)<br>
> Benchmarked with temperature=1.0, top_p=0.95, max_new_tokens= 131072

## Model Limitations:
The base model was trained on data that contains toxic language and societal biases originally crawled from the internet. Therefore, the model may amplify those biases and return toxic responses especially when prompted with toxic prompts. The model may generate answers that may be inaccurate, omit key information, or include irrelevant or redundant text producing socially unacceptable or undesirable text, even if the prompt itself does not include anything explicitly offensive.

## Ethical Considerations

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  When downloaded or used in accordance with our terms of service, developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please make sure you have proper rights and permissions for all input image and video content; if image or video includes people, personal health information, or intellectual property, the image or video generated will not blur or maintain proportions of image subjects included.

Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).