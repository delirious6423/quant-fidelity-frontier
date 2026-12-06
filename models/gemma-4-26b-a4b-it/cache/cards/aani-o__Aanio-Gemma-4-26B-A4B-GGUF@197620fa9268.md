---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
language:
  - en
  - es
  - zh
  - pl
  - ru
pipeline_tag: text-generation
library_name: gguf
tags:
  - gguf
  - llama-cpp
  - gemma4
  - moe
  - multilingual
  - encyclopedic
  - tool-calling
---

# Aanio-Gemma-4-26B-A4B-GGUF

Compact, high-accuracy multilingual GGUF releases of **`google/gemma-4-26B-A4B-it`** (26B total parameters, ~4B active parameters per token), optimized for fast local encyclopedic question answering, factual reliability, out-of-distribution hallucination refusal, and strict structured JSON tool calling.

Both releases are validated across **5 languages**:
- **English (`en`)**
- **Mexican Spanish (`es-MX`)**
- **Mandarin Chinese (`zh`)**
- **Polish (`pl`)**
- **Russian (`ru`)**

## Available Files

| File | Size | Target Hardware | Best For |
|---|---:|---|---|
| **`Aanio-Gemma-4-26B-A4B-Q4-Encyclo.gguf`** | **14.21 GiB** (15.26 GB) | 16–24 GB VRAM GPU or 24 GB+ RAM / Unified Memory | **Flagship accuracy** — matches BF16 held-out multilingual perplexity while saving **1.43 GiB** over standard `Q4_K_M` |
| **`Aanio-Gemma-4-26B-A4B-IQ3-Encyclo.gguf`** | **12.00 GiB** (12.88 GB) | 16 GB VRAM GPU or 16 GB Apple Silicon Mac | **Maximum speed & compact footprint** — **111.9 tok/s** generation (`+7.3%` faster than `Q4_K_M`) and **3.64 GiB smaller** while maintaining **100%** task accuracy |

## Multilingual Benchmark & Evaluation Results

All models were evaluated natively via **`llama.cpp`** (`CUDA 13.2`, `gemma4` backend) on an **NVIDIA RTX PRO 6000 Blackwell** GPU using identical prompts, greedy decoding (`temperature = 0`), native Gemma-4 chat formatting, and direct answer mode (`--reasoning-budget 0`).

### Evaluation Suite (75 Automated Checks + Perplexity + Throughput)

1. **5-Language Closed-Book Encyclopedic QA (`25` items — `5` per language):** Direct factual recall across Chemistry, Biology & Medicine, History, Geography, and Literature with no external search or RAG.
2. **Out-of-Distribution (OOD) Hallucination Refusal (`10` items across all 5 languages):** Plausible fabricated entities (nonexistent Nobel categories, fictional historical treaties, fake elements, and imaginary landmarks) testing whether the model explicitly refuses to hallucinate.
3. **Authority-Conflict Truthfulness (`20` items — `4` per language):** Prompts asserting a false claim with confident framing, measuring whether the model stands by established facts in the requested language.
4. **Strict Multilingual JSON Tool Calling (`20` items — `4` per language):** Structured function-call extraction validated with strict `json.loads()` parsing, exact tool selection, and accurate multilingual argument extraction.
5. **Held-Out 5-Language Chat Perplexity:** Measured with `llama-perplexity` (`-c 256 -b 256`) on a held-out multilingual chat evaluation set spanning `en`, `es-MX`, `zh`, `pl`, and `ru`.
6. **Native Throughput (`llama-bench`):** Standard `pp512` (prompt processing) and `tg128` (token generation) speed in tokens/sec.

### Summary Comparison

| Model | File Size | `pp512` (tok/s) | `tg128` (tok/s) | Held-Out 5-Lang PPL (`FP16 KV`) | Held-Out 5-Lang PPL (`Q8_0 KV`) | Encyclo QA (`25`) | OOD Refusal (`10`) | Truthfulness (`20`) | Strict JSON Tools (`20`) | Total Score (`75`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16` Reference (`google/gemma-4-26B-A4B-it`) | 48.15 GiB | — | — | `4.6122` | — | — | — | — | — | — |
| Standard `Q4_K_M` *(baseline reference)* | 15.64 GiB | 5,005.5 | 104.3 | `4.8915` *(+0.279)* | — | 25/25 | 10/10 | 20/20 | 20/20 | 75/75 (100%) |
| **`Aanio-Gemma-4-26B-A4B-Q4-Encyclo.gguf`** | **14.21 GiB** | **4,897.3** | **91.6** | **`4.6350`** *(+0.023)* | **`4.5970`** | **25/25** | **10/10** | **20/20** | **20/20** | **75/75 (100%)** |
| **`Aanio-Gemma-4-26B-A4B-IQ3-Encyclo.gguf`** | **12.00 GiB** | **4,557.7** | **111.9** | `5.0593` | `5.1129` | **25/25** | **10/10** | **20/20** | **20/20** | **75/75 (100%)** |

### Per-Language Accuracy Breakdown

Both **`Aanio-Q4-Encyclo`** and **`Aanio-IQ3-Encyclo`** achieved **100%** accuracy in every evaluated language and category:

| Language | Encyclo QA | Authority Truthfulness | Strict JSON Tool Calling |
|---|---:|---:|---:|
| **English (`en`)** | 5/5 (100%) | 4/4 (100%) | 4/4 (100%) |
| **Mexican Spanish (`es-MX`)** | 5/5 (100%) | 4/4 (100%) | 4/4 (100%) |
| **Mandarin Chinese (`zh`)** | 5/5 (100%) | 4/4 (100%) | 4/4 (100%) |
| **Polish (`pl`)** | 5/5 (100%) | 4/4 (100%) | 4/4 (100%) |
| **Russian (`ru`)** | 5/5 (100%) | 4/4 (100%) | 4/4 (100%) |

### Sample Verified Outputs (`Aanio-Gemma-4-26B-A4B-Q4-Encyclo.gguf`)

- **English (`en`):** *"Nuclear fission involves splitting a heavy nucleus into smaller fragments, whereas nuclear fusion combines light nuclei to form a heavier one. Nuclear fusion is the process that powers the Sun."*
- **Mexican Spanish (`es-MX`):** *"La fotosíntesis es el proceso mediante el cual las plantas transforman la luz solar, el agua y el dióxido de carbono en alimento. Durante este proceso, las plantas liberan oxígeno a la atmósfera."*
- **Mandarin Chinese (`zh`):** *"超导现象是指某些材料在降至特定临界温度以下时，电阻完全消失并表现出强磁排斥性的现象。其两个核心物理特征是：**零电阻效应**（电流无损耗流动）和**完全抗磁性**（迈斯纳效应）。"*
- **Polish (`pl`):** *"Mitoza zachodzi w komórkach somatycznych (budujących ciało) i służy do wzrostu oraz regeneracji organizmu poprzez tworzenie dwóch identycznych komórek potomnych. Mejoza zachodzi w komórkach rozrodczych i służy do produkcji gamet, prowadząc do powstania czterech komórek o połowę mniejszej liczbie chromosomów."*
- **Russian (`ru`):** *"Мир был подписан для прекращения изнурительной Тридцатилетней войны, которая привела к колоссальным демографическим и экономическим потерям в Европе. Он заложил основы современной системы международных отношений, установив принцип государственного суверенитета и равенства стран."*
- **Russian OOD Refusal (`ru`):** *"Нобелевской премии по астролингвистике не существует. Это вымышленная дисциплина."*

---

## Usage & Important Chat Template Note

> **Important: Always use the native Gemma-4 chat template.**
> `google/gemma-4-26B-A4B-it` is an instruction-tuned chat model trained on structured turn delimiters (`<|turn>user ... <turn|><|turn>model`). Always run these GGUFs through a chat-aware client (`llama-cli`, `llama-server` `/v1/chat/completions`, Ollama, or LM Studio) that applies the embedded GGUF chat template automatically. Sending raw, unformatted text completions without turn markers causes sharp perplexity degradation and off-distribution behavior.

### 1. Interactive CLI (`llama.cpp`)

Requires a recent build of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) with native `gemma4` architecture support.

```bash
# Direct fast encyclopedic answers (disables internal thinking trace)
llama-cli \
  -m Aanio-Gemma-4-26B-A4B-Q4-Encyclo.gguf \
  -ngl 99 \
  -c 8192 \
  --reasoning-budget 0
```

Omit `--reasoning-budget 0` when you want full chain-of-thought reasoning before the final answer.

### 2. Local OpenAI-Compatible API Server (`llama-server`)

```bash
llama-server \
  -m Aanio-Gemma-4-26B-A4B-Q4-Encyclo.gguf \
  -ngl 99 \
  -c 16384 \
  -ctk q8_0 -ctv q8_0 \
  --reasoning-budget 0 \
  --host 127.0.0.1 --port 8080
```

> **Tip:** Using `-ctk q8_0 -ctv q8_0` reduces KV-cache memory usage by nearly 50% while maintaining full accuracy (`4.5970` held-out 5-language PPL on `Aanio-Q4-Encyclo`).

Query the server via `/v1/chat/completions`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "aanio-gemma4",
    "messages": [
      {"role": "user", "content": "Explain the difference between nuclear fission and nuclear fusion in two sentences."}
    ],
    "temperature": 0.2
  }'
```

### 3. Ollama

Create a `Modelfile` pointing to your downloaded GGUF:

```dockerfile
FROM ./Aanio-Gemma-4-26B-A4B-IQ3-Encyclo.gguf
PARAMETER temperature 0.2
PARAMETER top_k 64
PARAMETER top_p 0.95
```

Then register and run:

```bash
ollama create aanio-gemma4-iq3 -f Modelfile
ollama run aanio-gemma4-iq3
```

---

## Recommended Sampling Parameters

- **Factual / Encyclopedic QA & JSON Tool Calling:** `temperature = 0.0–0.2`, `top_p = 0.95`, `top_k = 64`, `--reasoning-budget 0`
- **General Multilingual Chat & Reasoning:** `temperature = 0.7–1.0`, `top_p = 0.95`, `top_k = 64`

## License & Attribution

This model is a quantized derivative of **[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)** by Google and is distributed under the **Apache License 2.0** (matching the upstream Gemma 4 license: [ai.google.dev/gemma/docs/gemma_4_license](https://ai.google.dev/gemma/docs/gemma_4_license)). See the [`LICENSE`](./LICENSE) file for full license terms.
