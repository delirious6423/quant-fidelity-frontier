---
library_name: transformers
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
tags:
- ocr
- document-understanding
- vision-language
- schematics
- fp8
---

# Qwen3.8-27B-OCR-r4-FP8

A fine-tuned version of **`Qwen/Qwen3.8-27B`** specialized for **high-accuracy, plain-text OCR of technical documents** — scanned magazines, electronics books, datasheets, tables, and circuit schematics (tested on English, Russian, and Polish material from the 1920s to the 2020s).

## What This Model Improves Over Stock `Qwen/Qwen3.8-27B`

1. **Reads circuit schematics and PCB layouts accurately:** Captures component designators (`R12`, `C5`, `DD1`, `U3`), part values (`4.7k`, `100nF`), and small IC pin numbers without inventing fake sequential part lists (`R1, R2 ... R1000`).
2. **Far fewer infinite repetition loops:** Stock vision-language models frequently get stuck repeating dot leaders (`Chapter 1 . . . . . 14`), classified ads, or grid lines until they hit the token limit. On a dedicated set of 36 difficult pages that trigger loops in the stock model, **72%** finish cleanly on a single full-page read vs. **22%** for stock `Qwen3.8-27B-FP8` (**>3× more pages completed without looping**).
3. **Clean plain-text output:** Transcribes pages column by column in reading order without injecting unwanted Markdown headings (`#`), bold tags (`**`), code fences, or broken LaTeX subscripts.

---

## Which Variant Should I Use?

| Repository | Size | GPU Memory Needed | Best For |
| --- | ---: | ---: | --- |
| **`ikatkov/Qwen3.8-27B-OCR-r4-FP8`** *(Recommended Server)* | **30.9 GB** | ~32 GB weights (fits 48–80 GB GPUs) | **Production `vLLM` OCR** — **2.2×–2.4× faster** than BF16 (with MTP enabled) and **no accuracy loss**. |
| **`ikatkov/Qwen3.8-27B-OCR-r4-GGUF`** *(Recommended Desktop)* | **30.0 GB** | ~31 GB RAM/VRAM | **LM Studio / `llama.cpp` (macOS, Windows, Linux)** — includes built-in `MTP` (`~23 tok/s` on M1 Max) + `BF16` `mmproj`. |
| `ikatkov/Qwen3.8-27B-OCR-r4-MLX-8bit` | **29.5 GB** | ~30 GB unified RAM (48–64 GB+ Mac) | **Python `mlx-vlm`** 8-bit Apple Silicon build (`~12 tok/s` on M1 Max; no `MTP` yet). |
| `ikatkov/Qwen3.8-27B-OCR-r4-LoRA` | **446 MB** | Base model + 0.5 GB | Lightweight adapter backup (`rank=16, alpha=32`); includes `merge_lora.py` to rebuild full 52 GB `BF16` anytime. |

---

## Quickstart

### 1. Start the vLLM Server
```bash
vllm serve ikatkov/Qwen3.8-27B-OCR-r4-FP8 \
  --served-model-name ocr-r4 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 64 \
  --chat-template chat_template.jinja \
  --chat-template-content-format string \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```
- **Why no `--quantization fp8` flag?** The weights in this repo are already quantized offline using fine-grained **128×128 block-FP8** (matching official Qwen FP8 models). Passing `--quantization fp8` in vLLM triggers coarse per-tensor quantization, which degrades circuit schematic labels — omit that flag and vLLM will load the block-FP8 weights automatically.
- **What does `--speculative-config` do?** It turns on Qwen's built-in draft head (Multi-Token Prediction) to propose 2 extra tokens per step. On OCR text, **97.5%** of proposed tokens are accepted, boosting speed by another **45–60%** with mathematically identical greedy output.

### 2. Transcribe a Page Image (Python)
Send a ~300 DPI page scan (grayscale PNG or JPEG) at `temperature=0` using the exact prompt the model was trained with:

```python
import base64
from openai import OpenAI

PROMPT = (
    "Transcribe all text on this page (a magazine or service-manual page) "
    "exactly as printed, in reading order, column by column. Keep the original "
    "language (Russian, English, Polish or other); do not translate, summarize "
    "or describe pictures. Include captions, labels and table text. Write a row "
    "of dots, dashes or underscores (dot leaders, blank form fields) as a single "
    "space. Output plain text only."
)

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
img_b64 = base64.b64encode(open("page.png", "rb").read()).decode()

resp = client.chat.completions.create(
    model="ocr-r4",
    temperature=0,
    max_tokens=8000,
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ],
    }],
)
print(resp.choices[0].message.content)
```

---

## Accuracy & Speed Benchmarks

All benchmarks were run on magazine issues completely excluded from training, using a single **NVIDIA H100 SXM (80 GB)** with 32 concurrent requests.

### Accuracy (Word-Level F1 Score)

| Test Set | Stock `Qwen/Qwen3.8-27B` | **`r4` (BF16)** | **`r4-FP8` (Block-FP8)** | Takeaway |
| --- | ---: | ---: | ---: | --- |
| **Clean & standard magazine pages (English)** | 99.7% | **99.8%** | **99.8%** | Near-human ceiling |
| **Scanned technical & schematic pages (English, 26 pages)** | 96.2% | **98.5%** | **98.5%** | **Cuts word error rate by ~59%** |
| **Scanned technical & schematic pages (Russian, 12 pages)** | 96.8% | **98.4%** | **98.5%** | **Cuts word error rate in half** |
| **Random scanned magazine pages (40 pages)** | — | **97.2%** | **97.2%** | `FP8` matches `BF16` (`97.20%` vs `97.20%`) |
| **Difficult "loop-prone" pages (36 ads, tables of contents, parts lists)** | 22% finished *(FP8)* | **72% finished** | **69% finished** | **>3× more pages finish cleanly without looping** |

### Throughput on 1× NVIDIA H100 (80 GB)

| Serving Configuration | Standard 300-DPI Scans (~2550×3300 px) | High-Res 4200-px Scans (tiny schematic text) | Speedup vs. Stock BF16 |
| --- | ---: | ---: | ---: |
| Stock `Qwen/Qwen3.8-27B` (BF16) | ~1,100 pages/hour | ~760 pages/hour | `1.0×` |
| Stock `Qwen/Qwen3.8-27B-FP8` *(loop-prone on ads/tables)* | ~1,635 pages/hour | ~1,180 pages/hour | `1.5×` |
| **`r4` (BF16)** | ~1,130 pages/hour | ~800 pages/hour | `1.0×` |
| **`r4-FP8` (Block-FP8)** | ~1,700 pages/hour | ~1,180 pages/hour | **`1.5×`** |
| **`r4-FP8` + Built-in Speculative Decoding (`MTP k=2`)** | **~2,730 pages/hour** | **~1,720 – 1,860 pages/hour** | **`2.3× – 2.5×`** |

---

## Practical Tips & Limitations

- **Out-of-the-box non-thinking & greedy OCR defaults (`chat_template.jinja` + `generation_config.json`):** Stock `Qwen/Qwen3.8-27B` enables `<think>` chain-of-thought reasoning (`reasoning_effort="xhigh"`) and sampling (`temperature=1.0`) whenever a client doesn't explicitly pass `enable_thinking=false` (such as LM Studio, `mlx-vlm`, or standard OpenAI chat clients), causing the model to spend tokens narrating its plan instead of transcribing immediately. In this repo, `chat_template.jinja` defaults `enable_thinking` to `false` when unspecified (you can still opt in with `enable_thinking=true`) and `generation_config.json` defaults to greedy decoding (`do_sample=false`), so deterministic plain-text OCR works out of the box.
- **Recommended image resolution:** Render pages at **300 DPI grayscale** (~2,500–3,300 px on the longest side) for normal text, or up to **4,200 px** for dense circuit schematics with tiny 5–6 pt IC pin numbers.
- **Handling the remaining ~1% of loops:** Roughly **1.2–1.5%** of random scanned pages (such as massive multi-column part-number tables or noisy borders) can still hit the output limit on a single whole-page pass. In batch pipelines, monitor the stream for repeated lines and re-read any cut-off page as **two overlapping halves** (top/bottom with an 8% overlap).
- **OCR-specialized:** This model was fine-tuned with thinking disabled (`qwen3_5_nothink`) purely for plain-text document transcription. For general visual Q&A, coding, or Markdown generation, use the original `Qwen/Qwen3.8-27B`.

---

## Training & Quantization Summary

- **Base model:** `Qwen/Qwen3.8-27B` (revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, Apache-2.0)
- **Fine-tuning method:** LoRA (`rank=16, alpha=32, dropout=0.05`) applied to the 64 language-model layers (`116.7M` trainable parameters); vision encoder and multimodal projector kept frozen so glyph perception is untouched.
- **Dataset:** `3,980` training pages + `212` validation pages across English, Russian, and Polish technical periodicals, with zero issue overlap against any benchmark set. Trained for 1 epoch in `bfloat16` with token-weighted cross-entropy loss (`cutoff_len = 24,576` tokens; validation loss improved monotonically from `0.0840` to `0.0786`).
- **Offline Block-FP8 quantization (`ikatkov/Qwen3.8-27B-OCR-r4-FP8`):** Quantizes the `407` language-model and MTP linear matrices to `float8_e4m3fn` using **128×128 per-block `float32` scales**, while keeping all `792` vision, projector, normalization, `lm_head`, and linear-attention gate tensors in `bfloat16`.
