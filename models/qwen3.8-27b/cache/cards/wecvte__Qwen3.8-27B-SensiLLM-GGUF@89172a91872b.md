---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - gguf
  - quantized
  - sensillm
---

# Qwen3.8-27B-SensiLLM-GGUF

An **unofficial, modified** version of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B): the original weights were converted to GGUF and quantized. It is not affiliated with or endorsed by Qwen or Alibaba Cloud.

The GGUF type of every matrix was chosen with the SensiLLM importance score (weight, input activity and output sensitivity). No training or fine-tuning was done.

| File | Size | SHA-256 |
|---|---:|---|
| `Qwen3.8-27B-SensiLLM-95.gguf` | 16.16 GB | `6a3db505870ef66383b4757e151082f5ba8452fafcb15031bbe7ec163d463bea` |

## Why use it

Measured on the same test (details below):

- **Smaller than Ollama's Q4_K_M and closer to the original:** 0.65 GB (3.9 %) less, 94.9 % agreement against 93.2 %.
- **Same quality as llama.cpp's Q4_K_M with imatrix, 5 % smaller:** 16.16 GB against 17.01 GB.

The advantage is small but measured. See the [limitations](#limitations).

**The method is available:** the code is in the [`code/`](https://huggingface.co/wecvte/Qwen3.8-27B-SensiLLM-GGUF/tree/main/code) folder of this repository (MIT license) and on GitHub: [Andres-PC3901/SensiLLM-GGUF](https://github.com/Andres-PC3901/SensiLLM-GGUF).

## Method

For every weight, the damage of a quantization error is estimated as

```text
damage = (weight error x RMS activity of its input x sensitivity of its output)^2
```

1. Activity and sensitivity (a diagonal Fisher approximation, with targets sampled from the model's own predictions) are measured once on the original model. Gradients are only used to measure; no weight is trained.
2. For each matrix, the total damage and the size are measured for `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K` and `Q6_K`.
3. A Lagrangian search picks one type per matrix with the least total damage within the size budget.
4. `llama-quantize` writes a normal GGUF file.

The score comes from [SensiLLM](https://github.com/Andres-PC3901/SensiLLM), where it is used for pruning.

**Text only:** the vision part of the original model is not included.

## Results

Agreement is the share of positions where the model predicts the same next token as the uncompressed (bf16) model, on 1280 sequences of 128 tokens not used for calibration. Lower perplexity is better.

| Model | Size (GB) | Agreement | Perplexity |
|---|---:|---:|---:|
| Uncompressed (bf16) | 54.66 | 100 % | 11.35 |
| **This file** | **16.16** | **94.9 %** | 11.41 |
| Ollama `qwen3.8:27b-q4_K_M` | 16.81 | 93.2 % | 11.48 |
| llama.cpp Q4_K_M with imatrix | 17.01 | 94.7 % | 11.41 |

Memory measured in Ollama (RTX 3060 12 GB, 4096 context): 16.56 GB against 17.23 GB for Ollama's file. It does not fit entirely on a 12 GB GPU.

## Limitations

- **Not compared against llama.cpp's automatic per-tensor mode (`--target-size`).** On a small model (Qwen2.5-1.5B) that mode tied with this method. Do not read these results as "better than llama.cpp".
- The saving is modest.
- Calibration and most test sequences come from different positions of the same texts (science in English and Spanish, code, Spanish encyclopedia and novels). This can favor this file over files calibrated elsewhere, such as Ollama's.
- Agreement and perplexity measure closeness to the original model. Reasoning, coding and instruction following were not benchmarked.

## Usage

llama.cpp:

```bash
llama-cli -m Qwen3.8-27B-SensiLLM-95.gguf
```

Ollama, with the `Modelfile` of this repository in the same folder as the GGUF file:

```bash
ollama create qwen38-sensillm -f Modelfile
ollama run qwen38-sensillm
```

## How it was made

This file was produced with the research scripts from which the program in `code/` was extracted. For this model, that program selects the same matrices and, from the same measurements, the same types; the full 27B run has not been repeated with it.

- Converted and quantized with llama.cpp, commit `b3c478156041f545dc4f36a036e1a283ccac62b2`.
- Size budget: 95 % of Q4_K_M with imatrix.
- Types of the 400 quantized matrices: 2 `IQ3_S`, 185 `IQ4_XS`, 40 `Q4_K`, 160 `Q5_K`, 13 `Q6_K`. The full list is in `tensor_types.txt`.

## License

The model weights are under Apache 2.0, the license of the original model (see `LICENSE`). The code in `code/` is under MIT (see `code/LICENSE`). Original model copyright 2026 Alibaba Cloud. Changes: GGUF conversion and per-tensor quantization.
