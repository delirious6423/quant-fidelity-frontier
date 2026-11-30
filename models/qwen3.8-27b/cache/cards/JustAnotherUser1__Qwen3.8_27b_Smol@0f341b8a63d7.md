---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
language:
  - en
  - zh
tags:
  - gguf
  - qwen3.8
  - qwen35
  - llama.cpp
  - lm-studio
  - uncensored
  - q2_k
pipeline_tag: text-generation
---

# Qwen3.8-27B Smol (GGUF)

A compact (~9 GB) GGUF build of **Qwen3.8-27B-Uncensored-HauhauCS-Aggressive** (a fine-tune of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by HauhauCS). It is sized to run a 27B model on consumer hardware.

## What's different from the source model

| | |
|---|---|
| Source file | `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf` |
| Quantization | Mostly **Q2_K** (368 tensors), with Q3_K on 32 tensors and on `output.weight` |
| Vocabulary | Trimmed from 248,320 to **145,247 tokens**, keeping mainly Latin-script tokens |
| Layers | 64 blocks; the MTP / next-token-prediction layer was removed (`nextn_predict_layers = 0`) |
| Modality | **Text only.** No vision projector (mmproj) is included. |
| Context | Up to 262,144 tokens (as in the base model) |

**Expect some loss of quality** compared with Q4 builds. Because of the trimmed vocabulary, text in non-Latin scripts (for example Chinese, Cyrillic or Arabic) may come out degraded.

## Usage

Requires a llama.cpp build that supports the `qwen35` architecture.

**LM Studio:** download the file and load it. It has been tested with LM Studio's llama.cpp Vulkan runtime 2.83.0. Older runtimes may not load it.

**llama.cpp:**
```bash
llama-cli -m qwen3.8_27b_smol.gguf -cnv --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

Recommended sampling: `temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0`, `repeat_penalty 1.0`.

The model reasons inside `<think>…</think>` before it gives the final answer.

## Notice

This is an **uncensored** fine-tune with reduced refusal behaviour. You are responsible for how you use it and for following applicable laws.

## License

Apache-2.0, inherited from the base model Qwen/Qwen3.8-27B.
