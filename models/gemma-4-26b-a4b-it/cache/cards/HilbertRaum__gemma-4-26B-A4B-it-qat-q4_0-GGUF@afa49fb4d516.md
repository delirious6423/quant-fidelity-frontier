---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- hilbertraum
---

# Gemma 4 26B-A4B Instruct, QAT Q4_0

This repository holds an unmodified copy of a model file that the [HilbertRaum](https://hilbertraum.ai) app picks automatically. HilbertRaum is an open-source desktop app that runs AI models fully offline on your own computer.

We did not create or change the file. It was made by Google and comes from [google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) (revision `d1c082be9c`). The base model is [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it). We keep a copy so that the exact file the app has tested stays available. The SHA-256 below lets you check that it is the same file.

## Files

| File | Size | SHA-256 |
|---|---|---|
| `gemma-4-26B_q4_0-it.gguf` | 14.4 GB | `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d` |

## Role in the app

The pick for computers with 24 GB of memory or more without a usable graphics card. Only about 4B of its parameters are active per token, so it is fast for its size.

| File | RAM from | RAM comfortable | Graphics card from |
|---|---|---|---|
| `gemma-4-26B_q4_0-it.gguf` | 20 GB | 24 GB | 17 GB |

The RAM figures are the requirements the app uses. The graphics card figure is what the model needs to run fully on the card with the app's start settings.

## Answer quality in our benchmark

| File | Quality (0 to 100) | German | English | Rank of 29 |
|---|---|---|---|---|
| `gemma-4-26B_q4_0-it.gguf` | 90.5 | 90.6 | 91.5 | 5 |

29 model files went through the same test: seven tasks in German and English, 5,700 requests per model, all run locally with llama.cpp. The score measures answer quality, not speed. There is one run per model, so a difference of one or two points is not a ranking.

All results and the method: [hilbertraum.ai/en/benchmark/](https://hilbertraum.ai/en/benchmark/)

## How to use it

In HilbertRaum the app downloads the model for you and verifies it against the SHA-256 above. Today it fetches from the original source; this copy is the reserve. With llama.cpp directly:

```
llama-server -m gemma-4-26B_q4_0-it.gguf --jinja -c 8192
```

## License

Apache 2.0, the license of the original model and of the original file. The license text is in `LICENSE`. All credit for the model goes to its makers.
