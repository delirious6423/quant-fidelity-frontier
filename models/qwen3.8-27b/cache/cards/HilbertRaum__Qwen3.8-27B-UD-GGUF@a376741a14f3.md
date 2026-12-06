---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- hilbertraum
---

# Qwen3.8 27B, UD-Q4_K_M, UD-Q5_K_M and UD-Q6_K

This repository holds an unmodified copy of a model file from the catalog of the [HilbertRaum](https://hilbertraum.ai) app. HilbertRaum is an open-source desktop app that runs AI models fully offline on your own computer.

We did not create or change the file. It was made by Unsloth and comes from [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (revision `4ca720788d`). The base model is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). We keep a copy so that the exact file the app has tested stays available. The SHA-256 below lets you check that it is the same file.

## Files

| File | Size | SHA-256 |
|---|---|---|
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 16.5 GB | `322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482` |
| `Qwen3.8-27B-UD-Q5_K_M.gguf` | 19.8 GB | `2de73110cb254cbf09b54b717578dadff12ef1194e7271527e68202f39ba4bfd` |
| `Qwen3.8-27B-UD-Q6_K.gguf` | 22.0 GB | `c9c206812fbe4ac7b76a729e25928b63f2ae89d37f69da7a71c20aec763cd436` |

## Role in the app

UD-Q4_K_M is the pick for Apple Silicon computers with 24 GB of memory and for a 20 GB graphics card. UD-Q5_K_M is the pick for Apple Silicon computers with 32 GB or more. UD-Q6_K is selectable for 24 GB graphics cards and never an automatic pick.

Note: Unsloth replaced these three files on 2026-11-10 with new versions under the same names. The files here are the ones from revision `4ca720788d` of 2026-08-20, which are the ones the app has tested and pins by SHA-256.

| File | RAM from | RAM comfortable | Graphics card from |
|---|---|---|---|
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 21 GB | 24 GB | 19 GB |
| `Qwen3.8-27B-UD-Q5_K_M.gguf` | 23 GB | 32 GB | 22 GB |
| `Qwen3.8-27B-UD-Q6_K.gguf` | 26 GB | 32 GB | 23 GB |

The RAM figures are the requirements the app uses. The graphics card figure is what the model needs to run fully on the card with the app's start settings.

## Answer quality in our benchmark

| File | Quality (0 to 100) | German | English | Rank of 29 |
|---|---|---|---|---|
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 89.9 | 88.8 | 91.2 | 9 |
| `Qwen3.8-27B-UD-Q5_K_M.gguf` | 90.0 | 88.2 | 92.3 | 7 |
| `Qwen3.8-27B-UD-Q6_K.gguf` | 90.1 | 88.9 | 91.7 | 6 |

29 model files went through the same test: seven tasks in German and English, 5,700 requests per model, all run locally with llama.cpp. The score measures answer quality, not speed. There is one run per model, so a difference of one or two points is not a ranking.

All results and the method: [hilbertraum.ai/en/benchmark/](https://hilbertraum.ai/en/benchmark/)

## How to use it

In HilbertRaum the app downloads the model for you and verifies it against the SHA-256 above. Today it fetches from the original source; this copy is the reserve. With llama.cpp directly:

```
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --jinja -c 8192
```

## License

Apache 2.0, the license of the original model and of the original file. The license text is in `LICENSE`. All credit for the model goes to its makers.
