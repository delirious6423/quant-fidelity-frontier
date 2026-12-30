---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: mlx
pipeline_tag: image-text-to-text
tags:
- mlx
- mlx-vlm
- layerfit
- gemma4
- apple-silicon
- mixed-precision
---

# gemma-4-26B-A4B-it-LayerFit-MLX-4bit

[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it), Google's 26B mixture-of-experts model (3.8B active) with image input, for Apple Silicon, built with **LayerFit™**: a per-layer search that
spends the bits where the model needs them most. 15.4 GB on disk, text and image input.

| Build | Size | Suggested Mac memory |
|---|---|---|
| [netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-4bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-4bit) <span class="this-build">(this build)</span> | 15.4 GB | 24 GB |
| [netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-3bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-3bit) | 12.2 GB | 24 GB |
| [netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-2.5bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-2.5bit) | 10.5 GB | 16 GB |
| [netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-4bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-4bit), needs `--trust-remote-code` | 14.4 GB | 24 GB |
| [netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3.5bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3.5bit), needs `--trust-remote-code` | 12.6 GB | 24 GB |
| [netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3bit), needs `--trust-remote-code` | 11.1 GB | 24 GB |
| [netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-2.5bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-2.5bit), needs `--trust-remote-code` | 9.9 GB | 24 GB |

## LayerFit: same size, closer to the original

A standard quant gives every layer the same bits. LayerFit measures how much each part of the model suffers at low bits (attention,
the experts and MLP of every layer, the embeddings), then fills the same size budget where it helps most.

| Build (same test: chat replies, our harness) | Text weights* | Top-1 vs bf16 | Error (KL) | GSM8K |
|---|---|---|---|---|
| **LayerFit 4-bit <span class="this-build">(this build)</span>** | **14.2 GB** | **94.2%** | **0.0486** | 20/20 |
| Standard 4-bit (same bits everywhere, same size) | 14.2 GB | 89.3% | 0.1569 | 20/20 |
| [mlx-community/gemma-4-26b-a4b-it-4bit](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) | 14.2 GB | 89.5% | 0.1568 | 20/20 |
| [lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit) | 14.5 GB | 89.7% | 0.1355 | 20/20 |
| [lmstudio-community/gemma-4-26B-A4B-it-MLX-4bit](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-MLX-4bit) | 14.5 GB | 90.8% | 0.1282 | 20/20 |
| [unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit](https://huggingface.co/unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit) | 15.0 GB | 92.8% | 0.0732 | 20/20 |

*Text weights = language-model weights, the same measure for every row. The download is larger because it also holds the bf16 vision tower and embeddings.

Held-out check on text the search and tuning never saw (real chat replies from ultrachat test_sft, GSM8K items 20-69):

| Held-out test (new chats + GSM8K 50) | Text weights* | Top-1 vs bf16 | Error (KL) | GSM8K |
|---|---|---|---|---|
| **LayerFit 4-bit <span class="this-build">(this build)</span>** | **14.2 GB** | **94.6%** | **0.0260** | 48/50 |
| [mlx-community/gemma-4-26b-a4b-it-4bit](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) | 14.2 GB | 89.2% | 0.1088 | 48/50 |
| [lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit) | 14.5 GB | 90.9% | 0.0749 | 48/50 |
| [lmstudio-community/gemma-4-26B-A4B-it-MLX-4bit](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-MLX-4bit) | 14.5 GB | 91.0% | 0.0804 | 48/50 |
| [unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit](https://huggingface.co/unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit) | 15.0 GB | 93.5% | 0.0391 | 47/50 |
| bf16 original (reference) | | 100% | 0 | 48/50 |

*Text weights = language-model weights, the same measure for every row. The download is larger because it also holds the bf16 vision tower and embeddings.

Our harness: language-model weights against our bf16 MLX conversion, chat-template text, top-1 agreement and KL on the reply tokens,
GSM8K with thinking off. Public builds were scored on the same tokens. The exact recipe is in `layerfit-recipe.json`.
Measured on a MacBook Pro M5 Max, 29 November 2026.

## Use

```bash
pip install -U mlx-vlm
python -m mlx_vlm.generate --model netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-4bit --max-tokens 2048 \
  --prompt "Write a Python function that checks if a string is a palindrome."
```

OpenAI-compatible server:

```bash
python -m mlx_vlm.server --model netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-4bit --port 8080
```

- Images: add `--image path/to/file.png` to `mlx_vlm.generate`.
- See the [original card](https://huggingface.co/google/gemma-4-26B-A4B-it) for thinking mode, sampling settings and the published benchmark scores.

Tested with mlx-vlm 0.7.11 on a MacBook Pro M5 Max.

## Licence

Apache-2.0, as google/gemma-4-26B-A4B-it. `LICENSE` is the licence text; `NOTICE` describes the conversion.

<!-- lfcoll -->All LayerFit builds, one pick per model: [LayerFit MLX builds](https://huggingface.co/collections/netprojects/layerfit-mlx-builds-6b0ad24ace6f450872d036e5).

Built by Paris Michalas, [NetProjects](https://netprojects.com). LayerFit™ is a NetProjects trademark. Not affiliated with Google.

<style>tr:has(.this-build) td{background:rgba(255,184,0,.18)}</style>
