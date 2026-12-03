---
license: mit
base_model:
- peculiar-ragdoll/Tiel-Coder-35B-A3B-MLX-oQ6e-MTP
- ornith-ai/Ornith-1.5-35B-A3B
library_name: mlx
pipeline_tag: image-text-to-text
language:
- en
tags:
- mlx
- moe
- mixture-of-experts
- vision
- image-text-to-text
- multimodal
- qwen3.5
- ornith
- tiel-coder
- coding
- speculative-decoding
- mtp
- apple-silicon
- astronomical
---

# Tiel-Coder-35B-A3B-oQ6e-vision-MTP

**Tiel Coder, the coding build of Ornith 1.5 35B-A3B, with its eyes and its own draft head, on your Mac.** This is [peculiar-ragdoll/Tiel-Coder-35B-A3B-MLX-oQ6e-MTP](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-MLX-oQ6e-MTP), file for file: Ornith 1.5 35B-A3B quantized with oQ to about 6 bits, the original vision tower, and the Ornith team's trained multi-token-prediction head, all in one download.

The draft head guesses the next words while the model writes, and the model checks all of the guesses in one step and keeps the ones it would have written itself. Every word you get is still the model's own choice; the head only decides how many arrive per step. It pays off most on predictable text such as code.

Built with, and made for, **[Astronomical](https://getastronomical.com/)**. This is a community package, not an official Ornith release.

## Run it with Astronomical

[**Download Astronomical for Mac**](https://github.com/aosama/astronomical/releases/latest) (Apple silicon, macOS 14 and later). Astronomical is a free, open source app for running open models privately on your Mac: nothing you type or show it leaves your Mac.

### Get the model from the app

Open the **Models** page, find **Tiel Coder**, and press **Get**. When it finishes, pick it in the chat window and ask away, with pictures if you like.

### Or use it from Terminal

```bash
# Ask it about a picture.
astronomical respond "What is in this image?" --image photo.png --model Tiel-Coder-35B-A3B-oQ6e-vision-MTP

# Ask it for code.
astronomical respond "Write a Python function that merges two sorted lists" --model Tiel-Coder-35B-A3B-oQ6e-vision-MTP
```

Astronomical finds the draft head inside the weight files and drafts with it as soon as the model loads, with no setup.

### What you need

| | |
|---|---|
| Disk | About 28.3 GB |
| Memory to hold it whole | About 28 GB of model memory, set as **Maximum model RAM** in Observatory's **Settings**, so in practice a Mac with 48 GB or more |
| Less memory | It still runs, drafting included: Astronomical keeps part of the experts on the SSD and reads them as needed, which is slower but lets a Mac with far less memory run it |

## What makes this build special

- **The draft head is the model's own.** The Ornith team trained it beside the model (`language_model.mtp.*`, one layer with its own experts), so its guesses follow the model closely on code.
- **Drafts are cheap.** Astronomical scores a draft over the 32,768 tokens code uses most rather than all 248,320, so a guess costs a fraction of a full step, and the model still checks every word against its whole vocabulary.
- **It reads pictures.** The original vision tower (27 blocks) is included. Shown Astronomical's own memory chart, it read every number and label on it.
- **Every file is accounted for.** `astronomical-build.json` records the source revision and the size and SHA-256 of every file, so anyone can check this package.

## Layout

| Path | What it is |
|---|---|
| `model-0000*-of-00007.safetensors` | Text weights (oQ, about 6 bits), the vision tower, and the draft head, as the source ships them |
| `config.json`, `tokenizer*`, `vocab.json`, `merges.txt`, `chat_template.jinja`, `preprocessor_config.json`, `processor_config.json`, `generation_config.json` | The model's settings, tokenizer and image settings |
| `oq_imatrix_report.json` | The quantizer's report, as the source ships it |
| `astronomical-build.json` | The source revision, and the size and SHA-256 of every file |
| `LICENSE`, `NOTICE` | The license and where each part came from |

## Sources

| Source | Revision | Where it is here |
|---|---|---|
| [`peculiar-ragdoll/Tiel-Coder-35B-A3B-MLX-oQ6e-MTP`](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-MLX-oQ6e-MTP) | `937a92396efbb2f819132f57ef45b139dfd6981d` | Every file except this card, `LICENSE`, `NOTICE` and `astronomical-build.json`, unchanged |
| [`ornith-ai/Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) | `10fbf86fed7ecee4a061f8b499a618f46001cac1` | The base model the source was quantized from |

No weight was changed.

## Credits

- The Ornith Team, for Ornith 1.5 35B-A3B and its multi-token-prediction head.
- peculiar-ragdoll, for Tiel Coder and its oQ quantization.

## License

MIT, as declared by the Ornith team for [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) and inherited by Tiel Coder. `NOTICE` lists each part's source.
