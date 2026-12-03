---
license: mit
base_model:
- ornith-ai/Ornith-1.5-35B-A3B-MLX-6bit
- ornith-ai/Ornith-1.5-35B-A3B
- ornith-ai/Ornith-1.5-35B-A3B-DFlash
library_name: mlx
pipeline_tag: image-text-to-text
language:
- en
tags:
- mlx
- 6bit
- moe
- mixture-of-experts
- vision
- image-text-to-text
- multimodal
- qwen3.5
- ornith
- speculative-decoding
- dflash
- draft-tree
- apple-silicon
- astronomical
---

# Ornith-1.5-35B-A3B-MLX-6bit-vision-DFLASH

**Ornith 1.5 35B-A3B at 6-bit, with its eyes and the Ornith team's own draft model, on your Mac.** The Ornith team's MLX 6-bit text weights, unchanged, with the model's original vision tower put back so it reads pictures, and the Ornith team's DFlash draft model in its `drafter` folder.

A draft model guesses the next few words, and the main model checks all of the guesses in one step and keeps the ones it would have written itself. Every word you get is the main model's own choice; the drafter only decides how many arrive per step. It pays off most on predictable text such as code.

Built with, and made for, **[Astronomical](https://getastronomical.com/)**. This is a community package, not an official Ornith release.

## Run it with Astronomical

[**Download Astronomical for Mac**](https://github.com/aosama/astronomical/releases/latest) (Apple silicon, macOS 14 and later). Astronomical is a free, open source app for running open models privately on your Mac: nothing you type or show it leaves your Mac.

Astronomical drafts with this package's DFlash drafter from the release after 0.2.123, and lists it in Observatory's **Models** page from that release. Earlier releases run the model without drafting.

```bash
# Ask it about a picture.
astronomical respond "What is in this image?" --image photo.png --model Ornith-1.5-35B-A3B-MLX-6bit-vision-DFLASH

# Ask it for code.
astronomical respond "Write a Python function that merges two sorted lists" --model Ornith-1.5-35B-A3B-MLX-6bit-vision-DFLASH
```

It looks for a drafter in a model's own `drafter` folder first, so this package drafts as soon as it loads, with no setup.

### What you need

| | |
|---|---|
| Disk | About 27.8 GB |
| Memory for drafting | About 27.2 GB of model memory, so in practice a Mac with 48 GB or more |
| Faster decoding | An M5-family Mac (the drafting kernels use the M5 GPU's matrix units) |

On a Mac without an M5 GPU, or with less memory, the model still runs: it decodes one token at a time.

## Before publishing

The vision tower was checked on a real picture through Astronomical: the model described Astronomical's own social preview image and quoted its three lines of text exactly.

## Layout

| Path | What it is |
|---|---|
| `model-0000*-of-*.safetensors`, `config.json`, tokenizer, chat template | The Ornith team's MLX 6-bit text weights: 6-bit affine experts, 8-bit routers, group size 64 |
| `model-vision.safetensors`, `preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json` | The original bf16 vision tower (27 blocks, 447M parameters) and its image settings |
| `drafter/` | The Ornith team's DFlash draft model: 6 layers (5 sliding-window, 1 full-attention) that read 8 of the main model's 40 layers. `drafter/README.md` is its original card |
| `astronomical-build.json` | The sources, the vision tower's base match, and the size and SHA-256 of every file |
| `LICENSE`, `NOTICE` | The license and where each part came from |

## Sources

| Source | Revision | Where it is here |
|---|---|---|
| [`ahmedihamdy/Ornith-1.5-35B-A3B-MLX-6bit-vision`](https://huggingface.co/ahmedihamdy/Ornith-1.5-35B-A3B-MLX-6bit-vision) | `6d2cb55f91769cef240d36fffd448c60bdd1900d` | The top folder, as that build packed it from the two sources below |
| [`ornith-ai/Ornith-1.5-35B-A3B-MLX-6bit`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX-6bit) | `585b7867b0517980293ece857b26d64e84491352` | The text weights, `model-0000*-of-00006.safetensors`, unchanged |
| [`ornith-ai/Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) | `10fbf86fed7ecee4a061f8b499a618f46001cac1` | The vision tower, `model-vision.safetensors` |
| [`ornith-ai/Ornith-1.5-35B-A3B-DFlash`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-DFlash) | `942d20fee84d04c9ecbf18e9c6fc4144914a1d5d` | `drafter/` |

No weight was changed. `astronomical vision match` compared 24 tensors the text weights and the tower's source both keep unquantized, and all 24 were identical, so the tower belongs with these text weights.

## Credits

- The Ornith Team, for Ornith 1.5 35B-A3B, its MLX builds and its DFlash draft model.
- z-lab, for DFlash.

## License

MIT, as declared by the Ornith team for [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) and [ornith-ai/Ornith-1.5-35B-A3B-DFlash](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-DFlash). `NOTICE` lists each part's source.
