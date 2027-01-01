---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- gemma4
---

# Gemma 4 26B A4B (it): gnde GGUF

Quantized files of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it), each made for a
graphics-card size. Every file is **smaller than the standard quantization it is named after, and closer to the
original model**.

## Model Files

| | Your GPU | File | File size | Tokens a second | GPU memory in use, 8k context* | Same next token as the original | Standard file of that name |
|---|---|---|---|---|---|---|---|
| **Faster** | 12 GB | `gemma-4-26B-A4B-it-gnde-IQ3_XXS.gguf` | 10.7 GB | 148 | 10.7 GB (tensrun 10.9) | 78.8% | 73.3% (11.3 GB) |
| **More accurate** | 16 GB | `gemma-4-26B-A4B-it-gnde-IQ4_XS.gguf` | 13.4 GB | 118 | 13.2 GB (tensrun 13.4) | 86.3% | 83.3% (13.9 GB) |
| **Most accurate** | 24 GB | `gemma-4-26B-A4B-it-gnde-Q4_K_M.gguf` | 16.6 GB | not measured | about 16.2 GB | 89.0% | 85.3% (16.8 GB) |

\* In the units cards are sold in (a "16 GB" card holds 16 GiB), measured in llama.cpp and in tensrun. The speeds are for
writing a reply in llama.cpp on an RTX 5060 Ti 16 GB, under Linux.

The 16 GB file is closer to the original than the standard 16.8 GB Q4_K_M and fits a 16 GB card whole: on an
RTX 5060 Ti 16 GB it generates 117 tokens a second and reads prompts at 3,990, where Q4_K_M, with part of the model
in system memory, manages 94 and 2,000.

Each file leaves about 1 GB for your desktop at an 8k context. Programs pick the `Q4_K_M` file when no tag is given,
so on a 16 GB card ask for `:IQ4_XS`, and on a 12 GB card `:IQ3_XXS`.

## Using a file larger than your card

This model is a mixture of experts (MoE): each token uses only a small part of it, so a file can be larger than the
card, with the rest in system memory, and still run well.

**[tensrun](https://github.com/goldnode/tensrun)** keeps the experts in use on the card by itself: there is nothing to set.
This needs an NVIDIA card. Tokens a second with tensrun 0.5.1, at an 8k context, with 1 GB of the card left for a desktop:

| Your GPU | File | Generating | Reading a long prompt |
|---|---|---|---|
| 8 GB | `IQ3_XXS` | 104 to 113 | 2,110 |
| 12 GB | `IQ4_XS` | 96 to 103 | 2,370 |
| 16 GB | `Q4_K_M` | 95 to 102 | 2,530 |

The first reply is a little slower than the ones after it. Allow 16 GB of system memory for the 8 GB row. Measured on
Linux, on an RTX 5060 Ti 16 GB with part of its memory taken up, and a Core i7-10700K. A real 8 GB or 12 GB card may be slower.

**llama.cpp** has a similar cache, which may be off by default, so it may need the right flags set (check for the
version you are using). For example, in a build newer than v1.2.0 (tested with b13598):

    llama-server -hf goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ3_XXS --moe-cache-fit -c 8192 -np 1 -fitt 300

**In other programs**, choose a file that fits your card.

## All Gemma 4 gnde files by GPU size

These model files are made above all for graphics cards of 16 GB and less. If you are not sure which to choose, these
are the recommended files for each GPU size. Each runs wholly on the card at an 8k context (this model's rows in bold):

| Your GPU | Recommended files | |
|---|---|---|
| None (processor only) | [E2B](https://huggingface.co/goldnode/gemma-4-E2B-it-gnde-GGUF) `Q4_K_S` or `Q4_K_M` | about 19 or 14 tokens a second on an 8-core processor |
| 3 GB | [E2B](https://huggingface.co/goldnode/gemma-4-E2B-it-gnde-GGUF) `Q4_K_S` |  |
| 4 GB | [E4B](https://huggingface.co/goldnode/gemma-4-E4B-it-gnde-GGUF) `IQ3_XXS`, or [E2B](https://huggingface.co/goldnode/gemma-4-E2B-it-gnde-GGUF) `Q4_K_M` | E2B is faster, E4B more capable |
| 6 GB | [E4B](https://huggingface.co/goldnode/gemma-4-E4B-it-gnde-GGUF) `Q4_K_M` |  |
| 8 GB | [12B](https://huggingface.co/goldnode/gemma-4-12B-it-gnde-GGUF) `Q3_K_M`, or [E4B](https://huggingface.co/goldnode/gemma-4-E4B-it-gnde-GGUF) `Q4_K_M` | E4B is faster, 12B more capable |
| 10 GB | [12B](https://huggingface.co/goldnode/gemma-4-12B-it-gnde-GGUF) `Q4_K_M` |  |
| **12 GB** | **[26B-A4B](https://huggingface.co/goldnode/gemma-4-26B-A4B-it-gnde-GGUF) `IQ3_XXS`, or [12B](https://huggingface.co/goldnode/gemma-4-12B-it-gnde-GGUF) `Q4_K_M`** | **26B-A4B is the more capable** |
| **16 GB** | **[26B-A4B](https://huggingface.co/goldnode/gemma-4-26B-A4B-it-gnde-GGUF) `IQ4_XS`** |  |
| **24 GB** | **[26B-A4B](https://huggingface.co/goldnode/gemma-4-26B-A4B-it-gnde-GGUF) `Q4_K_M`** |  |

## Running them

Any program that reads GGUF files: llama.cpp, LM Studio, Ollama, and others.

    ollama run hf.co/goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS
    llama-server -hf goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS

They were measured in llama.cpp and in [tensrun](https://github.com/goldnode/tensrun), which runs them too:

    tensrun chat -m goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS --download

## How close they are to the original

Each file's formats are chosen by measurement for that model and size, rather than by the standard fixed rules.

| File | Size | Mean KL divergence | Same next token | Standard file | Size | Mean KL divergence | Same next token |
|---|---|---|---|---|---|---|---|
| gnde IQ3_XXS | 10.70 GB | 0.858 | 78.8% | IQ3_XXS | 11.33 GB | 1.326 | 73.3% |
| gnde IQ4_XS | 13.37 GB | 0.408 | 86.3% | IQ4_XS | 13.92 GB | 0.626 | 83.3% |
| gnde Q4_K_M | 16.61 GB | 0.295 | 89.0% | Q4_K_M | 16.80 GB | 0.464 | 85.3% |

Measured against the full-precision model on 120 conversations of its own (its replies to prompts that the choice of
formats never saw), 512-token windows. The standard files were made from the same weights with the same matrix.

Measuring each model takes a while, so models arrive here some time after their release, and only the sizes that gain from it are published. Standard quantizations (Q8_0, Q6_K, Q4_K_M and the rest) of most
models are already available from other publishers, so they are not repeated here.

## Make your own

You can make files like these from the original model with [tenspile](https://github.com/tenslib/tenspile-python), a small Python package that turns a
model folder into a GGUF file, with the format you want for each tensor. It doesn't need PyTorch or a GPU.

```bash
pip install tenspile huggingface_hub
```

This uses the same mix of formats as `gemma-4-26B-A4B-it-gnde-IQ4_XS.gguf`. Change `BLOCKS` and `choose` to make a mix of your own, and put your name in the `metadata`:

```python
import shutil

import tensformats
import tenspile
from huggingface_hub import hf_hub_download, snapshot_download

folder = snapshot_download(
    "google/gemma-4-26B-A4B-it",
    revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    local_dir="gemma-4-26B-A4B-it",
)
model = tensformats.open(folder)

# The importance matrix, which tells the smaller formats which numbers matter most.
imatrix = shutil.copyfile(
    hf_hub_download("goldnode/gemma-4-26B-A4B-it-gnde-GGUF", "gemma-4-26B-A4B-it-gnde.imatrix.gguf"),
    "imatrix.gguf",
)

# Which parts of which blocks (layers) get something other than Q6_K.
BLOCKS = [
    (range(0, 3), {
        "q_proj": "IQ4_XS", "k_proj": "Q4_K", "up_proj": "IQ4_XS", "down_proj": "Q5_1",
        "experts.gate_up_proj": "IQ4_XS", "experts.down_proj": "Q5_1",
    }),
    (range(3, 11), {
        "k_proj": "Q8_0", "v_proj": "Q5_K", "down_proj": "Q5_1", "experts.gate_up_proj": "IQ4_XS",
        "experts.down_proj": "IQ4_NL",
    }),
    (range(11, 19), {
        "k_proj": "Q5_K", "v_proj": "Q8_0", "o_proj": "Q8_0", "down_proj": "Q8_0",
        "experts.gate_up_proj": "IQ3_XXS", "experts.down_proj": "IQ4_NL",
    }),
    (range(19, 27), {
        "k_proj": "Q4_K", "v_proj": "Q8_0", "gate_proj": "Q5_K", "up_proj": "Q8_0", "down_proj": "Q5_1",
        "experts.gate_up_proj": "IQ3_XXS", "experts.down_proj": "IQ4_NL",
    }),
    (range(27, 30), {
        "q_proj": "Q4_K", "k_proj": "Q8_0", "v_proj": "Q8_0", "o_proj": "Q8_0", "gate_proj": "Q8_0",
        "up_proj": "Q8_0", "down_proj": "Q8_0", "experts.gate_up_proj": "IQ4_XS", "experts.down_proj": "IQ4_NL",
    }),
]


def choose(t):
    part = t.name.removesuffix(".weight").split(".")[-1]
    if ".experts." in t.name:
        part = "experts." + part
    for blocks, formats in BLOCKS:
        if t.block in blocks and part in formats:
            return formats[part]
    return "Q6_K"


# Details for the file's header, which programs and websites show.
metadata = {
    "general.name": "Gemma 4 26B A4B It",
    "general.basename": "gemma-4",
    "general.finetune": "it",
    "general.size_label": "26B-A4B",
    "general.license": "apache-2.0",
    "general.license.link": "https://ai.google.dev/gemma/docs/gemma_4_license",
    "general.base_model.count": 1,
    "general.base_model.0.name": "Gemma 4 26B A4B It",
    "general.base_model.0.organization": "Google",
    "general.base_model.0.repo_url": "https://huggingface.co/google/gemma-4-26B-A4B-it",
    "general.quantized_by": "put your name here",
}

tenspile.save(
    model, "gemma-4-26B-A4B-it-mix-IQ4_XS.gguf", choose,
    imatrix=imatrix, file_type="IQ4_XS", metadata=metadata,
)
```

The whole script is in the [python](https://huggingface.co/goldnode/gemma-4-26B-A4B-it-gnde-GGUF/tree/main/python) folder, with one for each of the other files here.

The formats were chosen by measuring this model, so they won't necessarily suit another one, and the importance matrix is only for this model.


### Without Python

[tenspile](https://github.com/goldnode/tenspile) is also available as a stand-alone binary executable (or Linux package) for Linux, Windows and Macs. It takes the mix as a
recipe, which is a short text file. You need three things:

1. The program, from its [releases page](https://github.com/goldnode/tenspile/releases).
2. A recipe from the [recipes](https://huggingface.co/goldnode/gemma-4-26B-A4B-it-gnde-GGUF/tree/main/recipes) folder. There's one for each file here.
3. The importance matrix, [gemma-4-26B-A4B-it-gnde.imatrix.gguf](https://huggingface.co/goldnode/gemma-4-26B-A4B-it-gnde-GGUF/blob/main/gemma-4-26B-A4B-it-gnde.imatrix.gguf). Rename it to `imatrix.gguf`.

Then run:

```bash
tenspile make gemma-4-26B-A4B-it-mix-IQ4_XS.recipe google/gemma-4-26B-A4B-it my-mix.gguf --imatrix imatrix.gguf
```

It downloads the original model first if you don't have it, which is about 52 GB. To make a mix of your own, open the recipe in a text editor and change it.

## Licence

Gemma 4 is released under Apache 2.0 ([Gemma 4 terms](https://ai.google.dev/gemma/docs/gemma_4_license)), and so are
these files. The importance matrix (`gemma-4-26B-A4B-it-gnde.imatrix.gguf`) was made from the first 600 KB of
WikiText-103 (Merity et al., CC BY-SA 4.0).

---

**About the goldnode models:** These files are made from the original full-precision weights, with one aim: to stay
as close to the original model as possible at each size. They are not fine-tunes. The model's behaviour, including the
safety behaviour its makers built in (its guardrails), is the original's. For a different behaviour, fine-tunes of the
original model may be available from other authors.
