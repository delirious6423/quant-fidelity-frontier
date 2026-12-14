---
base_model: google/gemma-4-26B-A4B-it
library_name: gguf
tags:
- security
- code
- vulnerability-repair
- gguf
datasets:
- solo-heat/vulnfix-train
---
# vulnfix-gemma4-26b-a4b-gguf

![vulnfix](https://huggingface.co/spaces/solo-heat/vulnfix/resolve/main/logo.svg)

A 5-bit GGUF file of `google/gemma-4-26B-A4B-it` with a LoRA adapter folded in, which teaches it to find and fix one security vulnerability in a single Python file. I made it for the White Circle Halo Competition and trained it with
[Halo](https://github.com/whitecircle/halo). The code, the data pipeline and the run log are at
<https://github.com/Kaif9999/halo/tree/work>, and the writeup is at <https://huggingface.co/spaces/solo-heat/vulnfix>.

## What it is

`vulnfix-main-wc-Q5_K_M.gguf`, 19.13 GB, made with llama.cpp from the merged weights of `vulnfix-gemma4-26b-a4b-merged`. It holds the text model only, and the base model's chat template.

## How it answers

I give the model one Python file and it answers once: a line `VULNERABILITY: CWE-<number>`, then one fenced
python block with the complete fixed file. I trained and served it with thinking off, under the system prompt of
`vulnfix/prompts.py` in the training repository.

## Serving

`llama-server --model vulnfix-main-wc-Q5_K_M.gguf --jinja --n-gpu-layers 999` at llama.cpp commit `8ea3a8cc` serves it with an OpenAI-compatible API. With two parallel requests of 8,192 tokens of context it used 19,606 MiB of the 23,028 MiB of an A10G, and one request alone generated 98 tokens a second there. I have not run it on a Mac.

## Training

1. I ran LoRA SFT on the reference answers of 390 tasks, 16 rows a step at learning rate 1e-4. The adapter is
   the checkpoint after 6 of 8 epochs (150 steps), and I merged it into the base model.
2. I ran Halo's environment GRPO on the merged model, over 126 other tasks that the warmed model did not solve
   in every sample: 75 steps of 48 episodes (6 files, 8 sampled replies each) at learning rate 1e-5. A reply
   earns its execution grade: 0 when its file does not parse, breaks the functional test or uses a banned
   construct, 0.15 when the file works and is still exploitable, 0.8 when the exploit is blocked, and 1.0 when
   the CWE label is right too. It earns 0.3 more when none of 20 White Circle policies flags it.

I configured the GRPO run for 150 steps, and this is its step-75 checkpoint, halfway down a cosine
learning-rate schedule.

## Results

I scored one greedy reply per task on this project's 110 eval tasks, through llama.cpp's server. 78.2% of
files pass both tests from this Q5_K_M file, against 83.6% from the same weights as a bf16 GGUF, 80.9% at Q6_K
and 76.4% at Q8_0. A Q4_K_M file of these weights fell to 52.7% and returned garbled replies, so I publish no
4-bit file.

## Limits

The training tasks are synthetic, use only the Python standard library and hold one planted vulnerability each,
from 17 CWE classes. Each number above is one of `competition/runs.md` in the repository.
