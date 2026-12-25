---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: litert-lm
pipeline_tag: text-generation
tags:
- litert
- litert-lm
- litertlm
- moe
---
# Qwen3.8-Flash-Next for LiteRT-LM

This is [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), Qwen's language model with 180 billion parameters, converted to run on the GPU of a Mac with 128 GB of memory and 160 GB of free disk. An Apple M4 Max answers at about 35 tokens per second with the released [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) 0.21.0. One command runs it, and nothing has to be built. It takes text only.

```bash
uvx --from litert-lm==0.21.0 litert-lm run \
  --from-huggingface-repo=mlboydaisuke/Qwen3.8-Flash-Next-LiteRT-LM \
  Qwen3.8-Flash-Next-int4_v0210.litertlm \
  --backend=gpu --prompt="What is 17 + 25? Answer briefly."
```

The first start downloads the file (92.3 GB). The model prints its thought first, then the answer: `42`. `--thinking=false` turns the thought off. Without `--prompt` the command opens a chat in the terminal. `uvx` comes with [uv](https://github.com/astral-sh/uv); or, with Python 3.11 or newer, run `pip install litert-lm==0.21.0` and leave out `uvx --from litert-lm==0.21.0`.

## Which file

| File (92.3 GB each) | Runs on | Answer, tokens/s |
|---|---|---:|
| **For a Mac**, in the command above: `Qwen3.8-Flash-Next-int4_v0210.litertlm` | Apple M4 Max, 128 GB | **35.26** |
| **For a large NVIDIA GPU under Linux**, here since 2026-12-20: `Qwen3.8-Flash-Next-int4.litertlm`, with the Python script in [NVIDIA_LINUX.md](NVIDIA_LINUX.md) | RTX PRO 6000 (97,887 MiB) | 51.3 |

The large weights are the same in both. The one for the Mac has a chat template and takes 4,096 tokens of prompt, thought and answer together, more on request (16,384 tried, 32,764 at most), instead of 2,048. On the Mac above, the other file answered a little faster, at 36.78 tokens per second, but read the prompt at 334.9 instead of 528.6. For an NVIDIA GPU, take the other file.

**Speeds on the Mac:** Apple M4 Max (40 GPU cores, 128 GB, macOS 27.0), a prompt of 1,024 tokens (read at 528.6 tokens per second) and an answer of 256, a context of 2,048 tokens, 2026-12-26. These runs repeat one text. A new text is slower, because its part of a 26 GB table comes from the SSD: five were read at 274 to 484 tokens per second and answered at 32.9 to 35.0; one right after a start, at 166 and 29.4.

## What it needs

- **Memory: 128 GB.** The model takes about 75 GB of it. Close other large programs first: in our runs all others together held up to 39 GB.
- **Disk: 160 GB.** The first start writes 67.2 GB of cache files beside the file; a second start did not make them grow. A table of 26 GB in the file is read from the disk piece by piece while the model runs: keep the file on an SSD. A download cut short starts again from zero; after Ctrl+C its part stays in `~/.litert-lm/downloading/` (read in the command's code, not tried). The files are in `~/.litert-lm/cache/huggingface/mlboydaisuke/Qwen3.8-Flash-Next-LiteRT-LM/`; to get the space back, delete everything there whose name begins with the file's full name, `.litertlm` included. To use another disk, run `export LITERT_LM_DIR="/Volumes/NAME/litert-lm"`, with the name of that disk, before the command.
- **Time**, with the file already on an external SSD: 160 seconds for the first run, 5 to 9 for later ones with the cache still in memory.

## When it does not work

- **A thought that is too long.** Prompt, thought and answer share 4,096 tokens, and the model thinks at its highest effort unless told otherwise, as the original does. Asked for a to-do list program, it used up even 16,384 tokens and never got to the answer. For a shorter thought, run `echo 'extra_context = {"reasoning_effort": "low"}' > low.py` and add `--preset=low.py`; or turn the thought off with `--thinking=false`. Either way the program came.
- **Long prompts and conversations.** Add `--max-num-tokens 16384`. That writes another 67.2 GB of cache and takes another long first start.
- **An empty answer.** 1 of 20 replies about long texts ended after its thought, without an answer. Ask again in other words: a new start gives the same reply to the same words. With nine other seeds, the same question was answered.
- **A sampling option without `--top-k`.** With `--temperature`, `--top-p` or `--seed` but no `--top-k`, LiteRT-LM 0.21.0 takes the likeliest next token every time (read in its code, not run). Add `--top-k 20`.
- **Copied conversations.** In Python, start a new conversation instead of copying one with `clone()`: a copy shares part of its state with the first one ([issue #3165](https://github.com/google-ai-edge/LiteRT-LM/issues/3165)).
- **Phones.** A file of this size does not fit in a phone's memory.
- **Not checked:** other computers, other versions of LiteRT-LM and macOS, another program computing on the GPU, the CPU (where LiteRT-LM also quantizes activations), an agent program, `litert-lm serve`, the command's download on a Mac.

## How it was checked

The file for the Mac with LiteRT-LM 0.21.0 on the M4 Max above, 2026-12-25:

- The command above, letter for letter, with the file already on the disk: right at two starts in a row.
- 12 short questions with one right answer each, asked three times: 36 of 36 right.
- In Python, all right: a chat of three turns, a question that needs a tool call, 10 questions on texts of 1,476 to 10,105 tokens (thought off), 12 prompts of 1,230 to 3,683 tokens with a 48-digit number to write again (thought off).
- With `--max-num-tokens 16384` in the command, the model wrote a to-do list program that ran as it was, without a syntax error, both with the thought at low effort and with the thought off.

## License and source

Qwen Community License 1.0, the [license of the original](https://huggingface.co/mlboydaisuke/Qwen3.8-Flash-Next-LiteRT-LM/blob/main/LICENSE); the file is included unchanged. Read it before commercial use: it has conditions for products above 100,000,000 monthly active users or US$ 20,000,000 monthly revenue, and for companies that run a Model as a Service or AI Work Assistant business, themselves or through an affiliate. Keep it with every copy of a `.litertlm` file, which does not carry it itself.

The model is Qwen's, at revision [`812d96e1`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa); its test results were not repeated with these files. The weights are quantized to int4 and int8 ([which part how](DETAILS.md#how-the-weights-were-quantized)). The image and video part and the multi-token prediction layer are left out. The graph has no token-id mask: no prompt token is treated as padding.

How the files were made, and more measurements: [DETAILS.md](DETAILS.md)
