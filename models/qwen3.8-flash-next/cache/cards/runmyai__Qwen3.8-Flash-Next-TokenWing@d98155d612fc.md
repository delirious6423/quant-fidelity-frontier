---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
tags: [tokenwing, run-my-ai, gguf, moe]
pipeline_tag: image-text-to-text
---
# Qwen 3.8 Flash Next for Run My AI and TokenWing

Run this 125B model at usable speeds on a PC with 24 GB of RAM and a 6 to 8 GB graphics card.

That's the minimum we suggest. More memory makes it faster.

Private, free, and offline.

| | |
|---|---|
| **Made by** | Qwen (Alibaba) |
| **Size** | 125B + 51B n-gram, 6B active |
| **Context** | Up to 262k tokens |
| **Input** | Text and images |
| **Download** | About 85 GB |

## What you need

With TokenWing and Run My AI, **24 GB of RAM and a 6 to 8 GB graphics card are enough** to run this 125B model at usable speeds, even though it's much bigger than your memory.

That's the minimum we suggest. With more, it gets faster. With less, it still runs, only slower. You also need an NVMe SSD on PCIe 3.0 or above, and Windows or Linux.

## How to use it

**With the app:** download [Run My AI](https://runmyai.org/download), pick Qwen 3.8 Flash Next in the Store, and start chatting. The app sets everything up for your PC.

**With the engine:** download [TokenWing](https://github.com/runmyai/tokenwing/releases/latest) and all the files of this page into one folder, then start it:

```bash
./llama-server -m Qwen3.8-Flash-Next-WV-v5-3.5bpw.tokenwing-00001-of-00002.gguf \
  -c 65536 -ctk q8_0 -ctv q8_0 --moe-stream model --moe-stream-elastic 1 \
  --moe-stream-correction Qwen3.8-Flash-Next-WV-v5-3.5bpw.correction \
  --moe-stream-vram-experts-file Qwen3.8-Flash-Next-WV-v5-3.5bpw.vram-experts.json \
  --mmproj Qwen3.8-Flash-Next-mmproj-BF16.gguf --mmproj-on-demand
```

Open http://localhost:8080 to chat, or use it with any app that works with an OpenAI-compatible API. On a PC without a graphics card, add `--device none` and leave out `--moe-stream-vram-experts-file`. More in [Getting started](https://github.com/runmyai/tokenwing/blob/main/docs/getting-started.md).

## How it works

Qwen 3.8 Flash Next is made of many small experts, and each token only needs a few of them. TokenWing works out which ones come next and streams them from your SSD to memory just before they're needed. So the model doesn't have to fit in your memory. No expert is ever skipped. [How it works](https://runmyai.org/developers)

## About these files

- Weights: Grawnch's WV-v5 3.5bpw quantization ([Grawnch/Qwen3.8-Flash-Next-WV-v5-3.5bpw-GGUF](https://huggingface.co/Grawnch/Qwen3.8-Flash-Next-WV-v5-3.5bpw-GGUF)), unchanged; the first file's layout is changed so experts can be read
  straight from the SSD. Next to it: TokenWing's data files for this model (correction, VRAM list, usage seed).
- License: Qwen Community License 1.0, as the original model (the full text is in LICENSE). Credit: Qwen, and Grawnch for
  the quantization.
- Made by Qwen, not by us: we only prepared it so it runs well with TokenWing. [Terms of use](https://runmyai.org/terms)

[Website](https://runmyai.org) · [Run My AI](https://github.com/runmyai/run-my-ai) · [TokenWing](https://github.com/runmyai/tokenwing) · [What people say](https://runmyai.org/what-people-say) · [Discord](https://runmyai.org/discord)
