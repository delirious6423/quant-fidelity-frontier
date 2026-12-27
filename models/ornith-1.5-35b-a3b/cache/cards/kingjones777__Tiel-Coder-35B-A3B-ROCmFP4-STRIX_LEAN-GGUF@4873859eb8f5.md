---
license: apache-2.0
base_model:
  - peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF
  - ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
tags:
  - gguf
  - rocmfp4
  - llama.cpp
  - strix-halo
  - gfx1151
  - rocm
  - amd
  - ryzen-ai-max
  - agentic-coding
  - moe
---

# Tiel-Coder-35B-A3B — ROCmFP4 STRIX\_LEAN GGUF — AMD Ryzen AI Max+ 395 / gfx1151

> **Super Roc speed** (release 0.20.0; Ryzen AI Max+ 395, 128 GB): prompt processing 1825.7 tok/s, generation 73.72 tok/s, code 74.0 tok/s.
> ### ⚠️ Read this before comparing any number here to a discrete GPU
>
> Every measurement is from an **AMD Ryzen AI MAX+ 395 "Strix Halo"** — an **integrated GPU with
> unified memory**. No discrete VRAM: the Radeon 8060S addresses system RAM through the **GTT
> aperture**, shared with the CPU. Capacity is huge; bandwidth (~215 GB/s measured) is the trade.

Requantized from the excellent
**[peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF)**
— the Tiel-Coder fine-tune and the original GGUF conversion are their work, not mine. Go star
their repo. The underlying base is
[ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B).

STRIX\_LEAN is my default publish tier for Strix Halo: ROCmFP4 weights with the Strix attention K/V handling and Q5_K token embeddings, plus a Q6_K output head. `general.file_type` = **106** (`Q4_0_ROCMFP4_STRIX_LEAN`). **17.46 GiB.**

<!-- superroc:start -->
<!-- precision: made from the file headers -->
## Precision: what is in this file

**4-bit quantization, 4.32 bits per weight on average** (18.73 GB).

| Part of the model | Stored as | Bits per weight | Size |
|---|---|---:|---:|
| Experts, attention, recurrent layers, shared experts | ROCmFP4 | 4.25 to 4.5 | 17.88 GB |
| Output head | Q6_K | 6.56 | 0.42 GB |
| Input embedding | Q5_K | 5.5 | 0.35 GB |
| Routers (they pick the experts), recurrent layers | FP32 | 32 | 89 MB |

ROCmFP4 is a 4-bit format made for AMD GPUs: 4.25 bits per weight with one scale for 32 weights and 4.5 bits per weight with two scales for 32 weights.
Hugging Face does not know these tensor types yet, so its own label for this repository can show another number. The table is read from the file itself.
<!-- /precision -->

## Other AMD GPUs (preview)

The speeds on this card are measured on Strix Halo (Ryzen AI Max+ 395, gfx1151), the chip Super Roc is tuned for. A preview build also runs on RDNA 3 (gfx1100, gfx1101, gfx1102, gfx1103), other RDNA 3.5 (gfx1150, gfx1152) and RDNA 4 (gfx1200, gfx1201): [AMD Preview 1](https://github.com/kingjones30/superroc/releases/tag/amd-preview-1). A GPU with less memory than the model can keep some layers in system memory, at lower speed. No speeds are published for these chips yet; please report what works and what fails in [issue #4](https://github.com/kingjones30/superroc/issues/4).

## Run with Super Roc

This file runs on [Super Roc](https://github.com/kingjones30/superroc), a local inference engine for Strix Halo (Ryzen AI Max+ 395, gfx1151).

```sh
superroc serve --host 127.0.0.1 --port 8080 llm --model Tiel-Coder-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN.gguf --served-model-name tiel-coder-35b-a3b-strix --context 131072 -t 0 --presence-penalty 0 --think off
```

Thinking: off in this command; on per request with chat_template_kwargs.enable_thinking.

### Measured

| Metric | Value |
| --- | --- |
| Load time (s) | 2 |
| Prompt tok/s (p1k) | 1825.7 |
| Prompt tok/s (p8k) | 1898.6 |
| Generation tok/s (p1k) | 73.72 |
| Generation tok/s (p8k) | 67.46 |
| Code generation tok/s | 74.0 (mean of 2 code prompts) |
| Tool calls (required / auto) | 7/8 / 7/8 |
| Prompt cache turn 2 (cached / prompt tokens) | 6962 / 6986 |
| Context loaded | 131072 tokens |
| Drafter | off |

Ryzen AI Max+ 395, 128 GB, Super Roc 0.20.0 (measured on its release candidate), one request at a time, measured 2026-11-23.

### Use it from Lemonade

```sh
lemonade config set llamacpp.rocm_bin=/opt/superroc/lemonade
lemonade pull Tiel-Coder-35B-A3B-ROCmFP4-STRIX_LEAN
lemonade chat Tiel-Coder-35B-A3B-ROCmFP4-STRIX_LEAN
```

One-time setup (installer and the Super Roc model list): [docs/LEMONADE.md](https://github.com/kingjones30/superroc/blob/main/docs/LEMONADE.md).

### Credits

Thanks to the ROCmFPX team, Carlo Pasquale ([@charlie12345](https://github.com/charlie12345)) and the
[ROCmFPX](https://github.com/charlie12345/ROCmFPX) contributors, for the ROCm-FP4 formats and the llama.cpp work they
started from, and to Donato Capitella ([@kyuz0](https://github.com/kyuz0)) for the ROCmFPX builds in his Strix Halo
toolboxes. Super Roc also builds on llama.cpp / ggml (MIT).
<!-- superroc:end -->
## ⚠️ Honest provenance: this is a requantization of a Q8, not a BF16 build

Their repo publishes GGUFs, not unquantized weights, so this was built from their
**`UD-Q8_K_XL`** (35.81 GiB) using `--allow-requantize` — **quantization applied on top of
quantization**. That is lossier than quantizing from BF16/F32, and you should weigh it against a
Q4 built from full-precision weights. I used their **highest** available tier as the source to
keep the loss as small as this path allows. Flagging it because you cannot tell from the file.

## What's inside

| tensor group | type |
|---|---|
| MoE expert weights | `TYPE_101` (ROCmFP4, 4.251 bpw) |
| attention | half `TYPE_100`, half `TYPE_101` |
| `token_embd.weight` | `Q5_K` |
| `output.weight` (lm head) | **`Q6_K`** — verified by exact tensor name |
| norms / biases | `F32` |

`output.weight` is never left at 4-bit: every sampled token passes through the lm head, so its
error lands directly in the argmax. Verified by **exact** name — `output.weight` is a substring of
`attn_output.weight`, so a loose check reports success on a 4-bit head.

## Building a runtime that loads these files

`qwen35moe` **and** the ROCmFP4 tensor types are both already in the public ROCmFPX fork — no patch
needed:

```bash
git clone https://github.com/charlie12345/ROCmFPX.git
cd ROCmFPX && git checkout d3ca537
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-quantize -j$(nproc)
```

Verified: a binary built from that clean clone loads these files and generates. Stock upstream
llama.cpp will **not** work — it has no ROCmFP4 tensor types.

## Measured — Ryzen AI MAX+ 395, gfx1151, ROCm 7.2.4, full offload

- prompt processing: **1156 tok/s** — 1209.9 / 1156.3 / 1155.0 / 1155.9 / 1153.6
- generation: **58.75 tok/s** — 59.59 / 58.77 / 58.75 / 58.70 / 58.69
- GTT resident: **18.0 GiB**

Method: one fixed 4,000-token prompt from a real source corpus, reused across samples with
`cache_prompt: false`; run 1 discarded as warm-up; median of the 4 settled samples.

### vs the Q8_K_XL it was built from

Same box, same method, same prompt:

| | this build | their `UD-Q8_K_XL` |
|---|---|---|
| size | **17.46 GiB** | 35.81 GiB |
| GTT resident | **18.0 GiB** | 36.9 GiB |
| prompt processing | **1156** | 794 |
| generation | **58.75** | 46.5 |

Half the footprint and faster on both axes — the trade is the requantization loss described above.
Quality was not benchmarked; if you need maximum fidelity, use their Q8_K_XL.

## Usage

```
llama-server \
  --model Tiel-Coder-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN.gguf \
  --host 127.0.0.1 --port 8080 \
  --n-gpu-layers 999 --flash-attn on --fit off \
  --ctx-size 32768 --threads 16 --jinja
```

Model supports up to **262,144** context. A vision tower (`mmproj`) is available in the source repo.

<!-- CREDITS:START -->

## Acknowledgements

**[peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll)** — the Tiel-Coder fine-tune and the
GGUF conversion this is built from. Their work; I only requantized it.

**[ornith-ai](https://huggingface.co/ornith-ai)** — Ornith-1.5-35B-A3B, the underlying base model.

**ROCmFPX** — defines the ROCmFP4 tensor formats and carries the `qwen35moe` support used here.

**[llama.cpp](https://github.com/ggml-org/llama.cpp) — ggml-org and contributors.**

**AMD ROCm** — the compute platform targeted (ROCm 7.2.4, gfx1151).

<!-- CREDITS:END -->

