---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/stealth-model/Qwen4/blob/main/Qwen3.8-Flash-Next/LICENSE
base_model:
  - Qwen/Qwen4-35B-A3B
  - Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
tags:
  - gguf
  - llama.cpp
  - qwen3.8-flash-next
  - qwen4
  - qwen-4
  - qwen4-35b-a3b
  - qwen
  - alibaba
  - stealthmark
  - stealth-model
thumbnail: https://huggingface.co/stealth-model/Qwen4/resolve/main/panels/social-card.png
---

<img src="https://huggingface.co/stealth-model/Qwen4/resolve/main/panels/hero.webp" alt="Qwen 4: release date, models and benchmarks. Out: Max and 35B-A3B. Not yet: 27B, Flash and Plus. The Jade Atlas capybara by Stealth Models.">

# Qwen 4 news and GGUF files

Qwen4-35B-A3B is the first Qwen 4 model whose weights are open, and a PC with an 8 GB GPU and 32 GB of RAM can run it. On 4 December 2026 Qwen released it under Apache 2.0. It scores <!--sm qwen/qwen4-35b-a3b score-->46.8<!--/sm--> on [StealthMark](https://stealthmark.ai/), our benchmark for hard reasoning and visual work, and the 35B-A3B before it got just <!--sm qwen/qwen3.6-35b-a3b score-->17.6<!--/sm-->. You'll find its GGUF files in `Qwen4-35B-A3B/`, and for every common GPU and Mac there is a file with matching settings. Also in the repo are the Qwen 4 timeline and Qwen3.8-Flash-Next, the earlier Qwen preview of the Qwen 4 architecture.

By [Stealth Models](https://stealthmodels.com).

<img src="https://huggingface.co/stealth-model/Qwen4/resolve/main/panels/qwen4-35b-a3b-header.webp" alt="Qwen4-35B-A3B, the first open Qwen 4 model, on your hardware: 8 GB GPUs to 64 GB Macs, 1M context, IQ3, IQ4, Q4, Q5, Q8, MTP and vision.">

## Qwen4-35B-A3B, the first open Qwen 4

Only 3B of its 35B parameters are used for any one token. Because of this, most of the model can stay in system RAM and still run fast. A 20B n-gram table comes with it, and llama.cpp reads a row from your SSD whenever it needs one. It handles a context of 1 million tokens natively, and you can give it images and video. Four levels let you choose how hard it thinks: xhigh, high, low and off.

### StealthMark results

Qwen4-35B-A3B scores <!--sm qwen/qwen4-35b-a3b score-->46.8<!--/sm--> on StealthMark <!--sm - version-->1.10.3<!--/sm-->, with <!--sm qwen/qwen4-35b-a3b general-->43.5<!--/sm--> in General Intelligence and <!--sm qwen/qwen4-35b-a3b visual-->54.8<!--/sm--> in Visual Intelligence. Qwen3.6-35B-A3B, the previous 35B-A3B, got <!--sm qwen/qwen3.6-35b-a3b score-->17.6<!--/sm--> and is far behind. If you run Qwen3.8-27B today (<!--sm qwen/qwen3.8-27B score-->47.2<!--/sm-->), look at [the two side by side, benchmark by benchmark](https://stealthmodels.com/compare/qwen3.8-27b-vs-qwen4-35b-a3b). Open [our Qwen4-35B-A3B page](https://stealthmodels.com/benchmarks/models/qwen4-35b-a3b) to see every benchmark result.

### Which file?

| Your machine | File | In memory | Download |
|---|---|---|---|
| 8 to 16 GB GPU with 32 GB of RAM | `Qwen4-35B-A3B/Q4_K_XL/` | 24.7 GB | 36.2 GB |
| 24 GB GPU (RTX 3090, 4090, RX 7900 XTX) | `Qwen4-35B-A3B/IQ4_XS/` | 20.5 GB | 32.0 GB |
| 32 GB GPU (RTX 5090) | `Qwen4-35B-A3B/Q5_K_XL/` | 27.8 GB | 43.2 GB |
| 48 GB of VRAM or more | `Qwen4-35B-A3B/Q8_K_XL/` | 40.5 GB | 62.3 GB |
| Mac with 24 GB | `Qwen4-35B-A3B/IQ3_XXS/` | 17.2 GB | 28.7 GB |
| Mac with 32 or 36 GB | `Qwen4-35B-A3B/IQ4_XS/` | 20.5 GB | 32.0 GB |
| Mac with 48 GB | `Qwen4-35B-A3B/Q5_K_XL/` | 27.8 GB | 43.2 GB |
| Mac with 64 GB or more, AMD Strix Halo, NVIDIA DGX Spark | `Qwen4-35B-A3B/Q8_K_XL/` | 40.5 GB | 62.3 GB |
| Image and video input, near lossless | `Qwen4-35B-A3B/mmproj-Q8_0.gguf` | 0.61 GB | 0.61 GB |
| Image and video input, full precision | `Qwen4-35B-A3B/mmproj-F16.gguf` | 0.90 GB | 0.90 GB |
| Image and video input, smaller | `Qwen4-35B-A3B/mmproj-Q6_K.gguf` | 0.52 GB | 0.52 GB |
| Image and video input, smaller still | `Qwen4-35B-A3B/mmproj-Q5_K.gguf` | 0.50 GB | 0.50 GB |
| Image and video input, smallest | `Qwen4-35B-A3B/mmproj-Q4_K.gguf` | 0.46 GB | 0.46 GB |

How much gets lost at 4 and 3 bits? We put five versions through every StealthMark benchmark. Q4_K_XL still thinks just as well, it's the visual detail that suffers. **[See what each version keeps and loses, and the largest context for your GPU](https://stealthmodels.com/quantized/qwen4-35b-a3b)**

Q4_K_XL and IQ4_XS in that test are the files you get here. IQ3_XXS is not, the one we tested is [ISTA-DASLab's IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and ours is Unsloth's. Same name, different file.

Every file has two parts. First comes the model itself, listed under "In memory" above. Second comes its n-gram table at 11.5 GB, or 21.8 GB in Q8_K_XL. Because llama.cpp reads only the rows it needs from your SSD, the table takes no VRAM and almost no RAM.

To pick these five sizes, we used Unsloth's measurements of how close each one stays to the full model. They measure the mean KL divergence from BF16 over 11 text sets, where lower is better: IQ3_XXS 0.076, IQ4_XS 0.053, Q4_K_XL 0.038, Q5_K_XL 0.028 and Q8_K_XL 0.017. The loss rises fast below IQ3_XXS, to 0.096 for Q2_K_XL and 0.301 for IQ1_S.

### Download and run

On 3 December 2026 llama.cpp added Qwen 4 support in [PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626), so use a build from that day or newer.

```bash
hf download stealth-model/Qwen4 --local-dir qwen4 \
  --include "Qwen4-35B-A3B/Q4_K_XL/*" "Qwen4-35B-A3B/mmproj-Q8_0.gguf"
```

Here is the command for a GPU plus system RAM, with a 16 GB GPU, 32 GB of RAM and 128k context:

```bash
llama-server \
  -m qwen4/Qwen4-35B-A3B/Q4_K_XL/Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf \
  --mmproj qwen4/Qwen4-35B-A3B/mmproj-Q8_0.gguf \
  -ngl all --n-cpu-moe 23 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  -fa on -ctk q8_0 -ctv q8_0 -c 131072 --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

On a Mac, AMD Strix Halo or NVIDIA DGX Spark, use a command like this one for a Mac with 36 GB:

```bash
llama-server \
  -m qwen4/Qwen4-35B-A3B/IQ4_XS/Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf \
  --mmproj qwen4/Qwen4-35B-A3B/mmproj-Q8_0.gguf \
  -ngl all --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  -fa on -ctk q8_0 -ctv q8_0 -c 131072 --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

When it doesn't fit on your Mac, give the GPU a larger share of the memory. On a 24 GB Mac, `sudo sysctl iogpu.wired_limit_mb=20480` gives the GPU 20 GB until the next restart.

### Pick your settings

Every row assumes the vision projector is loaded and the KV cache is 8-bit (`-ctk q8_0 -ctv q8_0`).

| Your machine | File | `--n-cpu-moe` at 128k | `--n-cpu-moe` at 256k | RAM for experts (128k / 256k) |
|---|---|---|---|---|
| 8 GB GPU, 32 GB RAM | Q4_K_XL | 38 | 40 (`--cpu-moe`), without the vision projector | 20.2 / 21.4 GB |
| 12 GB GPU, 32 GB RAM | Q4_K_XL | 31 | 33 | 16.1 / 17.3 GB |
| 16 GB GPU, 32 GB RAM | Q4_K_XL | 23 | 26 | 11.4 / 13.1 GB |
| 16 GB GPU, 64 GB RAM, best quality | Q5_K_XL | 25 | 27 | 14.7 / 15.9 GB |
| 24 GB GPU | IQ4_XS | 0 | 1 | none / 0.4 GB |
| 24 GB GPU, 32 GB RAM, best quality | Q5_K_XL | 10 | 13 | 5.9 / 7.7 GB |
| 32 GB GPU | Q5_K_XL | 0 | 0 | none |
| 48 GB of VRAM or more | Q8_K_XL | 0 | 0 | none |
| Mac, AMD Strix Halo, NVIDIA DGX Spark | the file for your memory, from the table above | all on the GPU | all on the GPU | none |

The numbers come from the GGUF headers, and we kept about 3 GB of VRAM free for llama.cpp's buffers and the vision projector.

Of the 40 expert layers, `--n-cpu-moe` sets how many stay in system RAM. If your memory is full, raise it by 2. When you have free VRAM, lower it by 1. You can set it about 2 lower without the vision projector. For `-t`, use the number of physical cores you have. When experts stay in system RAM, fast RAM matters most.

### Options

- By default, thinking is set to `high`. In your request, send `"reasoning_effort": "low"` (or `xhigh` or `off`) as a top-level field to choose another level. llama-server returns an error if you put it only inside `chat_template_kwargs`. For no thinking at all, start the server with `--reasoning off` and use `--temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5`.
- Every file has MTP, Qwen's multi-token prediction head, and it is the faster version that Qwen released on 7 December 2026. To enable it, add `--spec-type draft-mtp --spec-draft-n-max 2`. In Unsloth's tests, output ran about 1.2 to 1.4 times faster with the first version, and the new one adds another 15 to 20%. Use a llama.cpp build from 6 December 2026 or newer ([PR #33778](https://github.com/ggml-org/llama.cpp/pull/33778)). The new head runs on older builds too, but more of its guesses miss. Running MTP takes 0.5 to 1.7 GB more VRAM, so raise `--n-cpu-moe` by 1 or 2. With experts in system RAM, also use `--spec-draft-n-max 1`. If you downloaded the files before 9 December, run the download command again to get the new head. The download fetches only the first part, and the model itself hasn't changed.
- The expert cache helps whenever experts stay in system RAM. With `--moe-cache-mib` the busiest experts stay on the GPU, and Unsloth measured output 1.8 to 2 times faster this way on 8 to 24 GB GPUs. Start with `--moe-cache-mib 2048` and raise `--n-cpu-moe` by 4, which leaves room for the cache.
- The option `--lazy-mode off` keeps the n-gram table in memory instead of on your SSD when you have extra RAM.
- A 1M context takes about 1.6 GB of 8-bit cache per 128k tokens, which makes 12.8 GB at 1M. With `-ctk q4_0 -ctv q4_0` that falls to 6.8 GB. Fewer expert layers need system RAM then, and we have [the layers and tokens per second for 16 and 24 GB cards](https://stealthmodels.com/quantized/qwen4-35b-a3b#offload).

The files are Unsloth's Dynamic GGUFs from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and match their 7 December update byte for byte. We removed `UD-` from the names and changed nothing else. The original model from Qwen is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

<img src="https://huggingface.co/stealth-model/Qwen4/resolve/main/panels/flash-next-header.webp" alt="Qwen3.8-Flash-Next, the Qwen 4 preview, on your hardware: 16 GB to 128 GB machines, up to 1M context, Q2, Q4, Q5, MTP and vision.">

## Qwen3.8-Flash-Next, the Qwen 4 preview

The new design is already in Qwen3.8-Flash-Next. It pairs a learned n-gram memory with sparse attention, and each token uses 10 of its 512 experts. Its native context is 262,144 tokens, and YaRN extends that to 1 million. Our Qwen 4 guide shows [how the n-gram memory works](https://stealthmodels.com/qwen-4#ngram-memory).

| File | Size | Best for |
|---|---|---|
| `Q2_K_XL/` | 79 GB | 16 to 32 GB GPUs with 64 GB of RAM |
| `Q4_K_XL/` | 111 GB | 24 to 32 GB GPUs with 96 to 128 GB of RAM, AMD Strix Halo, NVIDIA DGX Spark |
| `Q5_K_XL/` | 158 GB | 32 GB GPUs with 128 GB of RAM, 192 GB machines |
| `mmproj-Q8_0.gguf` | 0.6 GB | vision, near lossless, a third less VRAM |
| `mmproj-F16.gguf` | 0.9 GB | vision, full precision |
| `mmproj-Q6_K.gguf` | 0.52 GB | vision, smaller |
| `mmproj-Q4_K.gguf` | 0.46 GB | vision, smallest |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2.8 GB | faster output with MTP |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` | 1.9 GB | MTP when VRAM is tight |

It needs a lot less VRAM than the file sizes suggest. The GPU needs to hold only 4 to 5.5 GB, because the experts stay in system RAM and the n-gram table (29 GB, 54 GB in Q5) can stay on your SSD. You also need llama.cpp b11971 from 28 October 2026 or newer.

### Pick your settings

Every row uses a 4-bit KV cache, set with `-ctk q4_0 -ctv q4_0`. With it the whole cache stays at about 2 GB for 256k and 8 GB for 1M.

| Your machine | File | `--n-cpu-moe` at 256k | `--n-cpu-moe` at 1M | RAM for experts (256k / 1M) |
|---|---|---|---|---|
| 16 GB GPU, 64 GB RAM | Q2_K_XL | 42 | 45 (512k max) | 40 / 43 GB |
| 24 GB GPU, 64 GB RAM | Q2_K_XL | 34 | 42 | 33 / 40 GB |
| 24 GB GPU, 96 GB RAM | Q4_K_XL | 41 | 46 | 66 / 73 GB |
| 32 GB GPU, 64 GB RAM | Q2_K_XL | 26 | 33 | 25 / 32 GB |
| 32 GB GPU, 96 to 128 GB RAM | Q4_K_XL | 36 | 41 | 58 / 66 GB |
| 32 GB GPU, 128 GB RAM, best quality | Q5_K_XL | 39 | 42 | 80 / 86 GB |
| AMD Strix Halo or NVIDIA DGX Spark, 128 GB unified | Q4_K_XL | all on the GPU | all on the GPU | none |
| 192 GB or more | Q5_K_XL | all on the GPU on unified memory | all on the GPU | none |

For this model, `--n-cpu-moe` sets how many of the 48 expert layers stay in system RAM. When your memory is full, raise it by 2, and when VRAM is free, lower it by 1.

### Speed and memory options

- You can keep the n-gram table on your SSD or in RAM. `-ot "^per_layer_token_embd\.weight$=CPU" --lazy-mode on` leaves it on the SSD. That costs no VRAM and hardly any RAM, and each token needs only a few small reads, so a fast NVMe drive helps. With the RAM for it (29 GB, 54 GB for Q5), `--lazy-mode off` holds the table in memory and makes lookups slightly faster.
- `--spec-type ngram-mod` lets llama.cpp draft tokens from text that's already in your context. It helps most when the answer repeats your input, for example in code edits, summaries or long documents, and it uses no extra memory.
- MTP uses one multi-token prediction layer that Qwen trained, and Unsloth measured output 1.3 to 1.7 times faster with it. On Q2 raise `--n-cpu-moe` by 3, and on Q4 and Q5 by 2, because the layer takes 2.8 GB of VRAM (1.9 GB with the Q4_K_M file). Support in official llama.cpp is in review, so it runs on Unsloth's llama.cpp branch `qwen4exp/mtp`. Add `-md qwen4/Qwen3.8-Flash-Next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 5`, or run both methods together with `--spec-type draft-mtp,ngram-mod`.
- Add `--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144 -c 1000000 -ub 512` for 1M context, and use `--rope-scale 2 -c 524288` for 512k. Use YaRN only when you need that length, as Qwen recommends.

### Download and run

```bash
hf download stealth-model/Qwen4 --local-dir qwen4 \
  --include "Qwen3.8-Flash-Next/Q2_K_XL/*" "Qwen3.8-Flash-Next/mmproj-Q8_0.gguf"
```

For a GPU plus system RAM, here a 24 GB GPU with 64 GB of RAM and 256k context:

```bash
llama-server \
  -m qwen4/Qwen3.8-Flash-Next/Q2_K_XL/Qwen3.8-Flash-Next-Q2_K_XL-00001-of-00003.gguf \
  --mmproj qwen4/Qwen3.8-Flash-Next/mmproj-Q8_0.gguf \
  -ngl all --n-cpu-moe 34 \
  -ot "^per_layer_token_embd\.weight$=CPU" --lazy-mode on \
  -fa on -ctk q4_0 -ctv q4_0 -c 262144 \
  -ub 2048 -b 2048 -t 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

Set `-t` to the number of physical cores. Fast RAM matters most in this setup. On a 16 GB GPU, use `-ub 1024` instead.

On AMD Strix Halo or NVIDIA DGX Spark, with 128 GB of unified memory and 256k context, use this:

```bash
llama-server \
  -m qwen4/Qwen3.8-Flash-Next/Q4_K_XL/Qwen3.8-Flash-Next-Q4_K_XL-00001-of-00004.gguf \
  --mmproj qwen4/Qwen3.8-Flash-Next/mmproj-Q8_0.gguf \
  -ngl all -ot "^per_layer_token_embd\.weight$=CPU" --lazy-mode on \
  -fa on -ctk q4_0 -ctv q4_0 -c 262144 -ub 2048 -b 2048 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

Q4_K_XL takes about 89 GB with this command, and a 1M context fits too, at about 96 GB. Q5_K_XL fits at 256k if your system lets the GPU use about 110 GB. With 192 GB or more, replace `--lazy-mode on` with `--lazy-mode off`.

Qwen's sampling advice is `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0` in thinking mode and `--temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5` for instruct.

Post your GPU, RAM and speed in the [Community tab](https://huggingface.co/stealth-model/Qwen4/discussions) after you run it. We'll tune the table with your numbers.


---

## Qwen 4 timeline and updates

<img src="https://huggingface.co/stealth-model/Qwen4/resolve/main/panels/radar.webp" alt="Qwen 4 release radar, checked 4 December 2026: Qwen4-35B-A3B is out, with open weights. Found: first Qwen4 model code (26 Aug), the Qwen3.8-Flash-Next architecture preview (27 Aug), Max, Plus, Flash and 27B named at Apsara (22 Sep), kernel code for Qwen4-27B dense and Qwen4.0-Max (23 Oct), the Qwen4-Max preview (11 Nov). Released: Qwen4-Max, API only (16 Nov), and Qwen4-35B-A3B with open weights (4 Dec). Not yet: open weights for 27B, Flash and Plus.">

<img src="https://huggingface.co/stealth-model/Qwen4/resolve/main/panels/bar.webp" alt="Where Qwen 4 stands on StealthMark 1.10.3, 22 December 2026: Qwen4-35B-A3B scores 46.8, the 35B-A3B before it got just 17.6. Claude Opus 5.6 81.4 (overall leader), Qwen4-Max 60.0 (best Qwen model), DeepSeek-V4.1-Flash-1214 57.6 (open-weights leader), Mistral 5 Nano 47.6 (local leader), Qwen4-35B-A3B 46.8 (first open Qwen 4), Qwen3.6-35B-A3B 17.6 (the previous 35B-A3B). Next on our bench: Qwen4-27B, Flash and Plus, as soon as they come out.">

You'll find every model's current score on our [StealthMark leaderboard](https://huggingface.co/spaces/stealth-model/stealthmark), and new Qwen 4 releases and tests go into [the latest Qwen 4 news](https://stealthmodels.com/qwen-4#latest-news). Can you beat Qwen4-35B-A3B yourself? [Play against it in our games](https://stealthmark.ai/models/qwen4-35b-a3b).

### Is Qwen 4 out?
Yes, Qwen released Qwen4-Max on 16 November 2026, as an API only. Qwen4-35B-A3B followed on 4 December 2026. It is the first Qwen 4 model with open weights, under Apache 2.0 and in BF16 and FP8. Qwen says more open Qwen 4 models will follow, and Qwen4-27B, Flash and Plus have no date yet.

### Which Qwen 4 models are out, and which are coming?
Two models are out: Qwen4-Max (API only) and Qwen4-35B-A3B, which has open weights. Qwen has also named Qwen4-Plus, Qwen4-Flash and Qwen4-27B, but none of them is out yet. Qwen's lead called the 27B the model that local developers have been waiting for.

### Will Qwen4-35B-A3B run on my PC?
Yes, most likely. Since only 3B of its 35B parameters are used for each token, an 8 GB GPU with 32 GB of RAM can run the 4-bit file with most experts in system RAM. On a 24 GB GPU or a Mac with 32 or 36 GB, the IQ4_XS file fits entirely. Each machine has a file and settings in the tables above, and we also have [the largest context for each GPU](https://stealthmodels.com/quantized/qwen4-35b-a3b#vram).

### How good is Qwen4-35B-A3B?
On StealthMark <!--sm - version-->1.10.3<!--/sm--> it scores <!--sm qwen/qwen4-35b-a3b score-->46.8<!--/sm-->. Qwen3.6-35B-A3B, the previous 35B-A3B, is at just <!--sm qwen/qwen3.6-35b-a3b score-->17.6<!--/sm-->, and the dense Qwen3.8-27B is at <!--sm qwen/qwen3.8-27B score-->47.2<!--/sm-->. You can see each benchmark on its own in [our Qwen4-35B-A3B results](https://stealthmodels.com/benchmarks/models/qwen4-35b-a3b).

### How good is Qwen4-Max?
On StealthMark <!--sm - version-->1.10.3<!--/sm--> Qwen4-Max scores <!--sm qwen/qwen4-max score-->60.0<!--/sm-->, with <!--sm qwen/qwen4-max general-->59.6<!--/sm--> in General Intelligence and <!--sm qwen/qwen4-max visual-->61.1<!--/sm--> in Visual Intelligence. Qwen3.8-Max-0902 got <!--sm qwen/qwen3.8-max-0902 score-->56.0<!--/sm-->, and you can [compare the two Max models](https://stealthmodels.com/compare/qwen3.8-max-0902-vs-qwen4-max). Every benchmark is listed in [our Qwen4-Max results](https://stealthmodels.com/benchmarks/models/qwen4-max).

### Will Qwen4-27B run on my PC?
Kernel code describes it as made for one or two GPUs at 4-bit, and as dense. Its predecessor Qwen3.8-27B already scores <!--sm qwen/qwen3.8-27B score-->47.2<!--/sm--> on StealthMark, so we're really looking forward to this one. We'll add GGUFs and settings for each GPU as soon as the weights are out. Our Qwen 4 guide has [the VRAM we expect it to need](https://stealthmodels.com/qwen-4#qwen4-27b-vram) and [our score forecast](https://stealthmodels.com/qwen-4#qwen4-outlook-map).

---
Text and images: CC BY 4.0, stealthmodels.com. GGUF files: Qwen4-35B-A3B under [Apache 2.0](https://huggingface.co/stealth-model/Qwen4/blob/main/Qwen4-35B-A3B/LICENSE), Qwen3.8-Flash-Next under the [Qwen Community License 1.0](https://huggingface.co/stealth-model/Qwen4/blob/main/Qwen3.8-Flash-Next/LICENSE), both Qwen's licences, unchanged.
