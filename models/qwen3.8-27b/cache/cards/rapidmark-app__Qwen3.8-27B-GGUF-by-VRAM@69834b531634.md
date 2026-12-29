---
license: apache-2.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
quantized_by: rapidmark-app
tags:
- gguf
- llama.cpp
- imatrix
- conversational
- vram
---

# Qwen3.8-27B for graphics cards with 12 to 32 GB

GGUF files of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by graphics memory and context length: choose the size of your card and the context you need, and download that file. Those with a size in the name are mixed tensor by tensor to fill the memory with the weights and that context, with 1 GB left free for the program and the screen. Deviation from the original, memory and speed are measured.

## Which file

| Card | Context | File | Size | Bits per weight | In use | KL divergence | Same top token |
|---:|---:|---|---:|---:|---:|---:|---:|
| 12 GB | 32,768 in q8 | [`12GB_32k_q8`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-IQ2_M-12GB_32k_q8.gguf) | 10.48 GB | 3.29 | 10.7 GB | 0.118 | 85.3 % |
| 12 GB | 65,536 in q4 | [`12GB_64k_q4`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-IQ2_M-12GB_64k_q4.gguf) | 10.48 GB | 3.29 | 10.8 GB | 0.118 | 85.3 % |
| 16 GB | 32,768 in q8 | [`16GB_32k_q8`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-IQ4_XS-16GB_32k_q8.gguf) | 14.48 GB | 4.55 | 14.7 GB | 0.0193 | 93.9 % |
| 16 GB | 65,536 in q4 | [`16GB_64k_q4`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-IQ4_XS-16GB_64k_q4.gguf) | 14.48 GB | 4.55 | 14.8 GB | 0.0193 | 93.9 % |
| 16 GB | 131,072 in q4 | [`16GB_128k_q4`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-IQ3_M-16GB_128k_q4.gguf) | 13.22 GB | 4.15 | 14.8 GB | 0.0363 | 91.6 % |
| 20 GB | 65,536 in q8 | [`RM-Q4_K_M`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-RM-Q4_K_M.gguf) | 16.44 GB | 5.17 | 17.8 GB | 0.0101 | 95.6 % |
| 20 GB | 131,072 in q4 | [`RM-Q4_K_M`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-RM-Q4_K_M.gguf) | 16.44 GB | 5.17 | 18.0 GB | 0.0101 | 95.6 % |
| 24 GB | 65,536 in q8 | [`24GB_64k_q8`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-Q6_K-24GB_64k_q8.gguf) | 21.35 GB | 6.71 | 22.7 GB | 0.00184 | 98.1 % |
| 24 GB | 131,072 in q8 | [`24GB_128k_q8`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-Q5_K_M-24GB_128k_q8.gguf) | 18.83 GB | 5.92 | 22.5 GB | 0.00378 | 97.2 % |
| 24 GB | 262,144 in q4 | [`24GB_256k_q4`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-Q5_K_M-24GB_256k_q4.gguf) | 18.83 GB | 5.92 | 22.9 GB | 0.00378 | 97.2 % |
| 32 GB | 131,072 in q8 | [`Q8_0`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-Q8_0.gguf) | 27.05 GB | 8.50 | 30.7 GB | 0.000770 | 98.8 % |
| 32 GB | 262,144 in q8 | [`32GB_256k_q8`](https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/blob/main/Qwen3.8-27B-Q6_K-32GB_256k_q8.gguf) | 22.58 GB | 7.10 | 30.9 GB | 0.00146 | 98.3 % |

- Take the shortest context that is enough: a longer one leaves less memory for the weights.
- `16GB_32k_q8` means: for one card with 16 GB and a context of 32,768 tokens, kept in 8 bit (q8); q4 means 4 bit. **Set the context to that type, or the file does not fit:** 16 bit, the default of llama.cpp and Ollama, takes 1.9 times the memory of 8 bit. The command below does it.
- `12GB_64k_q4` is the same file as `12GB_32k_q8`, `16GB_64k_q4` is the same file as `16GB_32k_q8` and `24GB_128k_q8` is the same file as `24GB_256k_q4`: a context twice as long in 4 bit takes about as much memory as the single one in 8 bit.
- `RM-Q4_K_M` needs the same graphics memory as the standard mix `Q4_K_M`, for programs and people that look for that name. It is mixed like the others: its KL divergence is 0.0101, that of the standard mix 0.0134.
- **In use** is what the command below took on the card, measured, with speculative decoding and the context at its full length. llama.cpp keeps the input table of the model in main memory, 1.26 GB of each file; the rest goes to the card.
- The full file names also carry the type of the standard mix nearest in size, so that programs recognize them; what a file is made of is in `measurements/files.json`.
- 1 GB is 1024³ bytes here, as graphics memory is counted; Hugging Face counts 1000³.

**KL divergence** says how far the predictions for the next token are from those of the original in full precision; zero means identical. **Same top token** says how often both would write the same next token. Both are measured on 51,000 tokens of WikiText-2 raw, test set, a text that was not used to make the files. For scale, standard mixes of this model, made and measured in the same way: `Q2_K` 0.147 and 83.5 %, `Q3_K_M` 0.0486 and 90.7 %, `Q4_K_M` 0.0134 and 94.9 %, `Q5_K_M` 0.00449 and 97.0 %, `Q6_K` 0.00212 and 97.9 %. They tell how close a file stays to the original, not how good its answers are.

**What the context adds:** the column above counts the weights alone. Against a context in 16 bit, 8 bit adds a KL divergence of 0.00039 to 0.0013 and 4 bit 0.0025 to 0.0047, depending on the file; at the worst of 12 places, from 4,096 to 262,144 tokens deep, it was 0.0014 and 0.0051. It does not grow with the depth. For 8 bit that is no more than rounding: the same context in 16 bit, computed in smaller steps, differs by 0.00038 to 0.0014.

## Use

```sh
llama-server -hf rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM:16GB_32k_q8 -c 32768 -np 1 -fitt 128 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp -ctkd q8_0 -ctvd q8_0
```

This is for one card with 16 GB. It serves a chat page and an API on `http://localhost:8080`. For another card or context, change the name after the colon and the number after `-c`; both are in the table above. For a name that ends in q4, also write `q4_0` instead of `q8_0`, four times. Several cards share one file:

| Cards | File | Context | In use |
|---|---|---:|---:|
| two cards with 16 GB each | `Q8_0` | 65,536 | 29.5 GB |
| two cards with 16 GB each | `32GB_256k_q8` | 131,072 | 28.0 GB |
| two cards with 16 GB each | `24GB_256k_q4` | 262,144 | 26.0 GB |
| four cards with 16 GB each | `Q8_0` | 262,144 | 40.8 GB |

- `-np 1`: one chat at a time, with the whole context. By default four chats share it, and each takes another 150 MB.
- `-fitt 128`: fill the card up to 128 MB. By default llama.cpp keeps 1 GB free, on top of what other programs take, and moves layers to main memory for that. These files leave little more than that free, so a screen or another program on the card can be enough. Without `-fitt`, `32GB_256k_q8` left 1 of 66 layers in main memory even on an empty card with 32 GB here, and wrote 51 instead of 61 tokens per second.
- `-ctk q8_0 -ctv q8_0`: keeps the context in 8 bit, as the file name says; `q4_0` in 4 bit. `-ctkd` and `-ctvd` do the same for the context of the prediction head.
- `--spec-type draft-mtp`: the prediction head of the model (MTP), which every file here carries, guesses tokens ahead, and the model checks every guess: 1.2 to 2.2 times as fast on average here, see Measured speed. The quality stays the same; where two words are almost equally likely, the wording can differ.
- Images: llama.cpp loads the image part only when asked. Add `--mmproj-url https://huggingface.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM/resolve/main/image/mmproj-Qwen3.8-27B-F16.gguf`. It takes 0.86 GB and some working memory on the card, so use the file for a longer context: `24GB_128k_q8` with `-c 65536` takes 21.5 GB with it.
- Several cards: llama.cpp computes one card after the other. With equal cards, `--split-mode tensor` lets them work at the same time, which can be faster; llama.cpp calls it experimental, so try it without `--spec-type` first.

**Ollama:** start the server with `OLLAMA_CONTEXT_LENGTH=32768` and `OLLAMA_KV_CACHE_TYPE=q8_0` (`q4_0` for a file that ends in q4); both apply to every model. Then `ollama run hf.co/rapidmark-app/Qwen3.8-27B-GGUF-by-VRAM:Qwen3.8-27B-IQ4_XS-16GB_32k_q8.gguf`. Ollama loads the image part as well, so take the file for a longer context than the one you set.

**LM Studio:** the files are listed by name. In the load settings, set the context length and the K and V cache quantization to the type at the end of the name, `q8_0` or `q4_0`.

## How fast on your card

How fast each file writes, in tokens per second: with an empty context, and with a full one.

| Cards with 12 GB | `12GB_32k_q8` | `12GB_64k_q4` |
|---|---:|---:|
| RTX 5070 | 36\*, full 33\* | 36\*, full 33\* |
| RTX 4070 | 30\*, full 27\* | 30\*, full 27\* |
| RTX 3060 12GB | 19\*, full 17\* | 19\*, full 17\* |
| M4 10-core (24 GB shared) | 6.1\*, full 5.5\* | 6.1\*, full 5.5\* |

| Cards with 16 GB | `16GB_32k_q8` | `16GB_64k_q4` | `16GB_128k_q4` |
|---|---:|---:|---:|
| RTX 5080 | 46\*, full 42\* | 46\*, full 42\* | 46\*, full 40\* |
| RTX 5070 Ti | 42\*, full 39\* | 42\*, full 39\* | 41\*, full 36\* |
| RTX 5060 Ti 16GB | 22\*, full 21\* | 22\*, full 21\* | 22\*, full 19\* |
| RTX 4070 Ti SUPER | 34\*, full 31\* | 34\*, full 31\* | 34\*, full 29\* |
| RTX 4060 Ti 16GB | 16\*, full 14\* | 16\*, full 14\* | 16\*, full 14\* |
| RX 9070 XT | 37\*, full 34\* | 37\*, full 34\* | 38\*, full 33\* |

| Cards with 20 GB | `RM-Q4_K_M`, 65,536 tokens | `RM-Q4_K_M`, 131,072 tokens |
|---|---:|---:|
| RX 7900 XT | 31\*, full 27\* | 31\*, full 27\* |

| Cards with 24 GB | `24GB_64k_q8` | `24GB_128k_q8` | `24GB_256k_q4` |
|---|---:|---:|---:|
| RTX 4090 | 36\*, full 33\* | 40\*, full 33\* | 40\*, full 32\* |
| RTX 3090 | 31\*, full 28\* | 34\*, full 28\* | 34\*, full 27\* |
| RX 7900 XTX | 31\*, full 28\* | 34\*, full 27\* | 34\*, full 27\* |

| Cards with 32 GB | `Q8_0`, 131,072 tokens | `32GB_256k_q8` |
|---|---:|---:|
| RTX 5090 | 49\*, full 42\* | 56\*, full 41\* |
| AI PRO R9700 | 21\*, full 18\* | 25\*, full 18\* |
| Ryzen AI Max+ 395 (128 GB shared) | 7.8\*, full 6.6\* | 9.1\*, full 6.4\* |
| DGX Spark (128 GB shared) | 8.7\*, full 7.4\* | 10\*, full 7.3\* |
| M4 Pro 20-core (48 GB shared) | 7.5\*, full 6.3\* | 8.6\*, full 6.0\* |
| M4 Max 40-core (64 GB shared) | 15\*, full 12\* | 17\*, full 12\* |
| M5 Pro 20-core (48 GB shared) | 9.7\*, full 8.3\* | 11\*, full 8.2\* |
| M5 Max 40-core (64 GB shared) | 19\*, full 16\* | 22\*, full 16\* |

\* Computed, not measured: from the datasheet of the card and the time llama.cpp needs to start its kernels, with the calculator of rapidmark.app (data of 2026-12-27); AMD cards with Vulkan. One request at a time, without speculative decoding. An estimate: a real program can be somewhat slower or faster. Other cards, several cards, a longer context: [rapidmark.app/can-i-run-it](https://rapidmark.app/can-i-run-it/?model=qwen3-8-27b).

## Measured speed

Tokens per second, writing / reading, measured with `llama-bench`: 64 tokens written, a prompt of 512 read, with an empty context and without speculative decoding. Mean of 3 repetitions, their standard deviation is at most 1 % when writing and 5 % when reading.

| File | gfx1201 | gfx906 | gfx1151 | 2 x gfx906 |
|---|---:|---:|---:|---:|
| `12GB_32k_q8` | 46.6 / 1228 | 22.2 / 217 | 19.6 / 266 | 23.6 / 237 |
| `16GB_32k_q8` | 37.6 / 1251 | 27.5 / 238 | 15.0 / 442 | 27.2 / 254 |
| `16GB_128k_q4` | 39.5 / 1232 | 23.0 / 234 | 16.3 / 371 | 23.6 / 248 |
| `RM-Q4_K_M` | 34.3 / 1203 | – | 13.3 / 422 | 27.0 / 223 |
| `24GB_64k_q8` | 27.3 / 1020 | – | 10.0 / 378 | 24.4 / 210 |
| `24GB_256k_q4` | 30.4 / 1115 | – | 11.6 / 407 | 26.6 / 203 |
| `Q8_0` | 22.2 / 1247 | – | 8.0 / 436 | 24.8 / 265 |
| `32GB_256k_q8` | 25.8 / 993 | – | 9.5 / 396 | 24.0 / 212 |

- gfx1201: AMD gfx1201, 64 compute units, Vulkan, driver Mesa 26.0.8, 2026-12-28
- gfx906: AMD gfx906, 60 compute units, Vulkan, driver Mesa 26.0.8, clock limited to 1372 MHz, 2026-12-29
- gfx1151: AMD gfx1151, 40 compute units, shared memory, Vulkan, driver Mesa 26.0.8, 2026-12-28
- 2 x gfx906: 2 x AMD gfx906, 60 compute units each, Vulkan, driver Mesa 26.0.8, clock limited to 1372 MHz, the faster of `--split-mode layer` and `tensor`: when writing, `tensor` for 6 of 8 files, 2026-12-29

With speculative decoding (`--spec-type draft-mtp`), one chat: tokens per second written over 8 questions, on average, and for the slowest and the fastest of them. 20 of 56 answers are word for word the same with and without it.

| Device | File | Without | With | Times as fast |
|---|---|---:|---:|---:|
| gfx1201 | `RM-Q4_K_M` | 33.8 | 61.8 (44.2 to 73.4) | 1.8 |
| gfx1201 | `32GB_256k_q8` | 25.6 | 51.1 (42.3 to 60.8) | 2.0 |
| gfx906 | `16GB_32k_q8` | 27.5 | 38.6 (30.5 to 46.0) | 1.4 |
| gfx1151 | `RM-Q4_K_M` | 12.9 | 25.9 (22.0 to 33.4) | 2.0 |
| gfx1151 | `32GB_256k_q8` | 9.2 | 20.0 (16.0 to 23.8) | 2.2 |
| 2 x gfx906 | `RM-Q4_K_M` | 26.9 | 32.4 (27.3 to 37.5) | 1.2 |
| 2 x gfx906 | `32GB_256k_q8` | 20.9 | 24.7 (19.6 to 29.9) | 1.2 |

## What the mix gains

Which standard mixes a file lies between, by what goes on the card: the largest that needs no more memory, and the next larger one. They were made with the same importance matrix and measured the same way. They are not offered here, except `Q8_0`. The file made here is closer to the original than the one that needs no more memory in 6 of 6 cases. For `12GB_32k_q8` there is none: every standard mix made here needs more memory. 2 are even closer than the next larger one.

| File | On the card | KL divergence | Standard mix, same size or smaller | Standard mix, next larger |
|---|---:|---:|---|---|
| `12GB_32k_q8` | 9.22 GB | 0.118 | – | `IQ2_M`, 9.39 GB: 0.164 |
| `16GB_32k_q8` | 13.22 GB | 0.0193 | `Q3_K_M`, 12.31 GB: 0.0486 | `IQ4_XS`, 13.86 GB: 0.0177 |
| `16GB_128k_q4` | 11.96 GB | 0.0363 | `IQ3_M`, 11.63 GB: 0.0597 | `Q3_K_M`, 12.31 GB: 0.0486 |
| `RM-Q4_K_M` | 15.18 GB | 0.0101 | `Q4_K_M`, 15.18 GB: 0.0134 | `Q5_K_S`, 16.86 GB: 0.00522 |
| `24GB_64k_q8` | 20.10 GB | 0.00184 | `Q6_K`, 19.92 GB: 0.00212 | `Q8_0`, 25.79 GB: 0.000770 |
| `24GB_256k_q4` | 17.57 GB | 0.00378 | `Q5_K_M`, 17.48 GB: 0.00449 | `Q6_K`, 19.92 GB: 0.00212 |
| `32GB_256k_q8` | 21.32 GB | 0.00146 | `Q6_K`, 19.92 GB: 0.00212 | `Q8_0`, 25.79 GB: 0.000770 |

llama.cpp can also choose the types by itself (`llama-quantize --target-size`). Compared with a file it made for the same memory, `16GB_128k_q4` is 16 % closer to the original on prose and 5 % closer on answers. On AMD gfx1201 and gfx906 with Vulkan it writes between 1 % slower and 2 % faster and reads up to 5 % faster.

## How the files were made

- **Original:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at commit `37561816e66b`, 51.77 GB.
- **Changes:** converted from safetensors to GGUF and quantized with [llama.cpp](https://github.com/ggml-org/llama.cpp) b13724. No further training. Vocabulary, chat template and structure are those of the original, which is checked for every file, and llama.cpp splits 17 sample texts and chats into the same tokens as the original tokenizer.
- **Importance matrix:** from `calibration.txt` in this repository, 730 kB in 385 blocks of 512 tokens: pages of rapidmark.app in eight languages and source code of its client, plus answers the original model itself, run in 8 bit, wrote to our own questions (`questions.json`). The copy here leaves out 23 lines that describe our own test computers.
- **Mix:** First it was measured how much precision each part of the model needs. The tensors were sorted into 21 groups by kind and depth. One group at a time was packed in Q3_K with everything else in 8 bit, and the deviation from the original measured on 72 blocks of 512 tokens from the calibration text. Then every tensor gets the type with which the file reaches its size at the smallest total deviation. Small tensors that steer the layers stay in 8 bit. Two rules come on top. The two inputs of the feed-forward part share a type, because llama.cpp then computes them in one faster step, on NVIDIA cards and, when writing, on AMD cards with ROCm. And types without a fast path on NVIDIA or AMD cards are left out.
- **Rounding:** `llama-quantize` keeps the error of every single weight small. What is left still adds up along a row of the matrix and shifts an output by the same amount for every token. So in `12GB_32k_q8`, `12GB_64k_q4`, `16GB_32k_q8`, `16GB_64k_q4` and `16GB_128k_q4` 0.5 % of the weights, those that lay almost halfway between two steps, were rounded the other way until that shift is gone. The average inputs this needs come from `imatrix.gguf` and, for the first token, on which many models put much of their attention, from `imatrix-first-token.gguf`. These files are therefore not byte for byte those of `llama-quantize`.
- **Measured** with the tools of the same version of llama.cpp. The deviation of every file from the original was measured on the same device, AMD gfx1201, 64 compute units. The sums of the output layer were kept in 32 bit. On cards with RDNA 4 and Vulkan, llama.cpp as released keeps them in 16 bit when that layer is packed in Q4_K or Q5_K: there the KL divergence of `12GB_32k_q8`, `16GB_32k_q8` and `16GB_128k_q4` is 1 to 7 % higher, that of the other files is the same. Each type of graphics card rounds in its own way: on AMD gfx906, 60 compute units, the KL divergence of four of them was between 1 % lower and 1 % higher. If two files differ by less than that, the order may be the other way round on your card. The error after ± comes from groups of neighbouring text blocks, not from single tokens, which depend on each other. The raw results are in `measurements/`.

## Check it yourself

Checksums are in `SHA256SUMS`. The deviation of a file from the original:

```sh
llama-perplexity -m original-16-bit.gguf -f wiki.test.raw -c 512 --kl-divergence-base original.kld
llama-perplexity -m Qwen3.8-27B-IQ4_XS-16GB_32k_q8.gguf -c 512 --kl-divergence-base original.kld --kl-divergence
```

<details><summary>All values</summary>

| File | Mean KL divergence | Median | 99 % | 99.9 % | Same top token | Perplexity |
|---|---:|---:|---:|---:|---:|---:|
| `12GB_32k_q8` | 0.1181 ± 0.0048 | 0.0565 | 1.17 | 3.46 | 85.31 % | 7.301 |
| `12GB_64k_q4` | 0.1181 ± 0.0048 | 0.0565 | 1.17 | 3.46 | 85.31 % | 7.301 |
| `16GB_32k_q8` | 0.01928 ± 0.00056 | 0.00873 | 0.193 | 0.686 | 93.86 % | 6.868 |
| `16GB_64k_q4` | 0.01928 ± 0.00056 | 0.00873 | 0.193 | 0.686 | 93.86 % | 6.868 |
| `16GB_128k_q4` | 0.0363 ± 0.0012 | 0.0157 | 0.348 | 1.10 | 91.64 % | 6.957 |
| `RM-Q4_K_M` | 0.01006 ± 0.00032 | 0.00405 | 0.102 | 0.367 | 95.56 % | 6.819 |
| `24GB_64k_q8` | 0.001839 ± 0.000076 | 0.000745 | 0.0185 | 0.0792 | 98.06 % | 6.791 |
| `24GB_128k_q8` | 0.00378 ± 0.00012 | 0.00164 | 0.0379 | 0.146 | 97.24 % | 6.791 |
| `24GB_256k_q4` | 0.00378 ± 0.00012 | 0.00164 | 0.0379 | 0.146 | 97.24 % | 6.791 |
| `Q8_0` | 0.000770 ± 0.000042 | 0.000328 | 0.00715 | 0.0330 | 98.80 % | 6.791 |
| `32GB_256k_q8` | 0.001463 ± 0.000054 | 0.000580 | 0.0143 | 0.0690 | 98.33 % | 6.789 |

Perplexity of the original in 16 bit: 6.786. Measured against itself it has a KL divergence of 0.00000500 and the same top token in 99.97 % of the cases: that much comes from the way the tool stores the predictions.

KL divergence and same top token by text. Prose says little about chats, so every file is also measured on what the model itself writes.

| File | Prose | Answers |
|---|---:|---:|
| `12GB_32k_q8` | 0.118, 85.3 % | 0.0847, 88.7 % |
| `12GB_64k_q4` | 0.118, 85.3 % | 0.0847, 88.7 % |
| `16GB_32k_q8` | 0.0193, 93.9 % | 0.0139, 95.3 % |
| `16GB_64k_q4` | 0.0193, 93.9 % | 0.0139, 95.3 % |
| `16GB_128k_q4` | 0.0363, 91.6 % | 0.0285, 93.3 % |
| `RM-Q4_K_M` | 0.0101, 95.6 % | 0.00768, 96.5 % |
| `24GB_64k_q8` | 0.00184, 98.1 % | 0.00129, 98.5 % |
| `24GB_128k_q8` | 0.00378, 97.2 % | 0.00278, 97.7 % |
| `24GB_256k_q4` | 0.00378, 97.2 % | 0.00278, 97.7 % |
| `Q8_0` | 0.000770, 98.8 % | 0.000587, 98.9 % |
| `32GB_256k_q8` | 0.00146, 98.3 % | 0.00103, 98.7 % |

**Prose:** WikiText-2 raw, test set, 51,000 tokens. **Answers:** forty questions that were not used to make the files and the answers of the original model to them: code, mathematics, everyday tasks, fifteen languages (`evaluation.txt`), 14,535 tokens.

</details>

<details><summary>What the rounding gains</summary>

After `llama-quantize`, `12GB_32k_q8`, `12GB_64k_q4`, `16GB_32k_q8`, `16GB_64k_q4` and `16GB_128k_q4` get one more step: 0.5 % of the weights are rounded the other way, chosen so that the average error of every output cancels. Size, types and speed stay the same. Measured without and with this step:

| File | Text | KL divergence without it | KL divergence with it | Difference |
|---|---|---:|---:|---:|
| `Q2_K` | Prose | 0.147 | 0.147 | -0.3 ± 0.3 % |
| `Q2_K` | Answers | 0.118 | 0.116 | -1.6 ± 0.4 % |
| `16GB_128k_q4` | Prose | 0.0363 | 0.0363 | +0.0 ± 0.3 % |
| `16GB_128k_q4` | Answers | 0.0289 | 0.0285 | -1.3 ± 0.6 % |
| `Q3_K_M` | Prose | 0.0516 | 0.0486 | -5.7 ± 0.5 % |
| `Q3_K_M` | Answers | 0.0405 | 0.0353 | -13.0 ± 1.1 % |
| `Q4_K_M` | Prose | 0.0134 | 0.0132 | -1.3 ± 0.6 % |
| `Q4_K_M` | Answers | 0.0102 | 0.0100 | -2.1 ± 0.7 % |

The other files are exactly as `llama-quantize` writes them.

</details>

## License

Apache License 2.0, see `LICENSE`: the license file of the original. Not affiliated with or endorsed by Alibaba Cloud.
