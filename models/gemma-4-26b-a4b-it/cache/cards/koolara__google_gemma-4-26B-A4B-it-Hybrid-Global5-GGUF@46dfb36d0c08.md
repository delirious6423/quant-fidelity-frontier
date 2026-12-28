---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- gemma-4
- moe
- 26B
- hybrid
- hybrid-global5
- quantized
- image-text-to-text
- multimodal
- conversational
- reasoning
---

# google_gemma-4-26B-A4B-it — Hybrid-Global5 GGUF (Q6Dense + IQ4MoE)

A byte-exact **Hybrid-Global5** GGUF of **Google's vanilla Gemma 4 26B-A4B-it** — 14.92 GiB, 64K context, f16 KV, friendly to 8 GB laptop GPUs. It keeps every quality-critical tensor in 6/8-bit precision and moves only the routed experts of the 25 sliding-window layers to 4-bit, giving roughly **59–60 tok/s** decode in our 64K tests.

> This is an independent, unofficial application of Sunny's Hybrid-Global5 method to `google/gemma-4-26B-A4B-it`. It is not an official Sunny or Google release.

## Credits & special thanks

**The Hybrid-Global5 method, the tensor-splicing idea and the original toolkit belong to Sunny.** Huge thanks to Sunny for developing it, documenting it so thoroughly and sharing it with everyone:

- GitHub repository: [Sunny6938/boulesis-gemma4-moe-hybrid](https://github.com/Sunny6938/boulesis-gemma4-moe-hybrid)
- Hugging Face profile: [@Sunny6938](https://huggingface.co/Sunny6938)
- His pre-built reference hybrids: [Sunny6938/Boulesis-v2.1-26B-A4B-Hybrid-GGUF](https://huggingface.co/Sunny6938/Boulesis-v2.1-26B-A4B-Hybrid-GGUF)

This repository only applies his method to a different model. Please keep the credit to Sunny and link his repository if you share or build on this file.

Thanks also to:

- [Google DeepMind](https://deepmind.google/models/gemma/) — the Gemma 4 family and the `google/gemma-4-26B-A4B-it` model.
- [bartowski](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF) — the source imatrix `Q6_K` and `IQ4_XS` GGUFs used for the splice.
- The authors of the upstream components listed on the base model card.

## Files

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| [`google_gemma-4-26B-A4B-it.Hybrid-Global5-Q6Dense-IQ4MoE.gguf`](./google_gemma-4-26B-A4B-it.Hybrid-Global5-Q6Dense-IQ4MoE.gguf) | 14.92 GiB (16,023,076,480 bytes) | `e78c51946a761d6443bc487ca514579806cc3a3d71c9c3638464ab7c4f022e5d` |

GGUF v3, 658 tensors, alignment 32. Metadata (tokenizer, chat template, etc.) is copied verbatim from the source `Q6_K`.

## What is inside

The file is spliced byte-exactly from two GGUFs of the same Gemma 4 26B-A4B-it weights — nothing is re-quantized, so there is no generation loss from a second quantization pass. For `global5`, the routed experts of the 25 sliding-window layers come from the low-bit file; everything else, including the 5 global full-attention layers, comes from the high-bit file.

**High-precision source — [bartowski `Q6_K`](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/blob/main/google_gemma-4-26B-A4B-it-Q6_K.gguf): 608 tensors, 5.31 GiB**

- `token_embd` (tied output embedding), all 30 attention blocks (including the global tied `V=K` layers), shared FFN weights, routers, norms and all F32 scales;
- routed experts of the 5 global layers `blk.5, 11, 17, 23, 29` (`ffn_gate_up_exps` in Q6_K, `ffn_down_exps` in Q8_0);
- precision mix: **Q6_K 82, Q8_0 134, F32 392**. Attention weights are mixed Q8_0 (99) / Q6_K (16); shared FFN is Q6_K (60) + Q8_0 (30).

**Low-bit source — [bartowski `IQ4_XS`](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/blob/main/google_gemma-4-26B-A4B-it-IQ4_XS.gguf): 50 tensors, 9.60 GiB**

- routed experts of the 25 sliding-window layers: `ffn_gate_up_exps.weight` in IQ4_XS (25), `ffn_down_exps.weight` in IQ4_NL (25).

| Source | Tensors | Size | What comes from it |
| :--- | ---: | ---: | :--- |
| bartowski `Q6_K` | 608 | 5.31 GiB | attention, shared FFN, tied embedding, routers/norms/F32 scales, and global-layer routed experts |
| bartowski `IQ4_XS` | 50 | 9.60 GiB | routed experts of the 25 sliding-window layers |

Every tensor had its head and tail 64 KiB SHA-256 verified against the fetched source bytes during the build; the final file hash is in the table above. The full `Q6_K` source is 21.29 GiB and the `IQ4_XS` source is 13.23 GiB.

## Why Hybrid-Global5

1. **Speed on an 8 GB laptop GPU.** The full `Q6_K` is 21.29 GiB; Hybrid-Global5 is 14.92 GiB, so the model plus a useful `--moe-cache-mib` cache fits in 8 GB VRAM. We measured **~59–60 tok/s** decode on 512-token generations at 64K context on an RTX 3070 Laptop 8 GB.
2. **Quality where it matters.** Attention, tied embedding, shared FFN, routers, global layers and the routed experts of the 5 global layers stay in the high-bit source. Only the routed experts of the 25 sliding-window layers are 4-bit. The global layers — responsible for attention beyond the 1,024-token window — keep their high-precision weights.
3. **Long context without KV quantization.** The recommended setup keeps **f16 KV cache at 64K** (`--cache-type-k f16 --cache-type-v f16`). As Sunny notes in his repo, quantizing Gemma 4's KV cache to q8_0 erases most of the 6-bit quality gain while saving almost nothing. Gemma 4 26B-A4B natively supports up to 256K context; this hybrid was tested at 64K with f16 KV.
4. **Much smaller footprint.** 14.92 GiB versus **21.29 GiB** for `Q6_K` and **13.23 GiB** for the pure `IQ4_XS` source. It keeps high-bit attention/shared/global layers without carrying the 4-bit cost for all experts. The tied output/embedding stays at Q6_K.
5. **No re-quantization loss.** Tensor blocks are copied verbatim from the source GGUFs; there is no second quantization pass and no recomputation of scales. The result is deterministic and verifiable by hashing.
6. **Multimodal Gemma 4 stays multimodal.** Attach the vanilla Gemma 4 26B-A4B `mmproj` Q8_0 on the CPU (`--mmproj ... --no-mmproj-offload`) and the hybrid serves text + vision/video through the original projector. The `mmproj` is not included here — use e.g. the Q8_0 projector from [bartowski/google_gemma-4-26B-A4B-it-GGUF](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF).
7. **Drop-in GGUF for llama.cpp.** No custom runtime needed; just a llama.cpp build with `--cpu-moe` / `--moe-cache-mib` support (Sunny's repo targets build 13065+; this build was verified on build 13569).

## Measurement on this build

Test machine: RTX 3070 Laptop 8 GB, 64 GB RAM, Windows, llama.cpp b13569. Context 65,536, f16 KV, `--cpu-moe --moe-cache-mib 2944`, mmproj Q8_0 on CPU. Idle desktop baseline used ~181 MiB VRAM; with the model loaded, peak measured was **7,678 MiB used / ~341 MiB free**.

| Model | Size | Decode, tok/s | Context / KV | MoE cache | Peak VRAM |
| :--- | ---: | ---: | :--- | ---: | ---: |
| **Gemma 4 26B-A4B-it Hybrid-Global5 (this repo)** | **14.92 GiB** | **~59–60** (512-token gens) | 64K, f16 | 2944 MiB | 7,678 / 8,192 MiB |

Load time was ~5–6 s in the tested setup. The model loaded with `n_ctx=65536` and the multimodal projector active.

For reference, Sunny's published Boulesis benchmarks on an RTX 5050 Laptop 8 GB (a different model, same method) report **53.67 tok/s** decode for `hybrid-g5` vs **40.27 tok/s** for 6-bit, 406.69 vs 286.69 tok/s prefill, and a mean KLD of 0.039 vs the 6-bit reference (9.7171 vs 9.6691 PPL), closing 61.3% of the 6-bit vs 4-bit quality gap. See his [repo](https://github.com/Sunny6938/boulesis-gemma4-moe-hybrid) and [Boulesis hybrid card](https://huggingface.co/Sunny6938/Boulesis-v2.1-26B-A4B-Hybrid-GGUF) for the full methodology and tables.

> Perplexity/KLD were not measured for this specific Gemma 4 26B-A4B-it file; the numbers above are functional checks and speed measurements on this build, plus the method's published reference results. Your tok/s will depend on GPU, CPU, RAM and `--moe-cache-mib`.

## How to run

Requirements: recent [llama.cpp](https://github.com/ggml-org/llama.cpp) with `--cpu-moe` and `--moe-cache-mib` (build 13065+). Download the GGUF:

```bash
hf download koolara/google_gemma-4-26B-A4B-it-Hybrid-Global5-GGUF \
  google_gemma-4-26B-A4B-it.Hybrid-Global5-Q6Dense-IQ4MoE.gguf \
  --local-dir .
```

Example launch (tune threads / cache to your machine):

```bash
llama-server \
  --model google_gemma-4-26B-A4B-it.Hybrid-Global5-Q6Dense-IQ4MoE.gguf \
  --alias gemma4 \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 65536 \
  --gpu-layers 99 \
  --cpu-moe \
  --moe-cache-mib 2944 \
  --moe-cache-cpu-share 0.95 \
  --flash-attn on \
  --cache-type-k f16 --cache-type-v f16 \
  --parallel 1 \
  --batch-size 1024 --ubatch-size 512 \
  --threads 8 --threads-batch 14 \
  --prio 2 \
  --load-mode mmap \
  --cache-ram 0 \
  --jinja \
  --reasoning on --reasoning-budget 256 --no-reasoning-preserve \
  --temp 1.0 --top-k 64 --min-p 0.05 --top-p 0.95 --repeat-penalty 1.05 \
  --spec-type ngram-map-k4v \
  --fit off --metrics \
  --mmproj gemma-4-26B-A4B-it.mmproj-Q8_0.gguf --no-mmproj-offload
```

Notes:

- `--moe-cache-mib 2944` was tuned for an 8 GB RTX 3070 Laptop with 64K f16 KV and ~181 MiB idle VRAM baseline. Increase it if you have more VRAM; lower it (e.g. 2688 or 2560) if other applications use the discrete GPU.
- Keep `--cache-type-k f16 --cache-type-v f16`; do not switch KV to q8_0 if you care about quality.
- Google's Gemma 4 guide recommends the standardized sampling configuration **temperature=1.0, top_p=0.95, top_k=64**; the tested setup above uses those plus Min-P 0.05 and repeat penalty 1.05. Adjust to your preset.
- `--mmproj`/`--no-mmproj-offload` are optional — omit both if you only need text or don't have the vanilla Gemma 4 projector.
- `--reasoning-budget 256` matches the tested setup; adjust to your needs.

## Кратко по-русски

- **Google Gemma 4 26B-A4B-it Hybrid-Global5 (Q6Dense + IQ4MoE), 14.92 ГиБ** — 64K контекст, f16 KV, эксперты MoE в RAM, горячие в VRAM. Ванильная instruct-модель, без RP-файнтюна.
- **Метод и инструменты — Sunny:** [GitHub-репозиторий](https://github.com/Sunny6938/boulesis-gemma4-moe-hybrid), [профиль на Hugging Face](https://huggingface.co/Sunny6938). Огромная благодарность Sunny; это независимая сборка по его подходу, а не его официальный релиз.
- В высоком качестве (Q6_K/Q8_0/F32) остались attention, shared FFN, эмбеддинг, роутеры, нормы и эксперты 5 global-слоёв; в 4 бита переведены только эксперты 25 sliding-window-слоёв. Никакой повторной квантизации — байт-в-байт сплайс.
- Замер на RTX 3070 Laptop 8 ГБ (Windows, llama.cpp b13569, 64K f16, кэш MoE 2944 МиБ): **~59–60 ток/с**, пик VRAM 7678 МиБ / свободно ~341 МиБ.
- Зрение/видео: `mmproj` от ванильной Gemma 4 26B-A4B (Q8_0) на CPU через `--mmproj ... --no-mmproj-offload`; нативная архитектура поддерживает до 256K контекста.
- Благодарности [Google DeepMind](https://deepmind.google/models/gemma/) за Gemma 4 и [bartowski](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF) за исходные `Q6_K` и `IQ4_XS`.

## License, terms & safety

Gemma 4 and the source `Q6_K` / `IQ4_XS` quants are published under **Apache-2.0** with the Gemma 4 license terms — see [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license). This quant follows the same license. Use it within the applicable Gemma 4 / upstream terms. This repository is not affiliated with or endorsed by Sunny, Google DeepMind or bartowski.

## Related Hybrid-Global5 GGUFs by koolara

- [Gemma-4-Irrlicht-Untied-26B-A4B-Hybrid-Global5-GGUF](https://huggingface.co/koolara/Gemma-4-Irrlicht-Untied-26B-A4B-Hybrid-Global5-GGUF)
- [G4-MeroMero-26B-A4B-Hybrid-Global5-GGUF](https://huggingface.co/koolara/G4-MeroMero-26B-A4B-Hybrid-Global5-GGUF)
- [nbeerbower_Gemma4-Gutenberg-26B-A4B-Hybrid-Global5-GGUF](https://huggingface.co/koolara/nbeerbower_Gemma4-Gutenberg-26B-A4B-Hybrid-Global5-GGUF)
- [Kerberos-26B-A4B-Hybrid-Global5-GGUF](https://huggingface.co/koolara/Kerberos-26B-A4B-Hybrid-Global5-GGUF)
