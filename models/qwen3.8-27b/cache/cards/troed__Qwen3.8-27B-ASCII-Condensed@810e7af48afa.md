---
license: apache-2.0
base_model:
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - gguf
  - qwen3
  - long-context
  - vocabulary-pruning
  - speculative-decoding
  - dflash2
  - llama.cpp
---

# Qwen3.8-27B-ASCII-Condensed

Qwen3.8-27B with a condensed ASCII-only vocabulary and a matching DFlash2 draft model. Meant to be used together with [troed/llama.cpp-adaptive-kv-streaming](https://github.com/troed/llama.cpp-adaptive-kv-streaming), a fork of [Raymond's KV streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming).

- vocabulary reduced from 248,320 to 129,006 rows in the embedding and output head
- the freed VRAM becomes KV cache: a 200K context on a 16 GB GPU, or the full 256K with a larger fitted arena
- no retraining: surviving weights are bit-identical to the sources below

The fork's streaming arena supports both attached MTP and the DFlash2 sidecar; DFlash2 + ngram is the recommended drafter and decodes 1.17-1.74x the MTP5 + ngram rate at 40k-160k context (full tables and methodology: [the fork README](https://github.com/troed/llama.cpp-adaptive-kv-streaming/blob/fuss/README.md#drafter-configurations-dflash2--ngram-recommended-and-mtp5--ngram)). The DFlash2 sidecar also runs on standard llama.cpp: DFlash2 support is merged upstream.

## Files

| File | Size | Role |
| --- | --- | --- |
| `Qwen3.8-27B-ASCII-Condensed-IQ4_XS-3.84bpw.gguf` | 11.4 GiB | target model |
| `Qwen3.8-27B-ASCII-Condensed-DFlash2-Q2_K_S-MIX.gguf` | 511 MiB | DFlash2 draft model (load with `md =`) |

## How the files were made

### Target

Created from [byteshape/Qwen3.8-27B-GGUF](https://huggingface.co/byteshape/Qwen3.8-27B-GGUF) (its `Qwen3.8-27B-IQ4_XS-3.84bpw.gguf`) using [bsaleh03's ASCII-Condensed-prune-tools](https://github.com/bsaleh03/ASCII-Condensed-prune-tools). The vocab rows were gathered directly in quantized space and the tokenizer was rewritten to match, so every surviving weight is bit-identical to the source: no dequantization, no requantization, no retraining.

### Draft

Created from the original [HermiHg/Qwen3.8-27B-DFlash2-Q2_K_S-MIX-GGUF](https://huggingface.co/HermiHg/Qwen3.8-27B-DFlash2-Q2_K_S-MIX-GGUF), with the same condensation applied to the draft's vocab tensors and tokenizer. No weights were changed beyond the row subset.

## Requirements

A build of [troed/llama.cpp-adaptive-kv-streaming](https://github.com/troed/llama.cpp-adaptive-kv-streaming):

```sh
cmake -B build -DGGML_NATIVE=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=ON -DGGML_CUDA_FA_QUANTS=q5_1-q5_1
cmake --build build --config Release -j
```

> Compile the kernels for the KV types you run: native KV-stream attention needs the K-V pair kernel plus a same-type kernel for each side. For the recommended Q5_1 K / Q5_1 V that is just `q5_1-q5_1`; add pair entries for any other cache type you intend to run. A missing kernel silently falls back to the F16 conversion path, and long streaming decodes then die at the prefill to decode transition ([Required FlashAttention kernels](https://github.com/troed/llama.cpp-adaptive-kv-streaming/blob/fuss/README.md#required-flashattention-kernels)).

The files are standard GGUFs and load in any recent llama.cpp, but the streaming-arena settings (`kv-stream-arena-mib`, `recurrent-rollback`) need the fork. Set `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` to allow a small VRAM overshoot; set `GGML_CUDA_DISABLE_GRAPHS=1` if spurious OOMs appear.

## Usage

```sh
hf download troed/Qwen3.8-27B-ASCII-Condensed --local-dir models
```

Config for the fork's `llama-server` (local paths adjusted). This is the recommended DFlash2 + ngram preset from [the fork README](https://github.com/troed/llama.cpp-adaptive-kv-streaming/blob/fuss/README.md):

```ini
[Qwen3.8-27B]
spec-type = ngram-simple,draft-dflash
spec-draft-sampling = probabilistic
spec-draft-n-max = 4
spec-draft-p-min = 0.0
device-draft = CUDA0
n-gpu-layers-draft = all
# Matching DFlash2 sidecar
md = Qwen3.8-27B-ASCII-Condensed-DFlash2-Q2_K_S-MIX.gguf
# If all 16GB are available to the model, else lower this value
kv-stream-arena-mib = 3584
recurrent-rollback = compact
# Any suitable template
chat-template-file = chat_template_qwen3.8.jinja
m = Qwen3.8-27B-ASCII-Condensed-IQ4_XS-3.84bpw.gguf
ctx-size = 200192
n-gpu-layers = 99
batch-size = 256
ubatch-size = 256
cache-type-k = q5_1
cache-type-v = q5_1
fit = off
parallel = 1
temp = 1.0
top-p = 0.95
top-k = 20
min-p = 0.0
presence-penalty = 0.0
repeat-penalty = 1.0
reasoning = on
reasoning-preserve = on
# Original GGUF-converted mmproj
mmproj = Qwen3.8-mmproj-BF16.gguf
load-mode = none
flash-attn = on
```

The GGUF declares 256K positions. Running the full 262144 context needs a correspondingly larger fitted arena (3840 MiB on the 16 GB 5060 Ti): set `ctx-size = 262144` and re-fit `kv-stream-arena-mib`.

`chat-template-file` is any Qwen 3.8 jinja chat template. No mmproj is provided here; use e.g. the one from [byteshape/Qwen3.8-27B-GGUF](https://huggingface.co/byteshape/Qwen3.8-27B-GGUF) (`mmproj-bf16.gguf`).

### Alternative: MTP5 + ngram (no sidecar file)

If you do not want to load the DFlash2 sidecar, the embedded MTP head works on the same arena. It needs the larger 4096 MiB arena and `recurrent-rollback = ram`, and decodes slower (see the note above). Same as the primary config, except:

```ini
spec-type = ngram-simple,draft-mtp
spec-draft-n-max = 5
spec-draft-p-min = 0.8
kv-stream-arena-mib = 4096
recurrent-rollback = ram
```

and without the `md =` line or its `# Matching DFlash2 sidecar` comment.

## Performance

On an RTX 5060 Ti 16 GB + 96 GB DDR5, measured 2026-11-30, DFlash2 + ngram (the config above) against MTP5 + ngram on the same target and KV:

| Context | Decode, DFlash2 + ngram (t/s) | Decode, MTP5 + ngram (t/s) | Prefill (t/s) |
| --- | ---: | ---: | ---: |
| 40k | 36.06 | 30.81 | ~840 |
| 80k | 38.39 | 25.99 | ~690 |
| 120k | 28.69 | 22.04 | ~590 |
| 160k | 27.93 | 16.06 | ~510 |

DFlash2 is ahead at every depth: 1.17x-1.74x, and prefill is 1-4% faster on the same target file. Full tables and methodology: [the fork README](https://github.com/troed/llama.cpp-adaptive-kv-streaming/blob/fuss/README.md#drafter-configurations-dflash2--ngram-recommended-and-mtp5--ngram).

Full setup walkthrough (the blog's Qwen section predates this setup — use the config above): [16 GB VRAM llama-server configs](https://blog.troed.se/projects/llama-server-16gb-vram-configs/).

## Language support

The vocabulary is ASCII only. The 256 byte-level fallback tokens are always kept, so non-ASCII text still decodes correctly, it just costs more tokens per character. If you need Latin-extended, Greek, currency or box-drawing characters, re-run the [prune tools](https://github.com/bsaleh03/ASCII-Condensed-prune-tools) with a wider policy.

## Credits

- [Qwen](https://huggingface.co/Qwen) for Qwen3.8-27B
- [Raymond Huang](https://github.com/RaymondHuang210129) for the KV cache streaming work
- [ByteShape](https://huggingface.co/byteshape/Qwen3.8-27B-GGUF) for the IQ4_XS-3.84bpw quantization (weights unaltered)
- [bsaleh03](https://github.com/bsaleh03/ASCII-Condensed-prune-tools) for the vocabulary pruning tools
- [HermiHg](https://huggingface.co/HermiHg/Qwen3.8-27B-DFlash2-Q2_K_S-MIX-GGUF) for the Q2_K_S-MIX DFlash2 draft (weights unaltered)

Licensed under Apache-2.0, inherited from the base model.