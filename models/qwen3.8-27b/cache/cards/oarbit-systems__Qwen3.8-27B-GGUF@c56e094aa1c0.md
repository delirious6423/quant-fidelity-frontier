---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
quantized_by: oarbit-systems
tags:
  - gguf
  - llama.cpp
  - q8_0
---

# Qwen3.8-27B-GGUF

A `Q8_0` GGUF conversion of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), published so the conversion does not have to be repeated on every machine that needs it.

The weights are unmodified. Nothing here is fine-tuned, merged or re-trained — this is the upstream model at a pinned revision, quantised and nothing else.

## Files

| File | Size | Quantisation |
| :-- | --: | :-- |
| `Qwen3.8-27B-Q8_0.gguf` | 29,047,079,136 bytes | `Q8_0` |

## Checksums

```
sha256 (file)          58fb488848c5983bab918cdb1e00fc901df9a8ba1679a95102e1dc2131a1325d
sha256 (tensor data)   275628e61d18ff07c10709b7798852bddd8feb7a26bb6e2604a71de24b39fb44
sha256 (chat template) af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375
```

Three digests, because they answer different questions. The first covers the whole file and is what a download is checked against. The second covers the tensor data alone, so a file digest that moves while this one holds says the packaging changed and not a single weight — a distinction one checksum cannot make. The third covers the embedded chat template, which is the part that silently changes how the model behaves when a toolchain moves underneath it.

## What the conversion did

The base model was taken at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` and converted with llama.cpp `b13597-cbaade73f` and `transformers` 5.27.1. Both versions are recorded because both write the file: the tokenizer is read through `transformers`, so that library's output lands in the GGUF's metadata block, and an unpinned install makes the weights reproducible and the file carrying them not. The same inputs have been converted on two llama.cpp builds 45 commits apart, `b13597-cbaade73f` and `b13642-b580dc116`, and produced a byte-identical file from both.

Three things changed between the safetensors and this file.

**Every tensor was quantised to `Q8_0`**, which stores weights as 8-bit integers in blocks of 32 with one scale each — roughly half the size of the bf16 original, for a quality cost small enough that it is usually treated as a reference rather than a compromise.

**The vision tower was dropped.** The base model is a language model with a vision encoder, and the conversion writes the language model alone. What remains is 770 tensors — 767 transformer blocks, the token embeddings, the output norm and the output head — and no visual projector. **This GGUF is text-only and will not accept images.** A multimodal build would need the projector exported separately as an `mmproj` file, which is not published here.

**The tokenizer and the chat template were embedded** in the metadata block, which is what makes a GGUF self-contained: there is no `tokenizer.json` or `config.json` to ship beside it. The token list is padded to the model's embedding width of 248,320 entries, above the 248,044 real tokens, so the trailing entries are placeholders rather than vocabulary.

## Serving

Needs a single card with 48 GB of VRAM — roughly 29 GB of weights plus the KV cache. One card rather than two: a 29 GB model split across 2×24 GB has to shard.

```bash
llama-server --model Qwen3.8-27B-Q8_0.gguf \
  --parallel 4 --cont-batching --reasoning off
```

`--reasoning off` matters more than it looks. With thinking enabled the chat template prepends a reasoning-effort instruction **to the system turn**, so the model answers under a system prompt it was not given. That is invisible in the response text and surfaces as changed behaviour rather than as an error, which makes it worth setting deliberately rather than discovering.

## Licence

Apache 2.0, inherited from the base model, whose `LICENSE` is included here unchanged. Quantised and republished with no other modification.
