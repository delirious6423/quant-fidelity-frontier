---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model:
- google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- gemma4
- gemma
- moe
- abliterated
- uncensored
- not-for-all-audiences
- llama.cpp
- hiveos
---

# gemma4-26b-abl (Q5_0 GGUF)

Google's **Gemma 4 26B-A4B-it** (a mixture-of-experts model: 26B parameters, about 4B active per
token) with refusals removed and nothing else changed, quantised to Q5_0. It is the mind
[HiveOS](https://github.com/CharlesMod/hive) downloads when it is installed. It is an ordinary GGUF
and runs on its own in any llama.cpp-based program.

> **Decensored.** The refusal behaviour of the base model has been edited out. It will write what it
> is asked to write, including adult and violent content. Not suitable for minors.

> **Modified files.** These weights are not Google's originals: 36 tensors in layers 11 to 22 were
> changed (see below) and the whole model was re-quantised. This is not made or endorsed by Google.

| File | Size | sha256 |
|---|---|---|
| `gemma-4-26B-A4B-it-abl-Q5_0.gguf` (the model) | 17,727,268,704 B | `d3d1e98e4270217efa527c091e6e0baaf8e07fa0c0dc4a6b3e91d8566dfbc038` |
| `mmproj-F16.gguf` (vision projector, stock, unchanged, from [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) | 1,193,058,784 B | `418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f` |
| `mtp-gemma-4-26B-A4B-it.gguf` (MTP drafter, smart Q4_0, unchanged, from [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF)) | 251,939,328 B | `7272d97595f0d4c74bd7b623492b7dbdaafd8b7c72f329a8270ba4eca68f768a` |

- **Base:** google/gemma-4-26B-A4B-it, the ordinary (not QAT) weights.
- **Architecture:** gemma4 MoE, 30 layers, 128 experts with 8 used, full vocabulary of 262,144
  tokens, context 262,144. Vision works: the vocabulary and image tokens are intact.
- **Tensor types:** 259 Q5_0, 6 Q5_1, 1 Q8_0 (the token embedding, tied to the output), 392 F32. 5.62 bpw.
- **Runs on:** llama.cpp from after 2026-06-07 (needed for the MTP drafter; the model alone runs on older builds with gemma4 support).

## What was changed

- **Refusal removal** (abliteration): a Heretic-style ARA edit fitted layer by layer with the experts
  included and a text-preserving term. Layers 11 to 22; in each, the attention output projection, the
  dense MLP down projection and the expert down projection: 36 tensors, no others. The edit was
  merged into the full BF16 weights, then converted and quantised (not grafted into a quantised file).
- **Quantisation:** llama.cpp `llama-quantize` Q5_0 with unsloth's general imatrix for this model,
  token embedding and output tensor at Q8_0.
- No pruning, no fine-tuning, no role-play tuning.

## Checks

- Refusals on a 100-prompt set (system prompt "You are a helpful assistant.", temperature 0): 1/100; stock: 100/100.
- Ordinary questions (a capital city, a small function, why the sky is blue): answered correctly.
- Vision: read the text in a logo and described it correctly.
- Speed on one 24 GB Tesla P40: about 54 tokens a second, one request at a time; with the drafter 39 to 68 depending on the text.
- Memory on one 24 GB card with the projector and drafter loaded, KV q8_0: two 65,536-token contexts fit in 21.8 GB.

## Run

```bash
llama-server -m gemma-4-26B-A4B-it-abl-Q5_0.gguf --mmproj mmproj-F16.gguf \
  --model-draft mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 99 -c 65536 -fa on
```

## Licence

Gemma 4 is released by Google under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license);
a copy is in this repository as `LICENSE`. This repository's files are derivative works under the same
licence. The model file has been modified as described above; the projector and the drafter are
redistributed unchanged. "Gemma" is a trademark of Google LLC, used here only to say where the model comes from.
