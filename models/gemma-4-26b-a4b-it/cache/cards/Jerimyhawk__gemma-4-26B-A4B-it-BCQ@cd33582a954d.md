---
base_model: google/gemma-4-26B-A4B-it
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
pipeline_tag: text-generation
tags:
- bcq
- xcoal
- quantized
- preonstar
- p36
- amd-bc250
- vulkan
- gemma4
base_model_relation: quantized
---

# gemma-4-26B-A4B-it-BCQ

BCQ quantization of [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) by google (commit `4d7ae4984b`) for the AMD BC-250.
This is an unofficial conversion, not made or endorsed by the authors of the source model.

**Quantized with [BCQ by Trecto](https://github.com/Trecto34/bcq-quant).** BCQ is not GGUF: it runs only in
[PreonStar](https://github.com/Trecto34/PreonStar).

Read the [source model card](https://huggingface.co/google/gemma-4-26B-A4B-it) for intended use, limitations and safety notes. They apply here too.

| | |
|---|---|
| GPU-resident weights | 11.01 GiB |
| Size target | 11 GiB |
| bcq-quant | [`9eed3f58f5`](https://github.com/Trecto34/bcq-quant/commit/9eed3f58f57fe48bc2ca0760c78f077324cc222e) plus an unofficial Gemma 4 patch |
| PreonStar tools | [`b815e18707`](https://github.com/Trecto34/PreonStar/commit/b815e18707a99e4b4c11139a0cf3ed6c3cd06dbb) plus an unofficial Gemma 4 patch |

## Run it

```sh
git clone https://github.com/Trecto34/PreonStar.git && cd PreonStar && git checkout b815e18707
hf download Jerimyhawk/gemma-4-26B-A4B-it-BCQ --local-dir ../gemma-4-26B-A4B-it-BCQ
git apply --exclude='*.md' ../gemma-4-26B-A4B-it-BCQ/PreonStar-gemma4.patch && make
./p36-server --vulkan -m ../gemma-4-26B-A4B-it-BCQ --ctx 32768 --port 8080
```

Text only: PreonStar does not run this model's vision encoder, so it is not included. PreonStar does not support Gemma 4 yet, so the commands above add it with `PreonStar-gemma4.patch` from this repo. The patch is an unofficial change to PreonStar (AGPL-3.0), not made or endorsed by its author. When it was written, it had been tested only on a software Vulkan driver.

Based on [PreonStar by Trecto (Adan de Oliveira)](https://github.com/Trecto34/PreonStar). [BCQ quant format and quantizer by Trecto (Adan de Oliveira)](https://github.com/Trecto34/bcq-quant).

## Quality

KL divergence from the BF16 source over its top 64 tokens on held-out text, measured in PyTorch right after GPTQ and
before the output head was bucketed. Lower is better.

| | KLD | top-1 agreement |
|---|---:|---:|
| **all** | **0.9154** | **76.1%** |

Calibrated on text from bcq-quant's `corpus` command, re-tokenized for Gemma 4, not on the unpublished `cal4a` set behind Trecto's own releases,
so these figures are not directly comparable with those cards. This pack was converted automatically and has not been
speed-tested or checked on a BC-250.

## License

Same as the source model. The weights were changed: they are quantized. All credit for
the model goes to its authors.
