---
maker: Google
summary: Google's 26B mixture-of-experts model. Not tested by us yet.
context: 256k
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model:
  - google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - tool-use
  - reasoning
  - radiance
  - rad
  - speculative-decoding
  - quantized
---

# Gemma 4 26B-A4B for Sarissio

A `.rad` build of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) with its drafter, for [Sarissio](https://sarissio.com) or the [Radiance](https://codeberg.org/StillDeadcode/radiance) engine.

## Run it

```bash
# on your Sarissio server
sarissio pull gemma4-26b-a4b
```

## License

Apache-2.0, see `LICENSE` and the [Gemma 4 license page](https://ai.google.dev/gemma/docs/gemma_4_license). Base models: [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it), [z-lab/gemma-4-26B-A4B-it-DFlash](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash). This build is not made or endorsed by their makers.
