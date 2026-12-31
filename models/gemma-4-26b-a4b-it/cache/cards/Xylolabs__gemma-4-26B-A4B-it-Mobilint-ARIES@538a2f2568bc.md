---
license: other
license_name: xylolabs-proprietary-1.0
license_link: LICENSE
base_model:
  - google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - mobilint
  - aries
  - mla100
  - npu
  - mxqpack
  - quantized
  - gemma4
  - moe
---
<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>
<h1>gemma-4-26B-A4B-it-Mobilint-ARIES</h1>
</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/gemma-4-26b-a4b-it-mobilint-aries/)

`.mxqpack` build of the text model of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) (`4d7ae4984b`) for the Mobilint ARIES (MLA100), with 4-bit and 6-bit experts, 6-bit attention and 16-bit activations.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-Mobilint-ARIES with mblt-open-runtime. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

Requires [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) `v0.2.0` or later and `aries-rt` from [mblt-open-runtime](https://github.com/XylolabsInc/mblt-open-runtime) `v0.10.0` or later. Install that version on Linux x86-64:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/mblt-open-runtime/v0.10.0/scripts/install.sh | bash -s -- --prebuilt --version v0.10.0
export PATH="$HOME/.local/bin:$PATH"
```

Then download the pack and run it:

```sh
hf download Xylolabs/gemma-4-26B-A4B-it-Mobilint-ARIES --local-dir gemma-4-26b-a4b-it-aries

aries-rt pack-llm gemma-4-26b-a4b-it-aries/gemma-4-26b-a4b-it-mla100.mxqpack \
  --chat --prompt "What is the capital of France? Answer in one word." --max-tokens 512
```

It answers directly; `--thought-stub false` turns thinking on.

## Accuracy and speed

| File | Size | NPU DRAM | KL, WikiText-2 / chat | Top-1 | Decode | First token | Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemma-4-26b-a4b-it-mla100.mxqpack` | 18.01 GB | 15.79 GiB | 0.5023 / 0.3203 | 77.7% / 87.5% | 10.14 tok/s | 2.7 s | 19.5 W |

KL is against the FP32 original on 256 tokens (lower is better). Speed is for 512 generated tokens after a 128-token prompt with the card in a USB4 dock, and power covers decode only. Details: [BENCHMARKS.md](BENCHMARKS.md) · [CSV](accuracy-by-size.csv) · [MANIFEST](MANIFEST).

## License and trademarks

The compiled files and texts are under the [Xylolabs Proprietary License 1.0](LICENSE). The original model stays under [Apache 2.0](LICENSE-ORIGINAL). Packaged by Jiyong Youn (hletrd), Xylolabs Inc.; see [NOTICE](NOTICE).

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
