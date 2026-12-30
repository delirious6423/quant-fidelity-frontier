---
license: other
license_name: xylolabs-proprietary-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - mobilint
  - aries
  - mla100
  - npu
  - mxqpack
  - quantized
  - qwen
  - qwen3_8
  - gdn
---
<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>
<h1>Qwen3.8-27B-Mobilint-ARIES</h1>
</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/qwen3.8-27b-mobilint-aries/) and [XylolabsInc/mblt-open-suite](https://github.com/XylolabsInc/mblt-open-suite)

`.mxqpack` build of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) (`37561816e6`) for the Mobilint ARIES (MLA100), with 4-bit and 6-bit weights and 16-bit activations. It holds the text part only and takes no pictures.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Qwen3.8-27B-Mobilint-ARIES with mblt-open-runtime. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

Requires [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) and `aries-rt` from [mblt-open-runtime](https://github.com/XylolabsInc/mblt-open-runtime) `v0.4.1` or later.

```sh
hf download Xylolabs/Qwen3.8-27B-Mobilint-ARIES --local-dir qwen3.8-27b-aries

aries-rt pack-llm qwen3.8-27b-aries/qwen38_27b_w4w6a16o16_global8.mxqpack --max-tokens 512 \
  --prompt $'<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
```

The prompt above is the model's chat format written out.

## Accuracy and speed

| File | Size | NPU DRAM | KL, WikiText-2 / chat | Top-1 | Decode | First token | Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen38_27b_w4w6a16o16_global8.mxqpack` | 18.61 GB | 14.81 GiB | 0.0209 / 0.0385 | 93.0% / 91.0% | 3.60 tok/s | 3120 ms | 24.8 W |

KL is against the FP32 original on 256 tokens (lower is better). Speed is for 128 generated tokens after a 128-token prompt, and power covers decode only. Details: [BENCHMARKS.md](BENCHMARKS.md) · [CSV](accuracy-by-size.csv) · [MANIFEST](MANIFEST).

## License and trademarks

The compiled files and texts are under the [Xylolabs Proprietary License 1.0](LICENSE). The original model stays under [Apache 2.0](LICENSE-ORIGINAL). Packaged by Jiyong Youn (hletrd), Xylolabs Inc.; see [NOTICE](NOTICE).

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
