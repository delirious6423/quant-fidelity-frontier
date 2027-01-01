---
license: other
license_name: xylolabs-proprietary-1.0
license_link: LICENSE
base_model:
  - google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - npu40
  - n40pack
  - npu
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
<h1>gemma-4-26B-A4B-it-NPU40</h1>
</div>

These files hold the text decoder of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, compiled for a PCIe NPU card with [xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler).
[xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime) v0.16.0 or later loads them.

| File | Precision | Size |
| --- | --- | ---: |
| `gemma-4-26b-a4b-it-npu40.n40pack` | 4-bit and 6-bit experts, 6-bit attention and 16-bit activations | 18.01 GB |

## License

The compiled files and texts are under the [Xylolabs Proprietary License 1.0](LICENSE). The original model stays under [Apache 2.0](LICENSE-ORIGINAL). Packaged by Jiyong Youn (hletrd), Xylolabs Inc.; see [NOTICE](NOTICE).
