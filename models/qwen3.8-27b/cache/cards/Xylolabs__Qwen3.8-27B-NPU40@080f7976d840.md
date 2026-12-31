---
license: other
license_name: xylolabs-proprietary-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - npu40
  - n40pack
  - npu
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
<h1>Qwen3.8-27B-NPU40</h1>
</div>

These files hold the text decoder of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, compiled for a PCIe NPU card with [xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler).
They still use the previous container layout, so npu40-rt can load them only after converted copies replace them in this repository.

| File | Precision | Size |
| --- | --- | ---: |
| `qwen38_27b_w4w6a16o16_global8.n40pack` | 4-bit and 6-bit weights and 16-bit activations | 18.61 GB |

## License

The compiled files and texts are under the [Xylolabs Proprietary License 1.0](LICENSE). The original model stays under [Apache 2.0](LICENSE-ORIGINAL). Packaged by Jiyong Youn (hletrd), Xylolabs Inc.; see [NOTICE](NOTICE).
