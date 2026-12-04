---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: openvino
pipeline_tag: text-generation
tags:
- openvino
- int4
- text-generation
---

# Qwen3.8-27B int4 (OpenVINO IR)

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) converted to OpenVINO IR with int4 weight compression.

- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- Format: OpenVINO IR (`openvino_model.xml` / `.bin`) with OpenVINO tokenizer and detokenizer models
- Weights in the `.bin`: int4 9.03 GiB, int8 6.99 GiB
- Text only: the language model of the image+text checkpoint (`qwen3_5_text`, `Qwen3_5ForCausalLM`); the vision tower and the MTP weights are not included

## Quantization recipe

NNCF data-free weight compression, read from the IR's `rt_info` (`openvino_model.xml`):

| setting | value |
|---|---|
| mode | `int4_sym` (symmetric int4) |
| group_size | 64 |
| ratio | 0.8 (about 80% of the compressible weights int4, the rest in the backup precision, picked by `weight_quantization_error`) |
| backup_mode | `int8_sym` |
| all_layers | False: the embedding and the output head stay in the backup precision (int8_sym) |
| awq / scale_estimation / gptq / lora_correction | False (no calibration dataset) |
| ignored_scope | none |

Exported in two steps to fit in memory: optimum-intel's fp16 export of the text-only checkpoint, then
`nncf.compress_weights` on that IR with the settings above. Exported this way, NNCF also compressed the rotary
`inv_freq` and the 48 Gated DeltaNet `conv1d` weights to int8; those were then put back in f32 (the rotary values
from the config, the conv1d weights from the base checkpoint), as a one-step export keeps them. The IR's `rt_info`
also sets `KV_CACHE_PRECISION=f16`.

Tool versions (from `rt_info`): OpenVINO 2026.4.1, NNCF 3.3.0, optimum-intel 2.3.0 (fp16 export step), transformers 5.15.1, PyTorch 2.15.0+cpu.

## Run it with OpenVINO GenAI (CPU)

```bash
pip install openvino-genai==2026.4.1 huggingface_hub
```

```python
import huggingface_hub as hf
import openvino_genai as ov_genai

path = hf.snapshot_download("pawanpaudel93/Qwen3.8-27B-int4-ov")
pipe = ov_genai.LLMPipeline(path, "CPU")
print(pipe.generate("What is OpenVINO?", max_new_tokens=256))
```

## Use in the Cascadia Web Playground

The Cascadia Web Playground runs this model on the GPU in the browser through the OpenVINO VULKAN plugin
([openvino-vulkan-plugin](https://github.com/pawanpaudel93/openvino-vulkan-plugin)).

## License

Apache-2.0, the license of the base model [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). The export folder had no
LICENSE or NOTICE file of its own; see the base repository for the license text.
