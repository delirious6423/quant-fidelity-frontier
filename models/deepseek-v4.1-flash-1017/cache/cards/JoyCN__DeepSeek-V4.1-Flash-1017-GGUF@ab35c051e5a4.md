---
license: mit
pipeline_tag: image-text-to-text
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash-1017
  - unsloth/DeepSeek-V4.1-Flash-1017-GGUF
base_model_relation: quantized
tags:
  - deepseek
  - deepseek_v41
  - gguf
  - unsloth
  - llama-cpp
---

# DeepSeek-V4.1-Flash-1017-GGUF (`UD-Q2_K_XL` + DSpark Q8_0/BF16 + Vision)

A curated mirror of the **`UD-Q2_K_XL`** quantization subset from [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (originally quantized from [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)), packaged for convenient download without pulling multi-terabyte unused quantizations.

## Included Files (~352.25 GB total)

- `UD-Q2_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf` .. `00007-of-00007.gguf` (`334.79 GB`, includes built-in `Q5_K` Engram shard 7)
- `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (`7.98 GB`, default root DSpark speculative decoding drafter, auto-discovered by `llama.cpp`)
- `dspark/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf` (`8.51 GB`, optional bit-exact BF16 DSpark speculative decoding drafter)
- `dspark/README.md`
- `mmproj-BF16.gguf` (`0.97 GB`, BF16 multimodal vision projector)

All weights are server-side byte-identical copies of [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF).

## Usage & Documentation

Please refer to the upstream [Unsloth DeepSeek-V4.1-Flash Guide](https://unsloth.ai/docs/models/deepseek-v4.1-flash) and [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) for model details, benchmarks, and inference instructions.

## License

This repository and the model weights are licensed under the [MIT License](LICENSE), following the upstream [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) and [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) repositories.
