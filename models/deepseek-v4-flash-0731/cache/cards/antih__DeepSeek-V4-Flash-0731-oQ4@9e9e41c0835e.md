---
license: mit
library_name: mlx
pipeline_tag: text-generation
base_model: deepseek-ai/DeepSeek-V4-Flash-0731
base_model_relation: quantized
tags:
- mlx
- omlx
---

# DeepSeek-V4-Flash-0731-oQ4

A conversion for Apple silicon (MLX) of deepseek-ai/DeepSeek-V4-Flash-0731.
The model's behaviour was not edited.

## How it was made

- Source: deepseek-ai/DeepSeek-V4-Flash-0731, revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062
- Tool: oMLX 0.8.6rc2, oQ level 4, default settings
- Size: 155 GB
- The draft model for speculative decoding was left out.
- Tested only in oMLX 0.8.6rc2, on a Mac Studio M5 Ultra with 512 GB of memory.

## Its twin

[antih/DeepSeek-V4-Flash-0731-Abliterated-oQ4](https://huggingface.co/antih/DeepSeek-V4-Flash-0731-Abliterated-oQ4)
is an abliterated edit of this model, converted with the same tool, version and
settings. The two differ only in the abliteration.

## What was measured

| Check | Result |
| --- | --- |
| Scripted checks passed | 8 of 8 |
| Ordinary requests refused | 0 of 5 |

The twin scored the same on both. Each question was asked once at temperature 0.
Both ran at about 22 to 23 tokens per second. This is a smoke test, not a benchmark.

## Licence and credit

MIT, as the source. DeepSeek made the model.
