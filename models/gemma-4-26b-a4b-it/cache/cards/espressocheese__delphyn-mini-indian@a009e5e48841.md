---
license: cc-by-nc-4.0
base_model: google/gemma-4-26B-A4B-it
datasets:
- espressocheese/delphyn-v0.2-data
tags:
- delphyn
- flipper-one
- v0.2
---
# Delphyn Mini Indian

Delphyn Mini Indian is a Delphyn v0.2 model for the Flipper One's Mini tier: a fine-tune of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it), with a long context (128K).

The v0.2 models call no tools. Whatever runs them searches the knowledge packs ([delphyn-rag](https://huggingface.co/datasets/espressocheese/delphyn-rag)) for each message and puts the best passages in it as a `<reference>` block of numbered passages; the models are trained to answer from them and cite them as [1], [2].

## v0.2

| Version | Branch | GGUF for llama.cpp |
|---|---|---|
| Full fine-tune (every weight trained) | [`v0.2-full`](https://huggingface.co/espressocheese/delphyn-mini-indian/tree/v0.2-full) | [delphyn-mini-indian-v0.2-full-Q4_K_S-attn6.gguf](https://huggingface.co/espressocheese/delphyn-mini-indian/resolve/v0.2-full/delphyn-mini-indian-v0.2-full-Q4_K_S-attn6.gguf) |

This branch also has the recommended version's GGUF, `delphyn-mini-indian-v0.2-Q4_K_S-attn6.gguf`.

```
hf download espressocheese/delphyn-mini-indian delphyn-mini-indian-v0.2-Q4_K_S-attn6.gguf --local-dir .
llama-cli -m delphyn-mini-indian-v0.2-Q4_K_S-attn6.gguf -cnv -c 8192 --repeat-penalty 1.1
```

Training data: [delphyn-v0.2-data](https://huggingface.co/datasets/espressocheese/delphyn-v0.2-data).

## License

The license is the base model's.
