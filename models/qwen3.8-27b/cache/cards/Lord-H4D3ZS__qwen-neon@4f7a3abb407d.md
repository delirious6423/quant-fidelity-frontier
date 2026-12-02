---
base_model: Qwen/Qwen3.8-27B
tags: [qwen, gguf, coder, neon]
license: apache-2.0
---

# Lord-H4D3ZS/qwen-neon

Qwen3.8-27B unified LoRA-merged coder build (GGUF). For **authorized** security research, CTF, and DFIR only.

**Abliteration.** Not abliterated. This is the plain fine-tune; for the decensored build use `Lord-H4D3ZS/qwen-neon-abliterated`.

## Files
- `qwen27b-unified-lora.gguf` (0.32 GB)

```bash
llama-server -m qwen27b-unified-lora.gguf -c 8192 -ngl 99 --jinja
```
