---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
tags:
- gguf
- llama.cpp
- multimodal
- mtp
- qwen
---

# Qwen3.8-27B-t56gu (dv64k MTP)

Custom llama.cpp build from my home lab, published so friends can try it.
Vision-capable (use the mmproj file for images) with a reduced-vocab MTP
draft (dv64k) for speculative decoding.

## Runtime requirements

Built for a patched llama.cpp runtime, not stock upstream:

- Fork: https://github.com/AlexSkellington/llama.cpp-pascal
- The dv64k MTP-draft build needs runtime `-lp45` or newer.
- Use the fork for full functionality (MTP speculative decoding, Pascal GPU optimizations).

## Files

| File | Size | What it is |
|---|---|---|
| `Qwen3.8-27B-t56gu-dv64k.gguf` | 15 GB | main model, dv64k MTP draft |
| `mmproj-Q8_0.gguf` | 597 MB | vision projector (Q8_0) |

Base model: `Qwen/Qwen3.8-27B` (apache-2.0). 27B, vision-capable.

## Download

```bash
pip install -U huggingface_hub
hf download Alex-CT/Qwen3.8-27B-t56gu-dv64k-GGUF --local-dir ./Qwen3.8
```

## License

Apache-2.0, matching the base model.
