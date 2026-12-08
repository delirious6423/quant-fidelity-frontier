---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- cybersecurity
- red-team
- abliterated
---

# Qwen3.8-27B — CYBER-R3c (GGUF)

Locally-built cybersecurity GGUF quant of Qwen3.8-27B (CYBER-R3c), with an embedded MTP draft head for self-speculative decoding. For **authorized security research / red-team** use.

- **Arch:** Qwen3.8 27B dense; embedded MTP head.
- **File:** `Qwen3.8-27B-CYBER-R3c.gguf` (~19 GiB).

## License
Apache-2.0, inherited from the base model [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

## Run (llama.cpp)
```bash
llama-server -m Qwen3.8-27B-CYBER-R3c.gguf -c 131072 -fa on -ngl 99
```

_Published 2026-12-07._
