---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: text-generation
tags:
  - gguf
  - jslite
---

# jsl-qwen38-27b

Qwen3.8-27B afinado para generar código JsLite. Cuantizado en Q4_K_M (16,7 GB).

## Uso

  En una instancia con RTX 5090 y Ubuntu 24.04:

  ```bash
  curl -fLO https://github.com/tilisoft-ssancheza/jsl-llama/releases/latest/download/instalar_llama.sh
  bash instalar_llama.sh
  ```

  El servidor queda en `127.0.0.1:18000`, con el alias Jump to bottom (ctrl+end) ↓
