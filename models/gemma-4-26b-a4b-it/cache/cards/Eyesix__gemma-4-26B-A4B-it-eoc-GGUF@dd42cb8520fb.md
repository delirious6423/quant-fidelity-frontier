---
base_model: google/gemma-4-26B-A4B-it
library_name: gguf
license: apache-2.0
pipeline_tag: text-generation
tags:
- gguf
- gemma4
- llama.cpp
- ollama
---

# Gemma 4 26B A4B It — EoC GGUF (`gemma-4-26B-A4B-it-eoc.gguf`)

Compact GGUF build of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).

The ambition of the EoC series is to make capable open-weight models practical on everyday consumer hardware—such as a 16 GB unified-memory system—by substantially shrinking memory footprint while preserving day-to-day capability.

*(For an even smaller minimum-footprint build, see the companion [`gemma-4-26B-A4B-it-eoc-min-GGUF`](https://huggingface.co/Eyesix/gemma-4-26B-A4B-it-eoc-min-GGUF) repository.)*

## File

| Filename | Size |
| :--- | ---: |
| `gemma-4-26B-A4B-it-eoc.gguf` | 10.70 GB (10,699.3 MB) |

## Usage

**llama.cpp:**
```bash
llama-cli -m gemma-4-26B-A4B-it-eoc.gguf -ngl 99 -fa on -p "Hello!"
```

**Ollama:**
```bash
ollama run hf.co/Eyesix/gemma-4-26B-A4B-it-eoc-GGUF
```

## License

Derived from Google's `google/gemma-4-26B-A4B-it` and redistributed under the original [Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license) / Apache-2.0 metadata.
