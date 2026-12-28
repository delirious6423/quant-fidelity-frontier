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

# Gemma 4 26B A4B It — EoC-Min GGUF (`gemma-4-26B-A4B-it-eoc-min.gguf`)

Compact GGUF build of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).

The ambition of the EoC-Min series is to push open-weight compression to the smallest viable memory footprint where coherent multi-domain generation still holds together on constrained local hardware.

*(For the balanced default build in this series, see the companion [`gemma-4-26B-A4B-it-eoc-GGUF`](https://huggingface.co/Eyesix/gemma-4-26B-A4B-it-eoc-GGUF) repository.)*

## File

| Filename | Size |
| :--- | ---: |
| `gemma-4-26B-A4B-it-eoc-min.gguf` | 8.23 GB (8,229.1 MB) |

## Usage

**llama.cpp:**
```bash
llama-cli -m gemma-4-26B-A4B-it-eoc-min.gguf -ngl 99 -fa on -p "Hello!"
```

**Ollama:**
```bash
ollama run hf.co/Eyesix/gemma-4-26B-A4B-it-eoc-min-GGUF
```

## License

Derived from Google's `google/gemma-4-26B-A4B-it` and redistributed under the original [Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license) / Apache-2.0 metadata.
