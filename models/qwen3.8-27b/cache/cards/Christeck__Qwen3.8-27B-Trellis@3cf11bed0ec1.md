---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
language:
- en
- es
pipeline_tag: text-generation
tags:
- gguf
- trellis
- exl3
- metal
- apple-silicon
- qwen3.5
---

# Qwen3.8-27B-Trellis

**Qwen3.8-27B re-packed with the Trellis EXL3-family quantizer — ~3.0 bits per weight, built for Apple Silicon.** 11.6 GB. Christeck Lab, November 2026.

> **Requires the metal-trellis engine.** These weights use the Trellis (EXL3-family) tensor format and decode correctly only with [metal-trellis](https://github.com/Christeck-AI/metal-trellis) — a llama.cpp fork with Trellis/EXL3 support for Metal. Stock llama.cpp will load the file but will **not** decode it correctly.

## Files

| File | Size | Contents |
|---|---|---|
| `Qwen3.8-27B-Trellis.gguf` | 11,634,729,280 B (11.6 GB) | The model. GGUF v3, 1,668 tensors |

Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Qwen3.5 family, dense, multimodal base). License: Apache 2.0, as recorded in the file header.

## Method

The weights were quantized with the Trellis encoder (`conversion/exl3.py`, EXL3 family, exllamav3 v1.x):

- **~3.0 bits per weight**, codebook `mcg`, calibration 250 × 2048 rows
- Embeddings stored at higher precision (Q8_0 in the GGUF); scales and norms in FP32
- GGUF header tensor mix: 401 Trellis tiles · 105 Q8_0 · 1,162 FP32
- Source: the EXL3-quantized safetensors (`TrellisMLX3.8-27`), repacked into a GGUF container — the same weights, a different container

## Verification (measured, Apple M1 Max · 64 GB, 19 Nov 2026)

Clean-bench Step 5 (llama-metal fork vs the Q8_0 control):

- Numerical gates pass (mul1 judges K=2..5, max error 7.2e-06)
- **Output 100% token-identical to the Q8_0 control** — 128 tokens × 3 runs
- Context window tested: 32,768
- Throughput from that step (2.7 tok/s) predates the optimized decoder and is not representative of current speed

The sibling MoE pack, [Qwen3.5-35B-A3B-Trellis](https://huggingface.co/Christeck/Qwen3.5-35B-A3B-Trellis), scored **75% (45/60) on CT-bench-mini** (60 programming tasks) on 23 Nov 2026.

## Usage

```bash
# with the metal-trellis engine (llama.cpp fork, Metal backend)
llama-cli -m Qwen3.8-27B-Trellis.gguf -c 32768
```

## Credits

Quantization and packing: Christeck Lab (Christian Leyva), November 2026. Base model by Qwen (Alibaba). Engine: [metal-trellis](https://github.com/Christeck-AI/metal-trellis).

---

## Español

**Qwen3.8-27B re-empaquetado con el cuantizador Trellis (familia EXL3): ~3.0 bits por peso, hecho para Apple Silicon.** 11.6 GB. Christeck Lab, noviembre de 2026.

> **Necesita el motor metal-trellis.** Estos pesos usan el formato tensorial Trellis (familia EXL3) y solo se decodifican bien con [metal-trellis](https://github.com/Christeck-AI/metal-trellis), un fork de llama.cpp con soporte Trellis/EXL3 para Metal. El llama.cpp estándar carga el archivo pero **no** lo decodifica bien.

**Método:** cuantización EXL3, ~3.0 bits por peso, codebook `mcg`, calibración 250 × 2048; embeddings en Q8_0, escalas y normas en FP32. Fuente: los safetensors ya cuantizados EXL3 (`TrellisMLX3.8-27`), re-empaquetados en GGUF.

**Verificación (M1 Max · 64 GB, 19-nov-2026):** las puertas numéricas pasan (jueces mul1 K=2..5, error máx. 7.2e-06); **salida 100% token-idéntica al control Q8_0** (128 tokens × 3 corridas); contexto probado 32,768. El pack hermano MoE ([Qwen3.5-35B-A3B-Trellis](https://huggingface.co/Christeck/Qwen3.5-35B-A3B-Trellis)) sacó **75% (45/60) en CT-bench-mini** el 23-nov-2026.

Modelo base: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). Licencia: Apache 2.0.
