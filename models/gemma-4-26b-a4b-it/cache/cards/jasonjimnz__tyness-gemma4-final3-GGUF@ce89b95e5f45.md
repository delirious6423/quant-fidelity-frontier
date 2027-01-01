---
license: gemma
base_model: google/gemma-4-26B-A4B-it
tags: [tyness, legal, spanish, gemma4, gguf, q8_0, q4_k_m]
---

# tyness-gemma4-final3 — GGUF (Q8_0 y Q4_K_M)

`tyness-gemma4-final3` (Gemma 4 26B-A4B + LoRA de Tyness Brev final3, mergeado) convertido a
GGUF con llama.cpp: **Q8_0** (8 bit) y **Q4_K_M** (4 bit). El modelo en safetensors está en
https://huggingface.co/jasonjimnz/tyness-gemma4-final3 y el adaptador LoRA original en
https://huggingface.co/jasonjimnz/tyness-gemma4-final3-lora

| Fichero | Cuantización | Uso |
|---|---|---|
| `tyness-gemma4-final3-Q8_0.gguf` | Q8_0 (8-bit) | máxima fidelidad |
| `tyness-gemma4-final3-Q4_K_M.gguf` | Q4_K_M (4-bit) | más ligero |

Uso con llama.cpp / llama-server: `llama-server -m tyness-gemma4-final3-Q8_0.gguf`
(chat template de Gemma 4 incluida en el GGUF). Entrenado con 2 949 pares sintéticos legales
(español, BOE) de Tyness Brev final3; 1 época, lr 1.5e-4, seq 1024, loss 1.6973.
