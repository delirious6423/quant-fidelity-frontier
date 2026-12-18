---
base_model:
  - google/gemma-4-26B-A4B-it
license: other
license_name: gemma-4-license
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
tags:
  - gguf
  - llama.cpp
  - quantization
  - imatrix
  - moe
  - gemma4
  - vision
language:
  - multilingual
pipeline_tag: image-text-to-text
---

# Gemma-4-MINI-Q4K_IQ2_XXS (GGUF)

Selbst gebauter Mischungs-Quant von **google/gemma-4-26B-A4B-it** — abgespeckt für kleine GPUs
(Zielhardware: 4-GB-NVIDIA, RTX A2000 Laptop).

## DE — Deutsch

**Was das ist:** Gemma 4 26B A4B (MoE, 128 Experten, 8 aktiv pro Token, 30 Layer, SWA-Fenster 1024
im Muster 5:1, natives Kontextfenster 262 144, Vision) in einem gemischten GGUF-Quant:

| Anteil | Quant |
|---|---|
| Attention + Dense-FFN | Q4_K (einige Attention-Tensoren Q6_K) |
| MoE-Experten (gate_up + down) | angefragt IQ2_XXS, effektiv IQ2_XS / Q1_0 (60 Tensoren liefen im Fork-Quantizer auf Fallback) |
| Embeddings / LM-Head | Q8-Klasse-Anker |

**Bauprotokoll:**
1. Basis: `gemma-4-26B-A4B-it-Q8_0.gguf`
2. `llama-imatrix` mit **eigenem Korpus** (eigener Themen-Mix), CPU-Lauf
3. `llama-quantize` aus eigenem Fork mit `--tensor-type`-Regex: Grundtyp Q4_K, Experten
   `ffn_gate_up_exps`/`ffn_down_exps` = IQ2_XXS, `token_embd.weight` = Q8_0-Anker, `--allow-requantize`
4. Ergebnis: 10 052 036 352 Bytes, 9571 MiB Gewichte, **3,18 BPW**

**Gemessene Betriebsdaten (RTX A2000 4 GB, llama.cpp b13435):**
- Decode **30,4 t/s** (Median aus 6 warmen Läufen), Prefill **288 t/s**
- Bewährtes Rezept: ctx 12288, KV q4_0, `-fa on`, Reasoning low, DFlash2-Drafter
  (`oneiron-dev/gemma-4-26B-A4B-it-DFlash2-GGUF`, `--spec-draft-n-max 2`) → VRAM ~3,93/4 GB
- ctx 16384 lädt, crasht aber bei langen Prompts im `cudaGraphInstantiate` — 12288 ist die stabile Wand auf 4 GB
- MoE-Cache (`--moe-cache-mib`) bringt auf dieser Karte nichts (gemessen 21 vs 25 t/s)

**Hinweise:** Datei heißt „IQ2_XXS" nach dem angefragten Experten-Typ; tatsächlich enthalten sind
wegen Fallback-Quants des Quantizers IQ2_XS/Q1_0 für die Experten. Qualität entsprechend
aggressiv: gut als schneller Dienst mit Reasoning, kein Referenz-Coding-Quant.
Kein MTP/nextn-Block in dieser Datei (externer Drafter statt eingebauter Speculative-Decoding-Block).

## EN — English

Self-built mixed quant of **google/gemma-4-26B-A4B-it** (MoE: 128 experts, 8 active, 30 layers,
sliding-window 1024 in a 5:1 pattern, native context 262 144, vision), tuned to fit a 4 GB GPU.

**Build recipe:** started from the Q8_0 GGUF; `llama-imatrix` over a custom mixed-domain corpus;
`llama-quantize` from a patched fork with per-tensor overrides — base type Q4_K, MoE experts
(`ffn_gate_up_exps`/`ffn_down_exps`) requested as IQ2_XXS, `token_embd.weight` pinned to a Q8_0 anchor,
`--allow-requantize`. Result: 10 052 036 352 bytes, 9571 MiB of weights, **3.18 BPW**.
Note: 60 expert tensors fell back to IQ2_XS/Q1_0 in the quantizer, so the actual expert mix is
IQ2_XS/Q1_0 despite the file name. No MTP/nextn block is present — use an external drafter.

**Measured on RTX A2000 4 GB (llama.cpp b13435):** decode **30.4 t/s** (median of 6 warm runs),
prefill **288 t/s** at ctx 12288, KV q4_0, flash-attn on, reasoning effort low, with the DFlash2
drafter (`oneiron-dev/gemma-4-26B-A4B-it-DFlash2-GGUF`, `--spec-draft-n-max 2`) at ~3.93/4 GB VRAM.
ctx 16384 loads but crashes on long prompts inside `cudaGraphInstantiate`; 12288 is the stable wall
on 4 GB. An MoE GPU cache (`--moe-cache-mib`) measured *negative* on this rig (21 vs 25 t/s).

Quality is aggressive by design: a fast workhorse with reasoning, not a reference coding quant.

## License

Base model: Gemma 4 — https://ai.google.dev/gemma/docs/gemma_4_license (GGUF header declares apache-2.0
with the Gemma license link). This derivative carries the same base-model terms.
