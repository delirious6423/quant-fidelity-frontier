---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
  - radiance
  - exl3
  - gf2
---

# Qwen3.8-27B — GF2 EXL3-V3 build archive

Development builds behind the published GF2 containers
[`qwen3.8-27b-gf2-exl3-v3-tiny`](https://huggingface.co/Dyluhn/qwen3.8-27b-gf2-exl3-v3-tiny) (3.99 bpw) and
[`qwen3.8-27b-gf2-exl3-v3-nano`](https://huggingface.co/Dyluhn/qwen3.8-27b-gf2-exl3-v3-nano) (2.99 bpw).
Use those two for serving. This repo keeps the intermediate parts so a container can be rebuilt or varied.

| Path | What it is |
|---|---|
| `qwen3.8-27b-gf2-3bpw.rad`, `qwen3.8-27b-gf2-4bpw.rad` | Earlier single-file radiance containers at 3 and 4 bpw |
| `qwen3.8-27b-gf2-3bpw-pareto.rad`, `qwen3.8-27b-gf2-4bpw-pareto.rad` | Alternative 3 and 4 bpw containers |
| `qwen3.8-27b-gf2-3bpw/`, `qwen3.8-27b-gf2-4bpw/` | Quantised trunk bodies (EXL3-V3 GF2 shards) with their bit plans and reports |
| `qwen3.8-27b-gf2-3bpw-spectral/`, `qwen3.8-27b-gf2-4bpw-spectral/` | Spectral variants of the two bodies, with their radiance KLD readouts |
| `qwen3.8-27b-gf2-emb-*` | GF2-coded `embed_tokens` at K = 2.0 to 3.5, with and without the R16 rotation |
| `qwen3.8-27b-gf2-lmhead-*` | GF2-coded `lm_head` variants (K / q at 3.5 to 4.5, with and without R16) |

Running any of these needs the `gf2` EXL3-V3 radiance plugins
([Dyluhn/radiance `gf2-v3-q27`](https://github.com/Dyluhn/radiance/tree/gf2-v3-q27)).
