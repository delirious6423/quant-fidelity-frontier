---
base_model: Qwen/Qwen3.8-27B
tags:
  - gguf
  - mtp
  - speculative-decoding
  - llama.cpp
  - qwen3.8
  - 2-bit
  - voidball
  - luculent
license: apache-2.0
---

# Qwen3.8-27B-MTP-GGUF (Official 2-Bit & 3-Bit MTP Builds)

Clean, official-weight **Multi-Token Prediction (MTP)** 2-bit & 3-bit GGUF builds of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), quantized by **Luculent Technology** with the native **`blk.64.*` MTP draft head preserved** (`Q8_0` for `IQ2_*` builds so draft acceptance stays sharp).

Built for running `27B`-class reasoning on **12 GB–16 GB consumer GPUs** with `--spec-type draft-mtp --spec-draft-n-max 2` (~1.4×–2× faster decode with zero quality loss).

## Available Files

| File | Quant | Size | MTP Head (`blk.64.*`) | Recommended VRAM |
| --- | :---: | :---: | :---: | :---: |
| `Qwen3.8-27B-MTP-IQ2_XXS.gguf` | `IQ2_XXS` | `9.34 GB` | `Q8_0` preserved | 12 GB (most headroom) |
| `Qwen3.8-27B-MTP-IQ2_XS.gguf` | `IQ2_XS` | `9.95 GB` | `Q8_0` preserved | 12 GB (balanced) |
| `Qwen3.8-27B-MTP-IQ3_XS.gguf` | `IQ3_XS` | `12.62 GB` | `Q8_0` preserved | 16 GB (3-bit sweet spot) |

## Quickstart (`llama.cpp`)

```bash
./llama-server \
  -m Qwen3.8-27B-MTP-IQ2_XS.gguf \
  -ngl 99 -c 32768 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

## Run Inside VoidBall (Recommended)

These builds are tested and designed to run inside **[VoidBall](https://github.com/Luculent-Technology/VoidBall-Cybernetic-AGI-System)** — Luculent Technology's standalone, single-port **10-Layer Cybernetic AGI Control Stack** (`L1`–`L10`) featuring:
- **Self-Steering (`L4`/`L7`):** Escalating archetype review boards (`1-single` → `3-low` → `5-medium` → `10-x-high`) before halting back to the owner
- **SuperGenius Memory (`L9`):** Bounded RAM hot pool + SQLite WAL/FTS5 persistent memory
- **Hard-NO Safety Net & `SealedMode` (`L10`):** OS-enforced containment with no Docker daemon required

**Download the VoidBall AGI stack on GitHub:** https://github.com/Luculent-Technology/VoidBall-Cybernetic-AGI-System

---
<sub>Published by [Luculent Technology](https://github.com/Luculent-Technology/VoidBall-Cybernetic-AGI-System). Base model weights © Qwen Team under Apache 2.0.</sub>
