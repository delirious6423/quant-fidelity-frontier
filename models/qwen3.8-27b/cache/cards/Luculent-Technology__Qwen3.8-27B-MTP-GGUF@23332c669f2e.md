---
base_model: Qwen/Qwen3.8-27B
tags:
  - gguf
  - mtp
  - speculative-decoding
  - llama.cpp
  - qwen3.8
  - 2-bit
  - 3-bit
  - voidball
  - luculent
license: apache-2.0
---

<div align="center">

<a href="https://luculent.dev/beta">
  <img src="https://raw.githubusercontent.com/Luculent-Technology/VoidBall-Secure-AI-Kernel/main/docs/assets/luculent-mark.svg" alt="Luculent" height="40" />
</a>

# Qwen3.8-27B-MTP-GGUF

**27B-class reasoning on a 12–16 GB card.** Official 2-bit & 3-bit MTP builds, made for [VoidBall](https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel).

<sub><a href="https://luculent.dev/beta">luculent.dev/beta</a> &nbsp;·&nbsp; <a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel">VoidBall on GitHub</a></sub>

</div>

---

Official **Multi-Token Prediction (MTP)** GGUF builds of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) by **Luculent Technology**, with the native **`blk.64.*` MTP draft head preserved in `Q8_0`** so speculative decoding stays sharp (~1.4×–2× faster decode).

## Available Builds

| Quant | Size | MTP Head | Best Fit |
| :---: | :---: | :---: | :---: |
| [`MTP IQ2_XXS`](https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ2_XXS.gguf) | `9.34 GB` | `Q8_0` | 12 GB — max headroom |
| [`MTP IQ2_XS`](https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ2_XS.gguf) | `9.95 GB` | `Q8_0` | 12 GB — balanced |
| [`MTP IQ3_XS`](https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ3_XS.gguf) | `12.62 GB` | `Q8_0` | 16 GB — 3-bit sweet spot |

## Quickstart

```bash
./llama-server \
  -m Qwen3.8-27B-MTP-IQ2_XS.gguf \
  -ngl 99 -c 32768 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

## Run Inside VoidBall

A raw model has no steering, brakes, or memory. **[VoidBall](https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel)** wraps it in a single-port, 10-layer secure AI kernel (`L1`–`L10`) with no Docker required.

<a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel">
  <img src="https://raw.githubusercontent.com/Luculent-Technology/VoidBall-Secure-AI-Kernel/main/docs/assets/voidball-l1-l10-car.svg" alt="VoidBall L1-L10 Secure AI Kernel" width="100%" />
</a>

- **Self-Steering & MoO Choir** (`L4`/`L7`/`L8`): Alpha-led archetype review boards that escalate before handing back to you
- **SuperGenius Memory** (`L9`): bounded RAM pool + persistent SQLite banks, exportable to Markdown
- **Hard-NO & SealedMode** (`L10`): pre-inference policy gate with OS-level containment
- **CLI + MCP server**: plugs into OpenCode or any MCP harness

```bash
pip install -e .
voidball serve --host 127.0.0.1 --port 8740
```

---

<div align="center">
<sub>Want the full stack? <a href="https://luculent.dev/beta">Join the Luculent beta</a>. &nbsp;·&nbsp; Base weights © Qwen Team (Apache 2.0).</sub>
</div>
