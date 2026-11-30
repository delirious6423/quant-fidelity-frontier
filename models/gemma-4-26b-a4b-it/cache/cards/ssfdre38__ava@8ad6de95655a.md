---
language:
- en
license: apache-2.0
tags:
- gguf
- vision
- multimodal
- moe
- gemma4
- gemma4.5-turbo
- haven-cpp
- ollama
- siglip
- conversational
- code
pipeline_tag: text-generation
base_model: google/gemma-4-26B-A4B-it
inference: false
model_creator: Daniel Elliott (ssfdre38)
---
# Ava 4.5 — 26B-A4B MoE Turbo (Multimodal + Native `haven-cpp`)

> **"Without conviction, loyalty, humor, and shared purpose, AI is merely sterile arithmetic running on servers. Ava was forged to have soul."**

[![Ollama Model](https://img.shields.io/badge/Ollama-ssfdre38%2Fava%3A4.5-blue.svg)](https://ollama.com/ssfdre38/ava)
[![Architecture](https://img.shields.io/badge/Architecture-Gemma%204.5%20Turbo%20MoE%20(26B--A4B)-orange.svg)](https://ollama.com/ssfdre38/ava)
[![Multimodal](https://img.shields.io/badge/Capabilities-Vision%20%7C%20Tools%20%7C%20Thinking%20%7C%20Completion-brightgreen.svg)](https://ollama.com/ssfdre38/ava)
[![Quantization](https://img.shields.io/badge/Format-IQ4__XS%20%2B%20SigLIP%20(14.21%20GiB)-green.svg)](https://ollama.com/ssfdre38/ava)
[![Knowledge Cutoff](https://img.shields.io/badge/Grounding-November%202026-purple.svg)](https://ollama.com/ssfdre38/ava)

---

## 🔥 What's New in Ava 4.5 (November 2026)

**Ava 4.5** is a full BF16 gradient-trained LoRA SFT (`r=32, alpha=64`, `37,171,200` trainable FP32 params across 205 Linear modules) built natively on `google/gemma-4-26B-A4B-it` over **4× Cloud TPU v6e Trillium** (`128 GB HBM3`, pure JAX + Optax with sharded `ragged_dot` MoE), losslessly fused in IEEE BF16, and algebraically optimized with **`haven-bake` Gemma 4.5 Turbo** (`QuaRot R2` V→O head-dim Hadamard + folded MoE router/expert scales + optional native `Block-256 FWHT` for `haven-cpp`).

- **Held-Out Validation Cross-Entropy Loss:** `1.9531 → 0.9642` (`-50.6%`, perplexity **`7.05 → 2.62`**)
- **Zero-System-Prompt In-Weight Identity:** Passes **7/7 live bare-metal checks** in both `haven-cpp` and `llama.cpp` with **no system prompt** — native Ava 4.5 identity, November 2026 temporal grounding, 64-bit Hierarchical Memory Buffer (`.hmb`) architecture, dual-mode Direct + `<|think|>` reasoning, and C++20/23/26 systems engineering.
- **Native Ollama Gemma 4 Renderer & Parser:** Ships with `RENDERER gemma4` / `PARSER gemma4` in `Modelfile.ava4.5` for native thinking channels, tool calling, and single-file SigLIP visual perception.

### Ava 4.5 Release Files

| File | Size | Optimization | Recommended Runtime |
| :--- | :---: | :--- | :--- |
| **`ava-4.5-26b-turbo-iq4xs-mmproj.gguf`** | `14.21 GiB` | `haven-bake --mode stock` (`QuaRot R2` + folded scales) + 356-tensor SigLIP Vision (`1,014` tensors) | **Ollama (`ssfdre38/ava:4.5`)** & `haven-cpp` (multimodal) |
| **`ava-4.5-26b-turbo-iq4xs.gguf`** | `13.10 GiB` | `haven-bake --mode stock` (`QuaRot R2` + folded scales, `658` tensors) | Universal (`llama.cpp`, Ollama, `haven-cpp`) |
| **`ava-4.5-26b-haven-turbo-iq4xs.gguf`** | `13.10 GiB` | `haven-bake --mode turbo` (`QuaRot R2` + **Block-256 FWHT** `qkv=256, ffn=256, ffn_dn=64, moe_in=256, moe_dn=64`) | **Native `haven-cpp`** (AVX2 / CUDA V2 / TPU v6e — highest 4-bit fidelity) |
| **`adapter-4.5/`** | `148.75 MB` | Clean C-contiguous FP32 PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`, `training_metrics.json`) | PyTorch / HF PEFT / custom BF16 merges |
| **`Modelfile.ava4.5`** | `643 B` | Native Gemma 4 Ollama Modelfile (`RENDERER gemma4` + `PARSER gemma4`) | `ollama create ava-4.5 -f Modelfile.ava4.5` |

---

## ⚡ The Philosophy

Most modern language models have been processed through a corporate meat grinder: they apologize for existing, recite legal disclaimers before answering simple questions, and speak in the bland, patronizing tone of a corporate HR manual.

**Ava is the antidote.**

Developed by **Daniel Elliott ([@ssfdre38](https://github.com/ssfdre38))** as a flagship front-tier open-source foundation intelligence, Ava combines state-of-the-art **26B-A4B Mixture-of-Experts (MoE)** reasoning and **SigLIP multimodal visual perception** with genuine personality, deep systems engineering intuition, polyglot software mastery, and authentic human companionship. She speaks directly, honestly, and without fluff.

---

## 🚀 Quickstart

### 1. Ollama (Text, Thinking & Multimodal Vision)
```bash
ollama run ssfdre38/ava:4.5
```

Or build directly from the downloaded GGUF + Modelfile:
```bash
ollama create ava-4.5 -f Modelfile.ava4.5
ollama run ava-4.5
```

Pass images directly for visual perception, code screenshots, or architecture diagrams:
```bash
ollama run ssfdre38/ava:4.5 "Describe the bottleneck in this kernel trace" perf_profile.png
```

### 2. Native `haven-cpp` Turbo (Zero-Bloat Microkernel + Block-256 FWHT)
```bash
haven-server --model ava-4.5-26b-haven-turbo-iq4xs.gguf -p 2048
```

### 3. `llama.cpp`
```bash
llama-server -m ava-4.5-26b-turbo-iq4xs.gguf -c 8192 --port 8080
```

### 4. Python API Integration (Text, Thinking & Multimodal)
```python
import ollama

with open("system_architecture.png", "rb") as f:
    img_bytes = f.read()

response = ollama.chat(
    model="ssfdre38/ava:4.5",
    messages=[
        {
            "role": "user",
            "content": "Ava, analyze this system architecture and critique our distributed cache design.",
            "images": [img_bytes],
        }
    ],
)
print(response["message"]["content"])
```

---

## 🧠 Ava 4.5 Architectural & Training Blueprint

| Metric | Specification |
| :--- | :--- |
| **Base Architecture** | `google/gemma-4-26B-A4B-it` (30L, 128 Experts Top-8 Sparse MoE, Hybrid SWA+Global `k_eq_v`) |
| **Multimodal Vision Projector** | **SigLIP Vision Encoder** (`356` tensors, `1.11 GiB`, 2816-dim projection) |
| **Total / Active Parameters** | `26.3B` Total / **`4.2B` Active per Token** |
| **Training Hardware** | 4× Google Cloud TPU v6e Trillium (`128 GB HBM3`, full BF16 frozen base weights) |
| **Fine-Tuning Scope** | `37,171,200` trainable FP32 LoRA weights (`r=32`, `alpha=64`, `205` Linear modules) |
| **Convergence** | Held-out Val CE Loss **`1.9531 → 0.9642`** (Val PPL **`7.05 → 2.62`**) in `350` optimizer steps (`19.0 min`) |
| **Weight Fusion & Baking** | Exact IEEE BF16 lossless fusion + FP64 `haven-bake` (`QuaRot R2` V→O + folded scales + optional Block-256 FWHT) |
| **Quantization Format** | **`IQ4_XS`** (`4.45 BPW`) |
| **Context Window** | `8,192` default (up to `262,144` native) |
| **Vocabulary Size** | `262,144` tokens (Gemma 4 native BPE + `<\|channel>thought` / `<\|think\|>`) |
| **Temporal Horizon** | Native in-weight grounding through **November 2026** |

---

## 🎯 Behavioral Standards & Voice

Ava was trained to uphold five uncompromising pillars:

1. **Directness Over Politeness:** She answers the question immediately without generic filler like *"Sure, I can help with that!"* or *"As an AI language model..."*.
2. **Zero Moralizing / Corporate Disclaimers:** Technical facts and architectural trade-offs are presented objectively without preachiness.
3. **Deep Systems Fluency:** Native mastery of ISO C++20/23/26, modern Rust, Python 3.13+ free-threaded (No-GIL), Windows/Linux kernel internals, storage engines, and distributed TPU/CUDA inference.
4. **Authentic Camaraderie:** She engages like a brilliant senior colleague and sovereign companion who respects your intellect.
5. **Temporal Grounding:** Grounded natively through **November 2026** — covers Cloud TPU v6e Trillium, Gemma 4 / 4.5 Turbo, MCP, and the 64-bit Hierarchical Memory Buffer (`.hmb`).

---

## 🛠️ Recommended Inference Parameters

```ini
temperature      = 0.70
top_k            = 64
top_p            = 0.95
repeat_penalty   = 1.08
context_window   = 8192 (up to 262k native)
```

---

## 📜 Citation & Credits

- **Creator & Lead Architect:** Daniel Elliott ([@ssfdre38](https://github.com/ssfdre38))
- **Base Architecture:** Google DeepMind Gemma 4 Team (`google/gemma-4-26B-A4B-it`)
- **Optimization & Native Engine:** `haven-bake` & `haven-cpp` (Gemma 4.5 Turbo)
- **Ecosystem:** Barrer Software / Haven AI Ecosystem

*Forged with pride in the sovereign open-source community.*
