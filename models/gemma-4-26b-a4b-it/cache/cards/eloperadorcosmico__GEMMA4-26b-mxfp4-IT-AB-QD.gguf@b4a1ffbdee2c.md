---
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
base_model: google/gemma-4-26B-A4B-it
language:
- es
- en
tags:
- gguf
- gemma4
- 26b
- a4b
- moe
- mxfp4
- abliterated
- dynamic-quantization
- expert-offloading
- expert-rotation
- text-only
- cuda
- llama-cpp
---

# Gemma-4-26B-A4B-it (Abliterated · Text-Only · MXFP4 Dynamic Quantization · Expert Rotation)

[🇪🇸 Español](#-descripción-del-modelo) | [🇺🇸 English](#-model-overview)

---

## 📦 Archivos del Repositorio / Repository Files

| Archivo / File | Tamaño / Size | Descripción / Description |
| :--- | :---: | :--- |
| `gemma4-26b-mxfp4-IT-AB-QD.gguf` | ~14.7 GB | Modelo MoE de 26B solo texto con cuantización dinámica `MXFP4` optimizado para rotación de expertos |

> **Nota sobre parámetros y modalidad / Parameter & Modality Note:** En la arquitectura **Gemma 4 26B-A4B** (*Mixture-of-Experts*), el modelo cuenta con 25.2B parámetros totales en texto y activa únicamente **3.8B–4B parámetros por token** (`A4B`). En esta compilación se han removido los proyectores multimodales de visión/audio para operar como modelo **100 % solo texto** y maximizar el margen de VRAM disponible para la rotación dinámica de expertos.

---

## 🇪🇸 Descripción del Modelo

Esta es una variante personalizada de alta capacidad basada en `google/gemma-4-26B-A4B-it`, purgada de componentes multimodales, abliterada y empaquetada por **eloperadorcosmico** en formato **GGUF** con cuantización dinámica **MXFP4**, diseñada específicamente para aprovechar la **rotación dinámica de expertos** (*expert offloading / rotation*) en `llama.cpp` y motores compatibles.

### Características Principales

- **Solo Texto (Text-Only — Sin Proyectores Multimodales):** Al prescindir de los tensores de visión y audio (`mmproj`), se reduce el consumo base de memoria y se evita reservar VRAM innecesaria, dedicando todo el ancho de banda al razonamiento textual, código y análisis complejo.
- **Arquitectura MoE Optimizada para Rotación de Expertos:** Diseñado para entornos con VRAM limitada (desde **6 GB – 16 GB de VRAM** más RAM del sistema) donde los motores compatibles mantienen residentes en GPU las capas de atención, *embeddings* y el enrutador (*router*), rotando los bloques FFN de expertos (`ffn_*_exps`) desde CPU/RAM según los expertos activos en cada token.
- **Abliterado (Abliterated):** Se han neutralizado las direcciones ortogonales de rechazo excesivo mediante proyección de activaciones, eliminando falsos positivos y negativas innecesarias sin degradar la capacidad de razonamiento multi-paso ni la calidad de redacción.
- **Cuantización Dinámica Híbrida (`MXFP4` + Alta Precisión en Tronco):**
  - **Capas de Atención (`attn_q`, `attn_k`, `attn_v`, `attn_output`), Router y Embeddings:** Preservadas en alta precisión (`Q8_0` / `BF16`) para garantizar decisiones de enrutamiento estables, evitar deriva semántica y sostener ventanas de contexto largas.
  - **Expertos Feed-Forward (`ffn_*_exps`):** Cuantizados en **MXFP4** (*Microscaling FP4* de 4 bits), minimizando el peso por experto en memoria y acelerando tanto la transferencia PCIe en rotación CPU↔GPU como la ejecución nativa en kernels compatibles.
- **Compatibilidad con Kernels CUDA / CPU (`llama.cpp`):** Distribución limpia de tensores compatible con Flash Attention (`-fa`), descarga selectiva por expresión regular (`-ot`) y ejecución híbrida de bajo consumo de VRAM.

### Uso Rápido con `llama.cpp`

#### 1. Modo Rotación de Expertos (GPU de 6 GB – 16 GB VRAM + RAM del sistema):
Mantiene el tronco de atención, enrutamiento y caché KV en VRAM mientras descarga y rota los expertos `MXFP4` desde RAM:
~~~bash
llama-cli \
  -m gemma4-26b-mxfp4-IT-AB-QD.gguf \
  -ngl 99 \
  -ot "\.ffn_.*_exps\.=CPU" \
  -fa on \
  -c 16384 \
  -t 8 \
  -p "Explica detalladamente cómo la rotación de expertos permite ejecutar modelos MoE de 26B en GPUs de consumo."
~~~

#### 2. Modo Híbrido Parcial (GPU de 12 GB – 16 GB VRAM — Primeras capas de expertos en GPU):
~~~bash
llama-server \
  -m gemma4-26b-mxfp4-IT-AB-QD.gguf \
  -ngl 99 \
  -ot "blk\.(1[0-9]|2[0-9])\.ffn_.*_exps\.=CPU" \
  -fa on \
  -c 32768 \
  -t 8 \
  --port 8080
~~~

#### 3. Carga Completa en GPU (24 GB+ VRAM):
~~~bash
llama-server \
  -m gemma4-26b-mxfp4-IT-AB-QD.gguf \
  -ngl 99 \
  -fa on \
  -c 32768 \
  --port 8080
~~~

---

## 🇺🇸 Model Overview

This is a custom, text-only, high-capacity Mixture-of-Experts variant based on `google/gemma-4-26B-A4B-it`, abliterated and packaged by **eloperadorcosmico** in **GGUF** format with **MXFP4** dynamic quantization, engineered specifically for **dynamic expert rotation** (*expert offloading*) in `llama.cpp` and compatible inference engines.

### Key Features

- **Pure Text-Only (Multimodal Projectors Stripped):** Vision and audio tensors are excluded so zero VRAM is wasted on unused modalities, dedicating the entire memory budget to text reasoning, coding, and long-context analysis.
- **MoE Layout Tuned for Expert Rotation:** Built for consumer and mid-range GPUs (**6 GB – 16 GB VRAM** paired with system RAM), allowing compatible engines to keep attention layers, embeddings, and router gates resident in VRAM while dynamically rotating `MXFP4` expert FFN blocks (`ffn_*_exps`) from system RAM on demand.
- **Abliterated:** Refusal directions have been orthogonalized via activation steering, eliminating unnecessary false-positive refusals while preserving multi-step reasoning and bilingual fluency (Spanish & English).
- **Dynamic Hybrid Quantization (`MXFP4` Experts + High-Precision Backbone):**
  - **Attention Layers (`attn_q`, `attn_k`, `attn_v`, `attn_output`), Router & Embeddings:** Preserved in high precision (`Q8_0` / `BF16`) to maintain accurate expert routing and prevent semantic drift across long context windows.
  - **Feed-Forward Experts (`ffn_*_exps`):** Quantized to **MXFP4** (*4-bit Microscaling FP4*), dramatically shrinking per-expert memory footprint and reducing PCIe transfer overhead during CPU↔GPU expert rotation.
- **CUDA & Hybrid Offload Friendly (`llama.cpp`):** Clean tensor naming compatible with Flash Attention (`-fa`), regex tensor overrides (`-ot`), and low-VRAM hybrid execution.

### Quickstart with `llama.cpp`

#### 1. Expert Rotation Mode (6 GB – 16 GB VRAM + System RAM):
Keeps attention, routing, and KV cache in VRAM while rotating `MXFP4` experts from system RAM:
~~~bash
llama-cli \
  -m gemma4-26b-mxfp4-IT-AB-QD.gguf \
  -ngl 99 \
  -ot "\.ffn_.*_exps\.=CPU" \
  -fa on \
  -c 16384 \
  -t 8 \
  -p "Explain in detail how dynamic expert rotation enables running 26B MoE models on consumer GPUs."
~~~

#### 2. Partial Hybrid Mode (12 GB – 16 GB VRAM — Keep Early Expert Layers on GPU):
~~~bash
llama-server \
  -m gemma4-26b-mxfp4-IT-AB-QD.gguf \
  -ngl 99 \
  -ot "blk\.(1[0-9]|2[0-9])\.ffn_.*_exps\.=CPU" \
  -fa on \
  -c 32768 \
  -t 8 \
  --port 8080
~~~

#### 3. Full GPU Offload (24 GB+ VRAM):
~~~bash
llama-server \
  -m gemma4-26b-mxfp4-IT-AB-QD.gguf \
  -ngl 99 \
  -fa on \
  -c 32768 \
  --port 8080
~~~