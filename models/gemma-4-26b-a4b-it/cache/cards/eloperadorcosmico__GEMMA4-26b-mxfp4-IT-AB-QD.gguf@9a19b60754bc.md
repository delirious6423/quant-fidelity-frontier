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
- imatrix
- dynamic-quantization
- qe
- expert-offloading
- expert-rotation
- text-only
- cuda
- llama-cpp
---

# Gemma-4-26B-A4B-it (Abliterated · Text-Only · MXFP4 Dynamic & Extreme Mixed Quant · Expert Rotation)

[🇪🇸 Español](#-descripción-del-modelo) | [🇺🇸 English](#-model-overview)

---

## 📦 Archivos del Repositorio / Repository Files

| Archivo / File | Tamaño / Size | Descripción / Description |
| :--- | :---: | :--- |
| `gemma4-26b-mxfp4-IT-AB-QD.gguf` | ~14.7 GB | Modelo MoE de 26B solo texto con cuantización dinámica `MXFP4` optimizado para rotación de expertos (`4.66 BPW`) |
| `gemma4-26b-IT-AB-IMX-QE.gguf` | 11.78 GB | **Variante QE (`10.971 GiB`, `3.73 BPW`):** Cuantización extrema mixta con ajuste fino `imatrix` (`-20.0%` de peso, cabe entero en **12 GB VRAM**) |

> **Nota sobre `QE` (Cuantización Extrema) / About `QE`:** **`QE`** corresponde a **cuantización extrema mixta con ajuste fino `imatrix`**: sobre la arquitectura `26B-A4B` MoE mantiene **100 % intactos** los routers/escalas/RMSNorm en **`F32`**, la atención crítica `{0,5,11,17,23,29}` en **`Q8_0`**, el MLP compartido en `Q6_K`/`Q8_0`, los `30/30` tensores `ffn_down_exps` y **`7/30` anclas `ffn_gate_up_exps` en `MXFP4`**, mientras comprime los **`23/30` bloques `ffn_gate_up_exps` restantes a `Q2_K`** guiado por `imatrix` estratificado. Reduce el tamaño un **-20.0 %** (`14.7 GB` → **`11.78 GB`**) manteniendo **`30/30` (`100 %`)** en el test de coherencia extendido (`Rep3 1.73 %`, `0` colapsos).

> **Nota sobre parámetros y modalidad / Parameter & Modality Note:** En la arquitectura **Gemma 4 26B-A4B** (*Mixture-of-Experts*), el modelo cuenta con 25.2B parámetros totales en texto y activa únicamente **3.8B–4B parámetros por token** (`A4B`). En esta compilación se han removido los proyectores multimodales de visión/audio para operar como modelo **100 % solo texto** y maximizar el margen de VRAM disponible para la rotación dinámica de expertos.

---

## 🇪🇸 Descripción del Modelo

Esta es una variante personalizada de alta capacidad basada en `google/gemma-4-26B-A4B-it`, purgada de componentes multimodales, abliterada y empaquetada por **eloperadorcosmico** en formato **GGUF** con esquemas de cuantización dinámica **MXFP4 (`QD`)** y **cuantización extrema mixta (`QE`)**, diseñada específicamente para aprovechar la **rotación dinámica de expertos** (*expert offloading / rotation*) o carga completa en **12 GB+ VRAM** en `llama.cpp` y motores compatibles.

### Características Principales

- **Solo Texto (Text-Only — Sin Proyectores Multimodales):** Al prescindir de los tensores de visión y audio (`mmproj`), se reduce el consumo base de memoria y se evita reservar VRAM innecesaria, dedicando todo el ancho de banda al razonamiento textual, código y análisis complejo.
- **Arquitectura MoE Optimizada para Rotación de Expertos:** Diseñado para entornos con VRAM limitada (desde **6 GB – 16 GB de VRAM** más RAM del sistema) donde los motores compatibles mantienen residentes en GPU las capas de atención, *embeddings* y el enrutador (*router*), rotando los bloques FFN de expertos (`ffn_*_exps`) desde CPU/RAM según los expertos activos en cada token.
- **Abliterado (Abliterated):** Se han neutralizado las direcciones ortogonales de rechazo excesivo mediante proyección de activaciones, eliminando falsos positivos y negativas innecesarias sin degradar la capacidad de razonamiento multi-paso ni la calidad de redacción.
- **Cuantización Dinámica (`QD`) y Extrema (`QE`) sobre Tronco + Expertos:**
  - **Routers, Normas y Tronco Activo:** Preservados en **`F32`** (`router`, `RMSNorm`) y **`Q8_0` / `Q6_K`** (`attn`, `ffn` compartido) en ambas variantes para garantizar decisiones de enrutamiento estables y evitar deriva semántica.
  - **Expertos (`ffn_*_exps`):** En **`QD`**, todos en **MXFP4** (`~14.7 GB`). En **`QE`** (`11.78 GB` / `10.971 GiB`), `30/30` `ffn_down_exps` + `7/30` anclas `ffn_gate_up_exps` se conservan en **MXFP4** y `23/30` bloques `ffn_gate_up_exps` se comprimen a **`Q2_K`** con ajuste fino `imatrix`.
- **Compatibilidad con Kernels CUDA / CPU (`llama.cpp`):** Distribución limpia de tensores compatible con Flash Attention (`-fa`), descarga selectiva por expresión regular (`-ot`) y ejecución híbrida de bajo consumo de VRAM.

### Uso Rápido con `llama.cpp`

#### 1. Carga Completa de `QE` en GPU de 12 GB – 16 GB VRAM:
~~~bash
llama-server \
  -m gemma4-26b-IT-AB-IMX-QE.gguf \
  -ngl 99 \
  -fa on \
  -c 8192 \
  -ctk q8_0 -ctv q8_0 \
  --port 8080
~~~

#### 2. Modo Rotación de Expertos (GPU de 6 GB – 12 GB VRAM + RAM del sistema):
~~~bash
llama-cli \
  -m gemma4-26b-IT-AB-IMX-QE.gguf \
  -ngl 99 \
  -ot "\.ffn_.*_exps\.=CPU" \
  -fa on \
  -c 16384 \
  -t 8 \
  -p "Explica detalladamente cómo la rotación de expertos permite ejecutar modelos MoE de 26B en GPUs de consumo."
~~~

#### 3. Carga Completa de `QD` (16 GB – 24 GB+ VRAM):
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

This is a custom, text-only, high-capacity Mixture-of-Experts variant based on `google/gemma-4-26B-A4B-it`, abliterated and packaged by **eloperadorcosmico** in **GGUF** format in both **MXFP4 dynamic (`QD`)** and **extreme mixed-precision (`QE`)** builds, engineered for **dynamic expert rotation** (*expert offloading*) or full **12 GB+ VRAM** execution in `llama.cpp` and compatible engines.

### Key Features

- **Pure Text-Only (Multimodal Projectors Stripped):** Vision and audio tensors are excluded so zero VRAM is wasted on unused modalities, dedicating the entire memory budget to text reasoning, coding, and long-context analysis.
- **MoE Layout Tuned for Expert Rotation:** Built for consumer and mid-range GPUs (**6 GB – 16 GB VRAM** paired with system RAM), allowing compatible engines to keep attention layers, embeddings, and router gates resident in VRAM while dynamically rotating expert FFN blocks (`ffn_*_exps`) from system RAM on demand.
- **Abliterated:** Refusal directions have been orthogonalized via activation steering, eliminating unnecessary false-positive refusals while preserving multi-step reasoning and bilingual fluency (Spanish & English).
- **Dynamic (`QD`) & Extreme (`QE`) Quantization:**
  - **Routers, Norms & Dense Backbone:** Preserved in **`F32`** (`router`, `RMSNorm`) and **`Q8_0` / `Q6_K`** (`attn`, shared `ffn`) in both variants to keep Top-8 expert routing stable and prevent semantic drift.
  - **Feed-Forward Experts (`ffn_*_exps`):** In **`QD`** (`~14.7 GB`), all experts in **MXFP4**. In **`QE`** (`11.78 GB` / `10.971 GiB`), `30/30` `ffn_down_exps` + `7/30` anchor `ffn_gate_up_exps` remain intact in **MXFP4**, while `23/30` `ffn_gate_up_exps` are compressed to **`Q2_K`** with stratified `imatrix` calibration — achieving **30/30 (100%)** coherence and **0 collapses** at **-20.0% size**.

### Quickstart with `llama.cpp`

#### 1. Full GPU Offload of `QE` on 12 GB – 16 GB VRAM:
~~~bash
llama-server \
  -m gemma4-26b-IT-AB-IMX-QE.gguf \
  -ngl 99 \
  -fa on \
  -c 8192 \
  -ctk q8_0 -ctv q8_0 \
  --port 8080
~~~

#### 2. Expert Rotation Mode (6 GB – 12 GB VRAM + System RAM):
~~~bash
llama-cli \
  -m gemma4-26b-IT-AB-IMX-QE.gguf \
  -ngl 99 \
  -ot "\.ffn_.*_exps\.=CPU" \
  -fa on \
  -c 16384 \
  -t 8 \
  -p "Explain in detail how dynamic expert rotation enables running 26B MoE models on consumer GPUs."
~~~

#### 3. Full GPU Offload of `QD` (16 GB – 24 GB+ VRAM):
~~~bash
llama-server \
  -m gemma4-26b-mxfp4-IT-AB-QD.gguf \
  -ngl 99 \
  -fa on \
  -c 32768 \
  --port 8080
~~~
