---
license: apache-2.0
language:
- en
- es
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- xeiron
- quantization
---

<div align="center">
  <h1>Qwen3.8-27B · XEIRON</h1>
  <p><a href="https://github.com/Aishor/xeiron">GitHub</a> · <a href="https://huggingface.co/Xeiron">Organization</a></p>
  <p><a href="#english">English</a> · <a href="#español">Español</a></p>
</div>

> **Note:** I don't speak English; my language is Spanish. The English text is a translation, so please excuse any mistakes. You are welcome to write in either language, although Spanish is easier for me.
>
> **Nota:** no hablo inglés; mi idioma es el español. El texto en inglés es una traducción.

---

## English

> **Website:** [xeiron.dev](https://xeiron.dev) — XEIRON language models, no download needed: [xeiron.dev/#llm](https://xeiron.dev/#llm).

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) quantized with **XEIRON** (polar quantization on the Clifford torus) and stored in the **`.xeiron`** format. It fits on a 16 GB graphics card.

> **Modified derivative work.** This is not an official Qwen product and it is not endorsed by Qwen.
>
> **First release, experimental.** `.xeiron` files do not work with `transformers` on their own: they require the XEIRON code and an NVIDIA GPU.

### One file, three parts

Each file holds the whole model in a single download:

- **Text model**, with variable bits per weight.
- **MTP layer** (speculative decoding) at 4 bits.
- **Vision tower** at 4 bits.

The MTP layer and the vision tower are switched on or off when the model is loaded; what is not switched on does not use VRAM. All four files contain 1199 tensors: 851 of text, 15 of MTP and 333 of vision.

### Files

The `A<n>-<S|L>` name reflects the actual bits per weight: `n` is the integer part, and `S`/`L` is the lower or upper half of the decimal part. `A3-G16` is `A3-L` with a different bit distribution, adjusted to 16 GB cards (its header says `A3-L`).

| File | Size (GB) | Bits/weight | Perplexity |
|---|---|---|---|
| `Qwen3.8-27B-A3-S.xeiron` | 11.78 | 3.384 | 5.631 |
| `Qwen3.8-27B-A3-L.xeiron` | 13.07 | 3.756 | 5.471 |
| `Qwen3.8-27B-A3-G16.xeiron` | 13.21 | 3.797 | 5.458 |
| `Qwen3.8-27B-A4-S.xeiron` | 14.83 | 4.263 | 5.393 |

Sizes are in decimal GB (1 GB = 10^9 bytes). Bits per weight are the average stored in each file's header. **Perplexity:** 40 windows of 1024 tokens, measured on the text-only versions, whose tensors are identical to those in these files. It is not comparable with perplexities measured on another corpus.

### Separate MTP layers (optional)

The `mtp/` folder holds the MTP layer on its own, at other precisions, in case you want to replace the 4-bit one that is already inside each model file. All four are signed.

| File | Size (GB) |
|---|---|
| `mtp/Qwen3.8-27B-MTP-A4-S.xeiron` | 0.23 |
| `mtp/Qwen3.8-27B-MTP-A6-S.xeiron` | 0.33 |
| `mtp/Qwen3.8-27B-MTP-A8-S.xeiron` | 0.44 |
| `mtp/Qwen3.8-27B-MTP-bf16.xeiron` | 0.85 |

### Speed and memory

One NVIDIA RTX 5070 Ti (16 GB), Windows 11, MTP and a 4-bit KV cache (`mtp-kv4`), 3 repetitions per point on the same day. Peak VRAM is for the whole GPU, in MiB.

| File | Context | Speed (tokens/s) | Peak VRAM, no vision | Peak VRAM, vision on demand |
|---|---|---|---|---|
| A3-S | 81920 | 100.4 at 32K; 113.6 at 3K | 13 936 | 14 012 |
| A3-L | 81920 | 95.6 at 32K; 109.7 at 3K | 15 130 | 15 248 |
| A3-G16 | 81920 | 88.5 at 32K; 116.3 at 3K | 15 318 | 15 340 |
| A4-S | 8192 | 100.9 at 8K; 111.2 at 3K | 15 442 | 15 612 |

A4-S only fits with a context of 8192, and it leaves the card full. With "vision on demand" the tower sits in RAM and goes to the GPU only while an image is being encoded.

### Vision

The vision tower at 4 bits scores an average of **24.1 dB** SQNR against bf16, with 22.3 dB on the worst of 25 images that were not used for calibration (cosine similarity 0.9988). The test images are described correctly, but no standard image-understanding benchmark has been run. Video is not supported.

### Limitations

These figures are our own, on a single machine. There is no bf16 reference (it does not fit), no KL divergence, no task benchmarks, and no speed measurement without MTP. We cannot afford the compute to compare them with other formats, so independent comparisons are welcome.

### Paper

*XEIRON: AI Tensor Quantization in Transformed Space. Polar Geometry with Clifford-Torus Angles and the .xeiron Binary Format on Consumer GPUs* (version 1.0.0, preprint, article license CC BY 4.0):

- DOI: [10.5281/zenodo.24864290](https://doi.org/10.5281/zenodo.24864290)
- [English (PDF)](https://zenodo.org/records/24864290/files/xeiron-paper-v1-en.pdf)
- [Spanish (PDF)](https://zenodo.org/records/24864290/files/xeiron-paper-v1-es.pdf)
- [Code on GitHub](https://github.com/Aishor/xeiron)

### Citation

```bibtex
@misc{rochollgullon2026xeiron,
  author    = {Rocholl Gull{\'o}n, Axel},
  title     = {XEIRON: AI Tensor Quantization in Transformed Space. Polar Geometry with Clifford-Torus Angles and the .xeiron Binary Format on Consumer GPUs},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.24864290},
  url       = {https://doi.org/10.5281/zenodo.24864290}
}
```

### How to use

1. Download the code from [GitHub](https://github.com/Aishor/xeiron) and the `.xeiron` file that fits your GPU.
2. Put the file in `models-export\` inside the code folder.
3. Run `scripts-transformer\server\launch_server.bat`. The server is compatible with the OpenAI API (`/v1`) and the Ollama API (`/api`), and listens only on `127.0.0.1` by default. The default model is `Qwen3.8-27B-A3-G16`; with the variable `XEIRON_AUTO_LOAD` you choose another file.
4. The decoding variant is chosen with `XEIRON_VARIANT` (`normal`, `kv4`, `mtp` or `mtp-kv4`, the default) and the context with `XEIRON_CTX` (81920 by default).
5. Use the pinned `transformers==5.25.0`. Close any other XEIRON server that is using the GPU first.

### Verify the files

**Verify your download.** Get the verification tool from the official repository, https://github.com/Aishor/xeiron (never from a model download), then run it from the root of the downloaded code (it needs Python 3.8+ and the `cryptography` package). Every file must report `OK`. Official public key (Ed25519): eea050f4701fc3b210aecaa292414d1ae1cb8208c4a21ac0086208cdc120b948

```
# Windows
scripts\verify-xeiron\verify_xeiron.bat "<model folder>"

# Linux
sh scripts/verify-xeiron/verify_xeiron.sh "<model folder>"
```

### License

Qwen3.8-27B is released by the Qwen team under the **Apache License 2.0**, and these modified weights are distributed under the same license. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The XEIRON code is licensed separately (GNU GPL v3).

---

## Español

> **Web:** [xeiron.dev](https://xeiron.dev) — modelos de lenguaje de XEIRON, sin descargar nada: [xeiron.dev/#llm](https://xeiron.dev/#llm).

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) cuantizado con **XEIRON** (cuantización polar sobre el toro de Clifford) y guardado en formato **`.xeiron`**. Cabe en una tarjeta gráfica de 16 GB.

> **Obra derivada modificada.** No es un producto oficial de Qwen ni está respaldado por Qwen.
>
> **Primer lanzamiento, experimental.** Los ficheros `.xeiron` no funcionan con `transformers` por sí solos: necesitan el código de XEIRON y una GPU NVIDIA.

### Un fichero, tres partes

Cada fichero lleva el modelo entero en una sola descarga:

- **Modelo de texto**, con bits por peso variables.
- **Capa MTP** (decodificación especulativa) a 4 bits.
- **Torre de visión** a 4 bits.

La capa MTP y la torre de visión se activan o no al cargar el modelo; lo que no se activa no ocupa VRAM. Los cuatro ficheros contienen 1199 tensores: 851 de texto, 15 de MTP y 333 de visión.

### Ficheros

El nombre `A<n>-<S|L>` indica los bits por peso reales: `n` es la parte entera, y `S`/`L` la mitad baja o alta del decimal. `A3-G16` es `A3-L` con otro reparto de bits, ajustado a tarjetas de 16 GB (su cabecera dice `A3-L`).

| Fichero | Tamaño (GB) | Bits/peso | Perplejidad |
|---|---|---|---|
| `Qwen3.8-27B-A3-S.xeiron` | 11,78 | 3,384 | 5,631 |
| `Qwen3.8-27B-A3-L.xeiron` | 13,07 | 3,756 | 5,471 |
| `Qwen3.8-27B-A3-G16.xeiron` | 13,21 | 3,797 | 5,458 |
| `Qwen3.8-27B-A4-S.xeiron` | 14,83 | 4,263 | 5,393 |

Los tamaños son GB decimales (1 GB = 10^9 bytes). Los bits por peso son la media guardada en la cabecera de cada fichero. **Perplejidad:** 40 ventanas de 1024 tokens, medida en las versiones de solo texto, cuyos tensores son idénticos a los de estos ficheros. No es comparable con perplejidades medidas sobre otro corpus.

### Capas MTP sueltas (opcional)

La carpeta `mtp/` contiene la capa MTP por separado, con otras precisiones, por si quieres sustituir la de 4 bits que ya viene dentro de cada fichero del modelo. Las cuatro están firmadas.

| Fichero | Tamaño (GB) |
|---|---|
| `mtp/Qwen3.8-27B-MTP-A4-S.xeiron` | 0,23 |
| `mtp/Qwen3.8-27B-MTP-A6-S.xeiron` | 0,33 |
| `mtp/Qwen3.8-27B-MTP-A8-S.xeiron` | 0,44 |
| `mtp/Qwen3.8-27B-MTP-bf16.xeiron` | 0,85 |

### Velocidad y memoria

Una NVIDIA RTX 5070 Ti (16 GB), Windows 11, MTP y caché KV de 4 bits (`mtp-kv4`), 3 repeticiones por punto el mismo día. La VRAM pico es la de toda la GPU, en MiB.

| Fichero | Contexto | Velocidad (tokens/s) | VRAM pico, sin visión | VRAM pico, visión a demanda |
|---|---|---|---|---|
| A3-S | 81920 | 100,4 a 32K; 113,6 a 3K | 13 936 | 14 012 |
| A3-L | 81920 | 95,6 a 32K; 109,7 a 3K | 15 130 | 15 248 |
| A3-G16 | 81920 | 88,5 a 32K; 116,3 a 3K | 15 318 | 15 340 |
| A4-S | 8192 | 100,9 a 8K; 111,2 a 3K | 15 442 | 15 612 |

A4-S solo cabe con un contexto de 8192 y deja la tarjeta llena. Con "visión a demanda" la torre está en RAM y sube a la GPU solo mientras codifica una imagen.

### Visión

La torre de visión a 4 bits da de media **24,1 dB** de SQNR frente a bf16, con 22,3 dB en la peor de 25 imágenes que no se usaron para calibrar (coseno 0,9988). Las imágenes de prueba se describen correctamente, pero no se ha pasado ninguna prueba estándar de comprensión de imágenes. Vídeo: no soportado.

### Limitaciones

Estas cifras son propias, en una sola máquina. No hay referencia en bf16 (no cabe), ni divergencia KL, ni pruebas de tareas, ni medida de velocidad sin MTP. No podemos costear el cómputo para compararlas con otros formatos, así que se agradecen las comparaciones independientes.

### Paper

*XEIRON: AI Tensor Quantization in Transformed Space. Polar Geometry with Clifford-Torus Angles and the .xeiron Binary Format on Consumer GPUs* (versión 1.0.0, preprint, licencia del artículo CC BY 4.0):

- DOI: [10.5281/zenodo.24864290](https://doi.org/10.5281/zenodo.24864290)
- [Español (PDF)](https://zenodo.org/records/24864290/files/xeiron-paper-v1-es.pdf)
- [Inglés (PDF)](https://zenodo.org/records/24864290/files/xeiron-paper-v1-en.pdf)
- [Código en GitHub](https://github.com/Aishor/xeiron)

### Cita

```bibtex
@misc{rochollgullon2026xeiron,
  author    = {Rocholl Gull{\'o}n, Axel},
  title     = {XEIRON: AI Tensor Quantization in Transformed Space. Polar Geometry with Clifford-Torus Angles and the .xeiron Binary Format on Consumer GPUs},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.24864290},
  url       = {https://doi.org/10.5281/zenodo.24864290}
}
```

### Cómo usarlo

1. Descarga el código de [GitHub](https://github.com/Aishor/xeiron) y el fichero `.xeiron` que quepa en tu GPU.
2. Pon el fichero en `models-export\` dentro de la carpeta del código.
3. Ejecuta `scripts-transformer\server\launch_server.bat`. El servidor es compatible con la API de OpenAI (`/v1`) y con la de Ollama (`/api`), y por defecto solo escucha en `127.0.0.1`. El modelo por defecto es `Qwen3.8-27B-A3-G16`; con la variable `XEIRON_AUTO_LOAD` eliges otro fichero.
4. La variante de decodificación se elige con `XEIRON_VARIANT` (`normal`, `kv4`, `mtp` o `mtp-kv4`, el defecto) y el contexto con `XEIRON_CTX` (81920 por defecto).
5. Usa `transformers==5.25.0`, que es la versión fijada. Cierra antes cualquier otro servidor XEIRON que tenga la GPU ocupada.

### Verificar los ficheros

**Verifica tu descarga.** Obtén la herramienta de verificación del repositorio oficial, https://github.com/Aishor/xeiron (nunca de una descarga de modelo), y ejecútala desde la raíz del código descargado (necesita Python 3.8 o superior y el paquete `cryptography`). Todos los ficheros deben indicar `OK`. Clave pública oficial (Ed25519): eea050f4701fc3b210aecaa292414d1ae1cb8208c4a21ac0086208cdc120b948

```
# Windows
scripts\verify-xeiron\verify_xeiron.bat "<carpeta del modelo>"

# Linux
sh scripts/verify-xeiron/verify_xeiron.sh "<carpeta del modelo>"
```

### Licencia

El equipo de Qwen publica Qwen3.8-27B bajo la **licencia Apache 2.0**, y estos pesos modificados se distribuyen bajo la misma licencia. Ver [LICENSE](LICENSE) y [NOTICE](NOTICE). El código de XEIRON tiene licencia aparte (GNU GPL v3).

---

<div align="center"><sub>XEIRON · Axel Rocholl Gullón · xeiron.forge@gmail.com</sub></div>
