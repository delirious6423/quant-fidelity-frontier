---
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
license: other
license_name: ooml
license_link: LICENSE
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- qwen3.8
- 2-bit
- 4-bit
- quantized
---

<p align="center"><img src="logo.png" alt="Omko" width="88"/></p>

<h1 align="center">Qwen3.8-27B GGUF</h1>

<p align="center"><b>Quantized GGUF builds of Qwen3.8-27B for llama.cpp.</b></p>

<p align="center">
  <a href="https://github.com/ggml-org/llama.cpp"><img alt="runtime llama.cpp" src="https://img.shields.io/badge/runtime-llama.cpp-1d1b18"/></a>
  <a href="#license"><img alt="license OOML" src="https://img.shields.io/badge/license-OOML-1baf7a"/></a>
</p>

![Same top token as the original model and mean KLD from the original model of Omko GGUF builds of Qwen3.8-27B in llama.cpp, compared with open-source checkpoints of similar size](results.png)

## Overview

Qwen3.8-27B is a 27B-parameter reasoning model. These are quantized GGUF builds of it for llama.cpp, compared with eight other public builds.

- **Runs on:** any GPU or CPU llama.cpp supports. Omko IQ2_S fits a 12 GB GPU with a 131,072-token context, text only. Omko IQ2_S fits a 16 GB GPU with a 131,072-token context and the vision encoder.
- **Quality:** same top token as the original model, 88.4%; the other build nearest in size has 87.8%.
- **Input:** Text and image.

<div align="center">
<table>
<tr><th align="left">Build</th><th align="right">Size (GB)</th><th align="right">Same top token</th><th align="right">Mean KLD</th></tr>
<tr><td align="left"><b>Omko IQ2_S</b></td><td align="right"><b>8.42</b></td><td align="right"><b>88.4%</b></td><td align="right"><b>0.097</b></td></tr>
<tr><td align="left">Unsloth UD-IQ2_S</td><td align="right">8.42</td><td align="right">87.8%</td><td align="right">0.106</td></tr>
<tr><td align="left">ISTA IQ2_XS</td><td align="right">8.42</td><td align="right">85.6%</td><td align="right">0.154</td></tr>
<tr><td align="left">bartowski IQ2_XXS</td><td align="right">8.88</td><td align="right">82.3%</td><td align="right">0.224</td></tr>
<tr><td align="left">bartowski IQ2_XS</td><td align="right">9.09</td><td align="right">83.7%</td><td align="right">0.187</td></tr>
<tr><td align="left">ISTA IQ2_S</td><td align="right">9.26</td><td align="right">88.0%</td><td align="right">0.104</td></tr>
<tr><td align="left">bartowski Q4_K_S</td><td align="right">16.36</td><td align="right">96.2%</td><td align="right">0.009</td></tr>
<tr><td align="left"><b>Omko Q4_K_M</b></td><td align="right"><b>16.56</b></td><td align="right"><b>97.1%</b></td><td align="right"><b>0.005</b></td></tr>
<tr><td align="left">Unsloth UD-Q4_K_M</td><td align="right">16.56</td><td align="right">97.0%</td><td align="right">0.006</td></tr>
<tr><td align="left">bartowski Q4_K_M</td><td align="right">17.44</td><td align="right">96.4%</td><td align="right">0.008</td></tr>
</table>
</div>

**How we measured.** Same top token and mean KLD compare each build with the original BF16 model on 894,605 tokens: the original model's own answers to 600 prompts from public chat, coding, tool-use, math and multilingual datasets. None of these prompts were used to make our builds. Same top token is how often a build picks the same next token as the original; mean KLD measures how far its next-token probabilities drift from the original's, over the original's 1,024 most likely tokens. Lower KLD is better. Every build in the table, ours and the others, ran on the same text with the same llama.cpp build and settings. KLD depends on the text, so compare builds within a column, not with numbers measured on other text.

<table>
<tr><td><b>Base model</b></td><td><a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen/Qwen3.8-27B</a></td></tr>
<tr><td><b>Input</b></td><td>Text and image</td></tr>
<tr><td><b>Files</b></td><td><code>Qwen3.8-27B-llama_cpp-IQ2_S-8.4GB.gguf</code>, 8.4 GB, Omko IQ2_S (default)<br><code>Qwen3.8-27B-llama_cpp-Q4_K_M-16.6GB.gguf</code>, 16.6 GB, Omko Q4_K_M<br><code>mmproj-Qwen3.8-27B-llama_cpp-F16-0.9GB.gguf</code>, 0.9 GB, vision encoder, for image input (all builds)</td></tr>
<tr><td><b>Supports</b></td><td>Qwen3.8-27B + 32,768 context + no MTP + vision in a 16 GB GPU<br>Qwen3.8-27B + 32,768 context + no MTP + vision in Linux with CUDA</td></tr>
<tr><td><b>Runtime</b></td><td>llama.cpp build b12969 or newer.</td></tr>
<tr><td><b>Recipe</b></td><td><a href="https://huggingface.co/spaces/omko-ai/README/blob/main/README.md#changelog">Omko Fit v1</a></td></tr>
</table>

---

## Run

**1. Install llama.cpp** from its [release page](https://github.com/ggml-org/llama.cpp/releases), choosing the file for
your system (on Linux with an Intel or AMD GPU, `ubuntu-vulkan-x64`; on Windows, `win-vulkan-x64`), and unpack it. Run the
commands below from that folder.

**2. Start the server.** The first run downloads the file (8.4 GB); later runs reuse it.

```bash
./llama-server -hf omko-ai/Qwen3.8-27B-llama_cpp-GGUF:IQ2_S-8.4GB -ngl 99 -c 32768 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

Your agent or app connects to its OpenAI-compatible API at `http://localhost:8080/v1` (`--port` changes the port).
`-c` sets the context length (the model takes up to 262,144 tokens). The sampling flags are the
ones recommended for Qwen3.8-27B. For another build, change `:IQ2_S-8.4GB` to `:Q4_K_M-16.6GB`. `-hf` also fetches the vision encoder, so the API takes pictures (`image_url` content).

**Ollama** 0.40.22 or newer runs the same files; use the same tags: `ollama run hf.co/omko-ai/Qwen3.8-27B-llama_cpp-GGUF:IQ2_S-8.4GB`.

**LM Studio:** open [our page](https://lmstudio.ai/niv-omko/qwen3.8-27b) and click **Use Model in LM Studio**. Update its llama.cpp runtime to build b12969 or newer first (**Settings → Runtime**).

On a 12 GB GPU, Omko IQ2_S fits with `-c 131072 -fa on -ctk q4_0 -ctv q4_0 --no-mmproj` (peak 10.3 GiB). On a 16 GB GPU, Omko IQ2_S fits with `-c 131072 -fa on -ctk q8_0 -ctv q8_0` (peak 13.3 GiB). Measured on an RTX 5080 Laptop GPU (Vulkan). On a laptop that also has an integrated GPU, pick the dedicated one with `--device` (`llama-server --list-devices` shows them).

We tested these steps on Linux with CUDA.

---

## Other builds of this model

| Repo | For |
|---|---|
| omko-ai/Qwen3.8-27B-llama_cpp-GGUF (this repo) | llama.cpp on any GPU or CPU it supports |
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | The original model, text and image input |

---

## Credits

Qwen3.8-27B is made by the [Qwen team](https://huggingface.co/Qwen). These files run in
[llama.cpp](https://github.com/ggml-org/llama.cpp).

---

## License

Omko Open Model License (OOML) v1.0, see LICENSE and NOTICE. The base model is under the Apache License 2.0.

<div align="center">
<sub>Built by <a href="https://huggingface.co/omko-ai">Omko</a> · <a href="https://omko.ai">omko.ai</a></sub>
</div>
