---
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
license: mit
pipeline_tag: text-generation
library_name: gguf
tags:
  - gguf
  - llama.cpp
  - glm
  - glm-5.3-flash
  - ox-alpha
  - stealth-model
  - stealthmark
thumbnail: https://stealthmodels.com/ox-alpha/assets/ox-concept-v1.png
---

<img src="https://huggingface.co/stealth-model/GLM-5.3-Flash-GGUF/resolve/main/panels/hero.webp" alt="A friendly jade ox with ivory and gold horns and a gold alpha forelock. Ox Alpha. Revealed: GLM-5.3-Flash by Z.ai. The stealth model that became open weights.">

**Ox Alpha turned out to be GLM-5.3-Flash. Here it comes in two sizes for llama.cpp.**

By [Stealth Models](https://stealthmodels.com/). Until Z.ai revealed it, we tracked it as Ox Alpha. What it can do and what it costs is on [our Ox Alpha page](https://stealthmodels.com/ox-alpha).

<img src="https://huggingface.co/stealth-model/GLM-5.3-Flash-GGUF/resolve/main/panels/downloads.webp" alt="Downloads. Q5_K_XL, 240 GB: near full quality, for machines with 256 GB or more. IQ2_XXS, 102 GB: the smallest we recommend, fits 128 GB machines. Image input: mmproj in F16 1.1 GB, Q8_0 0.62 GB, Q6_K 0.49 GB, Q4_K 0.34 GB.">

GLM-5.3-Flash (Ox Alpha) scores <!--sm ox-alpha score-->43.8<!--/sm--> on [StealthMark](https://stealthmark.ai/) <!--sm - version-->1.10.4<!--/sm-->, with <!--sm ox-alpha general-->39.1<!--/sm--> in General Intelligence and <!--sm ox-alpha visual-->55.4<!--/sm--> in Visual Intelligence. The visual side is clearly its strength.

You can open every result, with the images and game replays, in [our GLM-5.3-Flash results](https://stealthmodels.com/benchmarks/models/glm-5.3-flash).

<img src="https://huggingface.co/stealth-model/GLM-5.3-Flash-GGUF/resolve/main/panels/verdict.webp" alt="StealthMark 1.10.3 results for Ox Alpha (GLM-5.3-Flash): benchmark score 43.8, General Intelligence 39.1, Visual Intelligence 55.4. Open weights, and strongest at turning a brief into an original character: 76.6 on Selfie.">

<img src="https://huggingface.co/stealth-model/GLM-5.3-Flash-GGUF/resolve/main/panels/results.webp" alt="Every StealthMark result of Ox Alpha (GLM-5.3-Flash): Selfie 76.6, Beach 76.3, Ground Truth 63.8, Raccoon 55.1, Mona Lisa 49.5, Foresight 47.0, Last Hour 38.0, Stitchlight 32.0, Newton's Mirror 27.6, Latch 3.6 (partial run, 4 of 5 levels).">

[Compare it with Qwen3.8-27B, benchmark by benchmark](https://stealthmodels.com/compare/glm-5.3-flash-vs-qwen3.8-27b)

<details><summary>Files as text</summary>

| File | Size | Pick it for |
|---|---|---|
| `Q5_K_XL/` | 240 GB in 6 parts | Near full quality, on machines with 256 GB or more of combined memory |
| `IQ2_XXS/` | 102 GB in 4 parts | The smallest size we recommend: 128 GB machines such as a 128 GB Mac, DGX Spark or Strix Halo, or a 32 GB GPU with 96 GB of RAM |
| `mmproj-F16.gguf` | 1.1 GB | Image input, full precision |
| `mmproj-Q8_0.gguf` | 0.62 GB | Image input, near lossless |
| `mmproj-Q6_K.gguf` | 0.49 GB | Image input, smaller |
| `mmproj-Q4_K.gguf` | 0.34 GB | Image input, smallest |

</details>

## Run it
Start by downloading the size you want:
```
hf download stealth-model/GLM-5.3-Flash-GGUF --include "IQ2_XXS/*" "mmproj-Q8_0.gguf" --local-dir GLM-5.3-Flash
```
Next, point llama.cpp at the first part and it loads the others:
```
llama-server -m GLM-5.3-Flash/IQ2_XXS/GLM-5.3-Flash-IQ2_XXS-00001-of-00004.gguf --mmproj GLM-5.3-Flash/mmproj-Q8_0.gguf --jinja
```
`--n-cpu-moe` keeps the expert layers in system RAM if the model is bigger than your GPU.

## What's next from Z.ai
GLM-5.5 comes next and it's going to be HUGE, about 3 trillion parameters are expected. Z.ai will probably open the weights at some point, but that won't fit into any PC at home - so GLM-5.3-Flash stays the one to run yourself. We collect [the GLM-5.5 leaks and the likely release date](https://stealthmodels.com/glm-5-5).

## License
It keeps the MIT license of Z.ai's [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), and you will find the license file in this repo.

---
[Ox Alpha card](https://huggingface.co/stealth-model/ox-alpha) · [Play against GLM-5.3-Flash](https://stealthmark.ai/models/glm-5.3-flash) · [StealthMark leaderboard](https://huggingface.co/spaces/stealth-model/stealthmark)<br>
Text and images: CC BY 4.0, stealthmodels.com.
