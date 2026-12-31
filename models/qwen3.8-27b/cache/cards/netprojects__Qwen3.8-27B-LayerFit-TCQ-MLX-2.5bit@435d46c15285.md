---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: mlx
tags:
- mlx
- apple-silicon
- mlx-vlm
- qwen3_5
- vision
- tool-calling
- layerfit
- tcq
- trellis
- stq
- custom_code
---

# Qwen3.8-27B for Apple Silicon (MLX, 2.5-bit LayerFit TCQ)

**TCQ (trellis-coded quantization)** codes weights together instead of one by one, so a small build stays closer to the original. [How it works](https://github.com/internet-projects/layerfit#layerfit-tcq-175-to-4-bits).

**Run it with [mlx-tcq](https://github.com/internet-projects/mlx-tcq), our small open source package: one install, one command.** It also runs in MLX-VLM (with `--trust-remote-code`) and in oMLX (switch on Trust Remote Code), because the decoder is included in this repo.

**Where it runs:** on Macs with Apple Silicon, in mlx-tcq, MLX-VLM and oMLX. For LM Studio, use our [2.5-bit LayerFit](https://huggingface.co/netprojects/Qwen3.8-27B-LayerFit-MLX-2.5bit). Take a Mac with 24 GB or more. A 16 GB Mac is a stretch: with short prompts and `prefill_step_size=512`, peak memory was 12.1 GB with a 4,096-token prompt.

This is a 2.5-bit MLX build of Qwen's [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for Macs with Apple Silicon. The download is 10.1 GB, of which the text model is 9.1 GB (8.49 GiB). Image input and tool calls work.

LayerFit gives each part of the model the bits it needs: 2 to 3.5 bits per weight in the MLP layers, 2.5 to 4 in the attention layers. Over the whole text model the average is 2.71 bits.

Qwen3.8-27B is a dense vision-language model from the Qwen team, for coding, reasoning, tool use and images.

## Which build should I use?

| Build | Download | Text model | Average bits | KL | Same next token | GSM8K (200 questions) | Peak memory, 4,096-token prompt |
|---|---|---|---|---|---|---|---|
| [4-bit LayerFit TCQ](https://huggingface.co/netprojects/Qwen3.8-27B-LayerFit-TCQ-MLX-4bit) | 14.8 GB | 12.88 GiB | 4.11 | 0.0126 | 94.3% | 190/200 | 18.3 GB |
| [3-bit LayerFit TCQ](https://huggingface.co/netprojects/Qwen3.8-27B-LayerFit-TCQ-MLX-3bit) | 11.7 GB | 10.05 GiB | 3.21 | 0.0359 | 91.4% | 193/200 | 15.3 GB |
| **2.5-bit LayerFit TCQ** <span class="this-build">(this build)</span> | 10.1 GB | 8.49 GiB | 2.71 | 0.0713 | 88.2% | 192/200 | 13.7 GB |

Lower KL means closer to the original. If you want a build that runs in more apps, take our [4-bit](https://huggingface.co/netprojects/Qwen3.8-27B-LayerFit-MLX-4bit), [3-bit](https://huggingface.co/netprojects/Qwen3.8-27B-LayerFit-MLX-3bit) or [2.5-bit](https://huggingface.co/netprojects/Qwen3.8-27B-LayerFit-MLX-2.5bit) LayerFit.

<!-- quantmark:start -->
KL and "same next token" come from [QuantMark](https://kindlingai.github.io/quantmark/models/qwen38/)'s tool over its 210 public rows, against Qwen's BF16 release. This build scores KL 0.0713 (fidelity 93.1%). We ran it ourselves on 30 December 2026, and the result is on the QuantMark board as a Community result, not yet verified by QuantMark.
<!-- quantmark:end -->

GSM8K ran with greedy decoding and without thinking. Text, image and tool-call prompts were also checked in mlx-tcq, MLX-VLM and oMLX, and code in mlx-tcq and MLX-VLM.

**Speed on a MacBook Pro M5 Max (128 GB):** it writes 35 to 37 tokens per second and reads 409 to 737 prompt tokens per second, in MLX-VLM without a drafter. Peak memory was 10.7 GB with a 64-token prompt and 13.7 GB with a 4,096-token prompt.

## Use

### mlx-tcq (recommended)

With Python 3.10 or newer:

```bash
pip install git+https://github.com/internet-projects/mlx-tcq
mlx-tcq generate --model netprojects/Qwen3.8-27B-LayerFit-TCQ-MLX-2.5bit \
  --prompt "Write a Python function that merges two sorted lists." --max-tokens 2048
```

OpenAI-compatible server:

```bash
mlx-tcq server --model netprojects/Qwen3.8-27B-LayerFit-TCQ-MLX-2.5bit --port 8000
```

**Faster with a drafter:** add `--draft-model auto` to either command (mlx-tcq 0.2 or newer). It downloads a small extra file ([DFlash2](https://huggingface.co/SSSAMMMM/Qwen3.8-27B-DFlash2-MLX-4bit), 1.1 GB) that guesses the next tokens, and the model checks every one. On a MacBook Pro M5 Max it writes code at 86 tokens per second instead of 44, and prose at 67. Peak memory rises by about 2 GB.

It builds on MLX-VLM and takes the same options. In Python, use `from mlx_tcq import load` in place of MLX-VLM's `load`.

### MLX-VLM or oMLX

```bash
pip install -U "mlx-vlm>=0.8.6"
```

```python
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("netprojects/Qwen3.8-27B-LayerFit-TCQ-MLX-2.5bit", trust_remote_code=True)
prompt = apply_chat_template(processor, model.config, "Write a Python function that merges two sorted lists.")
print(generate(model, processor, prompt, max_tokens=2048).text)
```

`trust_remote_code=True` lets MLX-VLM load `qwen_trellis.py`, the decoder in this repo.

OpenAI-compatible server:

```bash
python -m mlx_vlm server --model netprojects/Qwen3.8-27B-LayerFit-TCQ-MLX-2.5bit --trust-remote-code --port 8000
```

Also runs in [oMLX](https://github.com/jundot/omlx): download this repo in its admin dashboard, switch on **Trust Remote Code** in the model's settings, then chat at `http://localhost:8000/admin/chat` or use the API at `http://localhost:8000/v1`.

See the [original card](https://huggingface.co/Qwen/Qwen3.8-27B) for thinking mode, sampling settings and the published benchmark scores.

## How it was made

Made from revision `37561816` of Qwen's weights. LayerFit TCQ codes the weights of every language layer together along a trellis and then fine-tunes the scales against the original model's answers. The decoder unpacks the weights on the GPU inside the multiply. The embeddings are 4-bit, the output head is 4-bit, and the vision tower stays in bfloat16. Details are in `layerfit-recipe.json`.

STQ format and rounding tool from [Sushi](https://github.com/beamivalice/sushi) (MIT). [Recipe and all credits](https://github.com/internet-projects/layerfit#credits).

LayerFit™ is a NetProjects trademark.

## License and attribution

Qwen3.8-27B is by the Qwen team at Alibaba Cloud, released under the [Apache 2.0 license](LICENSE), which applies to this build. [NOTICE](NOTICE) lists what was changed, and [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) holds Sushi's license.

<!-- lfcoll -->All LayerFit builds, one pick per model: [LayerFit builds](https://huggingface.co/collections/netprojects/layerfit-builds-6b0ad24ace6f450872d036e5).

MLX build by Paris Michalas, [NetProjects](https://netprojects.com). Not affiliated with Alibaba Cloud, the Qwen team or Sushi.

<style>tr:has(.this-build) td{background:rgba(255,184,0,.18)}</style>
