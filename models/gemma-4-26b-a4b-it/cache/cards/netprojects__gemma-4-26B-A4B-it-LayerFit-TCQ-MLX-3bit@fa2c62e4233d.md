---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: mlx
tags:
- mlx
- apple-silicon
- mlx-vlm
- gemma4
- moe
- vision
- tool-calling
- layerfit
- tcq
- trellis
- stq
- custom_code
---

# Gemma 4 26B-A4B for Apple Silicon (MLX, 3-bit LayerFit TCQ)

**TCQ (trellis-coded quantization)** codes weights together instead of one by one, so a small build stays closer to the original. [How it works](https://github.com/internet-projects/layerfit#layerfit-tcq-175-to-4-bits).

**Run it with [mlx-tcq](https://github.com/internet-projects/mlx-tcq), our small open source package: one install, one command.** It also runs in MLX-VLM (with `--trust-remote-code`) and in oMLX (switch on Trust Remote Code), because the decoder is included in this repo.

**Where it runs:** on Macs with Apple Silicon, in mlx-tcq, MLX-VLM and oMLX. For LM Studio, use our [3-bit LayerFit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-3bit). Take a Mac with 24 GB or more.

This is a 3-bit MLX build of Google's [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) for Macs with Apple Silicon. The download is 11.1 GB, of which the text model is 9.9 GB (9.26 GiB). Image input and tool calls work.

The experts, which hold most of the weights, are at 2.875 bits per weight. Attention and the small dense MLP are at 4 bits. Over the whole text model the average is 3.15 bits.

Gemma 4 26B-A4B is Google DeepMind's mixture-of-experts model: 26B parameters, of which 3.8B are active for each token. It reads text and images, writes text, and is made for text generation, coding and reasoning.

## Which build should I use?

| Build | Download | Text model | Bits in the experts | Average bits | KL | Same next token | GSM8K (200 questions) | Peak memory, 4,096-token prompt |
|---|---|---|---|---|---|---|---|---|
| [4-bit LayerFit TCQ](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-4bit) | 14.4 GB | 12.34 GiB | 4 | 4.20 | 0.0432 | 92.8% | 192/200 | 16.4 GB |
| [3.5-bit LayerFit TCQ](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3.5bit) | 12.6 GB | 10.63 GiB | 3.375 | 3.62 | 0.0623 | 91.4% | 194/200 | 14.6 GB |
| **3-bit LayerFit TCQ** <span class="this-build">(this build)</span> | 11.1 GB | 9.26 GiB | 2.875 | 3.15 | 0.0929 | 89.6% | 191/200 | 13.1 GB |
| [2.5-bit LayerFit TCQ](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-2.5bit) | 9.9 GB | 8.15 GiB | 2.5 | 2.77 | 0.1352 | 87.6% | 191/200 | 11.9 GB |
| [2.5-bit LayerFit TCQ, text only](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-2.5bit-text) | 8.8 GB | 8.15 GiB | 2.5 | 2.77 | 0.1352 | 87.6% | 191/200 | 10.8 GB |

Lower KL means closer to the original. If you want a build that runs in more apps, take our [4-bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-4bit), [3-bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-3bit) or [2.5-bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-2.5bit) LayerFit.

<!-- quantmark:start -->
KL and "same next token" come from [QuantMark](https://kindlingai.github.io/quantmark/models/gemma4-26b/)'s tool over its 210 public rows, against Google's BF16 release. This build scores KL 0.0929 (fidelity 91.1%). We ran it ourselves on 30 December 2026, and the result is on the QuantMark board as a Community result, not yet verified by QuantMark.
<!-- quantmark:end -->

GSM8K ran with greedy decoding and without thinking. Text, image and tool-call prompts were also checked in MLX-VLM and in oMLX, and code in MLX-VLM.

**Speed on a MacBook Pro M5 Max (128 GB):** it writes 123 to 137 tokens per second and reads 1,273 to 3,701 prompt tokens per second, in MLX-VLM without a drafter. Peak memory was 11.5 GB with a 64-token prompt and 13.1 GB with a 4,096-token prompt.

## Use

### mlx-tcq (recommended)

With Python 3.10 or newer:

```bash
pip install git+https://github.com/internet-projects/mlx-tcq
mlx-tcq generate --model netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3bit \
  --prompt "Write a Python function that merges two sorted lists." --max-tokens 2048
```

OpenAI-compatible server:

```bash
mlx-tcq server --model netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3bit --port 8000
```

**Faster with a drafter:** add `--draft-model auto` to either command (mlx-tcq 0.2 or newer). It downloads a small extra file ([Google's assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant), 0.84 GB) that guesses the next tokens, and the model checks every one. It is for code, which this build writes at 147 tokens per second instead of 123 on a MacBook Pro M5 Max; prose is faster without it. Peak memory rises by about 1.1 GB.

It builds on MLX-VLM and takes the same options. In Python, use `from mlx_tcq import load` in place of MLX-VLM's `load`.

### MLX-VLM or oMLX

```bash
pip install -U "mlx-vlm>=0.8.6"
```

```python
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3bit", trust_remote_code=True)
prompt = apply_chat_template(processor, model.config, "Write a Python function that merges two sorted lists.")
print(generate(model, processor, prompt, max_tokens=2048).text)
```

`trust_remote_code=True` lets MLX-VLM load `gemma_moe_trellis.py`, the decoder in this repo.

OpenAI-compatible server:

```bash
python -m mlx_vlm server --model netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3bit --trust-remote-code --port 8000
```

Also runs in [oMLX](https://github.com/jundot/omlx): download this repo in its admin dashboard, switch on **Trust Remote Code** in the model's settings, then chat at `http://localhost:8000/admin/chat` or use the API at `http://localhost:8000/v1`.

See the [original card](https://huggingface.co/google/gemma-4-26B-A4B-it) for thinking mode, sampling settings and the published benchmark scores.

## How it was made

Made from revision `4d7ae498` of Google's weights. LayerFit TCQ codes the weights of every language layer together along a trellis and then fine-tunes the scales against the original model's answers. Each expert is fitted on the tokens that the model sends to it. The sample texts are in Gemma's chat format. The decoder unpacks the weights on the GPU inside the multiply. The embeddings, which also serve as the output head, are 5-bit, and the vision tower stays in bfloat16. Details are in `layerfit-recipe.json`.

STQ format and rounding tool from [Sushi](https://github.com/beamivalice/sushi) (MIT). [Recipe and all credits](https://github.com/internet-projects/layerfit#credits).

LayerFit™ is a NetProjects trademark.

## License and attribution

Gemma 4 is by Google DeepMind, released under the [Apache 2.0 license](LICENSE), which applies to this build. [NOTICE](NOTICE) lists what was changed, and [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) holds Sushi's license.

<!-- lfcoll -->All LayerFit builds, one pick per model: [LayerFit builds](https://huggingface.co/collections/netprojects/layerfit-builds-6b0ad24ace6f450872d036e5).

MLX build by Paris Michalas, [NetProjects](https://netprojects.com). Not affiliated with Google or Sushi.

<style>tr:has(.this-build) td{background:rgba(255,184,0,.18)}</style>
