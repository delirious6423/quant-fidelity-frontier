---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
library_name: mlx
tags:
- mlx
- apple-silicon
- mlx-lm
- mlx-vlm
- gemma4
- moe
- text-generation
- tool-calling
- layerfit
- tcq
- trellis
- stq
- custom_code
---

# Gemma 4 26B-A4B for Apple Silicon (MLX, 2.5-bit LayerFit TCQ, text only)

**TCQ (trellis-coded quantization)** codes weights together instead of one by one, so a small build stays closer to the original. [How it works](https://github.com/internet-projects/layerfit#layerfit-tcq-175-to-4-bits).

**This build reads and writes text only. The decoder is included in this repo. It runs in mlx-lm and MLX-VLM (with `--trust-remote-code`) and in oMLX (switch on Trust Remote Code).**

**Where it runs:** on Macs with Apple Silicon, in mlx-lm, MLX-VLM and oMLX. For LM Studio, use our [2.5-bit LayerFit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-2.5bit). It is made for Macs with 16 GB or more. A 16 GB Mac has little room to spare, so close other apps and use short prompts: on our 128 GB M5 Max, peak memory was 9.2 GB with a 64-token prompt and 10.8 GB with a 4,096-token prompt, and `prefill_step_size=512` lowers the second one to 10.2 GB.

This is a 2.5-bit MLX build of Google's [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) for Macs with Apple Silicon. The download is 8.8 GB (text model 8.15 GiB). Tool calls work. For images, take the [full 2.5-bit build](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-2.5bit): its text weights are the same.

The experts, which hold most of the weights, are at 2.5 bits per weight. Attention and the small dense MLP are at 4 bits. Over the whole text model the average is 2.77 bits.

Gemma 4 26B-A4B is Google DeepMind's mixture-of-experts model: 26B parameters, of which 3.8B are active for each token. It is made for text generation, coding and reasoning.

## Which build should I use?

| Build | Download | Text model | Bits in the experts | Average bits | KL | Same next token | GSM8K (200 questions) | Peak memory, 4,096-token prompt |
|---|---|---|---|---|---|---|---|---|
| [4-bit LayerFit TCQ](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-4bit) | 14.4 GB | 12.34 GiB | 4 | 4.20 | 0.0432 | 92.8% | 192/200 | 16.4 GB |
| [3.5-bit LayerFit TCQ](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3.5bit) | 12.6 GB | 10.63 GiB | 3.375 | 3.62 | 0.0623 | 91.4% | 194/200 | 14.6 GB |
| [3-bit LayerFit TCQ](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-3bit) | 11.1 GB | 9.26 GiB | 2.875 | 3.15 | 0.0929 | 89.6% | 191/200 | 13.1 GB |
| [2.5-bit LayerFit TCQ](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-2.5bit) | 9.9 GB | 8.15 GiB | 2.5 | 2.77 | 0.1352 | 87.6% | 191/200 | 11.9 GB |
| **2.5-bit LayerFit TCQ, text only** <span class="this-build">(this build)</span> | 8.8 GB | 8.15 GiB | 2.5 | 2.77 | 0.1352 | 87.6% | 191/200 | 10.8 GB |

Lower KL means closer to the original. If you want a build that runs in more apps, take our [4-bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-4bit), [3-bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-3bit) or [2.5-bit](https://huggingface.co/netprojects/gemma-4-26B-A4B-it-LayerFit-MLX-2.5bit) LayerFit.

<!-- quantmark:start -->
KL and "same next token" come from [QuantMark](https://kindlingai.github.io/quantmark/models/gemma4-26b/)'s tool over its 210 public rows, against Google's BF16 release. The 2.5-bit weights score KL 0.1352 (fidelity 87.4%). We ran it ourselves on 30 December 2026 with the full build, whose text weights are the same, and that result is on the QuantMark board as a Community result, not yet verified by QuantMark.
<!-- quantmark:end -->

GSM8K ran with greedy decoding and without thinking, on the full build. Text, code and tool-call prompts were also checked with this build in mlx-lm and MLX-VLM, and text and tool calls in oMLX.

**Speed on a MacBook Pro M5 Max (128 GB):** in mlx-lm it writes 112 to 131 tokens per second and reads 325 to 3,815 prompt tokens per second. Peak memory was 9.2 GB with a 64-token prompt and 10.8 GB with a 4,096-token prompt.

## Install

```bash
pip install -U "mlx-lm>=0.32.2"
```

## Use

```python
from mlx_lm import load, generate

model, tokenizer = load("netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-2.5bit-text", trust_remote_code=True)
prompt = tokenizer.apply_chat_template([{"role": "user", "content": "Write a Python function that merges two sorted lists."}], add_generation_prompt=True, enable_thinking=False)
print(generate(model, tokenizer, prompt, max_tokens=2048))
```

`trust_remote_code=True` lets mlx-lm load `gemma_moe_trellis.py`, the decoder in this repo. mlx-lm turns thinking on by default; leave out `enable_thinking=False` to let the model think first.

OpenAI-compatible server:

```bash
python -m mlx_lm server --model netprojects/gemma-4-26B-A4B-it-LayerFit-TCQ-MLX-2.5bit-text --trust-remote-code --port 8000
```

Also runs in [oMLX](https://github.com/jundot/omlx): download this repo in its admin dashboard, switch on **Trust Remote Code** in the model's settings, then chat at `http://localhost:8000/admin/chat` or use the API at `http://localhost:8000/v1`.

See the [original card](https://huggingface.co/google/gemma-4-26B-A4B-it) for thinking mode, sampling settings and the published benchmark scores.

## How it was made

Made from revision `4d7ae498` of Google's weights. LayerFit TCQ codes the weights of every language layer together along a trellis and then fine-tunes the scales against the original model's answers. Each expert is fitted on the tokens that the model sends to it. The sample texts are in Gemma's chat format. The decoder unpacks the weights on the GPU inside the multiply. The embeddings, which also serve as the output head, are 4-bit, and the vision encoder is left out. Details are in `layerfit-recipe.json`.

STQ format and rounding tool from [Sushi](https://github.com/beamivalice/sushi) (MIT). [Recipe and all credits](https://github.com/internet-projects/layerfit#credits).

LayerFit™ is a NetProjects trademark.

## License and attribution

Gemma 4 is by Google DeepMind, released under the [Apache 2.0 license](LICENSE), which applies to this build. [NOTICE](NOTICE) lists what was changed, and [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) holds Sushi's license.

<!-- lfcoll -->All LayerFit builds, one pick per model: [LayerFit builds](https://huggingface.co/collections/netprojects/layerfit-builds-6b0ad24ace6f450872d036e5).

MLX build by Paris Michalas, [NetProjects](https://netprojects.com). Not affiliated with Google or Sushi.

<style>tr:has(.this-build) td{background:rgba(255,184,0,.18)}</style>
