---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
pipeline_tag: text-generation
library_name: binarius
tags:
- glm
- glm-5.3-flash
- moe
- binarius
- single-gpu
- rtx-pro-6000
---

<div align="center">

![GLM-5.3-Flash for one RTX PRO 6000](cover.png)

# GLM-5.3-Flash-binarius-RTX-PRO-6000

### The larger single-GPU package of GLM-5.3-Flash (321B MoE), meant for one RTX PRO 6000 plus system RAM.

</div>

---

**In short:** the larger package of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
for the [binarius](https://binarius.ai) engine, meant for one **RTX PRO 6000** (96 GB). Reasoning is
**on by default** and can be turned off per request.

## What is this

| | |
| --- | --- |
| **Base model** | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT) |
| **Format** | a `.binarius` package (one file in 4 parts), for the binarius engine |
| **Size** | 124.9 GB (116.4 GiB) |
| **Target** | 1× NVIDIA RTX PRO 6000 (96 GB) plus system RAM for the experts that do not fit |
| **Reasoning** | on by default; off with `enable_thinking: false` |

## Measured, and what is not yet

We have not run this package on an RTX PRO 6000 yet. What we measured, in December 2026, was on
**one RTX 5090** with the experts in system memory:

| | |
| --- | --- |
| Load time | 2 min 27 s |
| Answer check | correct answer with reasoning on (the reasoning came back separately, as designed) |
| Memory at 4,096 tokens of context | 19.7 GiB of GPU memory and 110.9 GiB of system memory |

Speed, long context and perplexity on an RTX PRO 6000 are **not measured yet**; we will add them
here when they are. If you run it on one, we would like to hear your numbers.

**DGX Spark:** at the memory measured above (about 130.6 GiB in total) this package does **not** fit
in a DGX Spark's 128 GB (119.2 GiB) of memory. It has not been run on one; for a Spark, use the
[1x5090 edition](https://huggingface.co/lastremix/GLM-5.3-Flash-binarius-1x5090).

## Running

1. Build the engine: [github.com/binarius-ai/binarius](https://github.com/binarius-ai/binarius)
   (Linux, CUDA 13, an RTX PRO 6000 or RTX 5090).
2. Download all four parts into one folder, keeping their names.
3. Start the OpenAI-compatible server:

```bash
binarius-serve GLM-5.3-Flash-binarius-RTX-PRO-6000.binarius \
  --model-id GLM-5.3-Flash-binarius-RTX-PRO-6000 --max-context 4096
```

4. Ask it something:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "GLM-5.3-Flash-binarius-RTX-PRO-6000",
  "messages": [{"role": "user", "content": "What is 17 x 23?"}]
}'
```

The reasoning comes back in `reasoning_content` and the answer in `content`. To answer without
reasoning, add `"enable_thinking": false` to the request.

## Other editions

- [GLM-5.3-Flash-binarius-1x5090](https://huggingface.co/lastremix/GLM-5.3-Flash-binarius-1x5090):
  the smaller package, 85.99 GB, measured on one RTX 5090 up to 256K tokens of context.
- **binarius Pro** (several GPUs and machines, up to 1M tokens of context): access by request at
  [contact@binarius.ai](mailto:contact@binarius.ai).

## Usage notice

This is a compressed build of GLM-5.3-Flash, provided as is, without warranty. Its answers can be wrong;
check them before you rely on them. You are responsible for how you use it and for following the base
model's MIT license and the laws that apply to you.

The download is open, with no sign-up. Optional: the
[LAST REMIX newsletter](https://lastremix.substack.com/subscribe) is where release notes and new
editions land first.

## Credits and license

The weights are derived from GLM-5.3-Flash by Z.ai, released under the MIT license; this package
keeps that license. The binarius engine is open source under the AGPLv3.

Made by [LAST REMIX](https://lastremix.com). Release notes and new editions:
[lastremix.substack.com](https://lastremix.substack.com/subscribe).
