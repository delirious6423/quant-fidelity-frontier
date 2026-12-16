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
- rtx-5090
---

<div align="center">

![GLM-5.3-Flash on one RTX 5090](cover.png)

# GLM-5.3-Flash-binarius-1x5090

### GLM-5.3-Flash (321B MoE) on a single RTX 5090, with up to 256K tokens of context.

</div>

---

**In short:** a package of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
for the [binarius](https://binarius.ai) engine that runs the whole model on **one RTX 5090**: the
GPU does the work and the experts stay in system memory. Reasoning is **on by default** and can be
turned off per request.

## What is this

| | |
| --- | --- |
| **Base model** | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT) |
| **Format** | a `.binarius` package (one file in 3 parts), for the binarius engine |
| **Size** | 85.99 GB (80.1 GiB) |
| **Target** | 1× NVIDIA RTX 5090 (32 GB) plus system RAM for the experts (they took 71.3 GiB in our runs: plan for at least that much free) |
| **Context** | up to 262,144 tokens |
| **Reasoning** | on by default; off with `enable_thinking: false` |

## Measured

Every figure below was measured by us on one RTX 5090 in December 2026: speed, context and
memory with binarius-serve, perplexity with binarius-perplexity.

| | |
| --- | --- |
| Writing speed, warm, `--max-context 4096` | 10.2 tokens/s |
| Writing speed, warm, long context (131,072 and 262,144) | 9.2 to 10.6 tokens/s |
| Time to first token, warm, `--max-context 4096` | 1.5 s |
| Reading speed (prompt), warm, long context | 475 tokens/s |
| Long context | the server starts at 131,072 and at 262,144 tokens; a hidden "needle" was found at 125,103 and at 254,710 tokens |
| Perplexity | 16.44 (9,005 tokens of documentation text, 512-token windows) |
| Memory | 71.3 GiB of system RAM held the experts; the GPU used about 29 GB at 262,144 tokens of context |
| Reasoning | by default it reasons, then answers; with `enable_thinking: false` it answers directly (both answered correctly) |
| Start-up | 97 s to load; the first request then takes about 2 minutes more while the experts are read from disk |

After that first request the figures above hold.

**DGX Spark:** the engine builds for the DGX Spark's GPU (GB10), and the package (80.1 GiB) is
smaller than its 128 GB (119.2 GiB) of memory, but it has **not been run on one yet**.

## Running

1. Build the engine: [github.com/binarius-ai/binarius](https://github.com/binarius-ai/binarius)
   (Linux, CUDA 13, an RTX 5090 or RTX PRO 6000).
2. Download all three parts into one folder, keeping their names.
3. Start the OpenAI-compatible server:

```bash
binarius-serve GLM-5.3-Flash-binarius-1x5090.binarius \
  --model-id GLM-5.3-Flash-binarius-1x5090 --max-context 4096
```

For long context, start it with `--max-context 262144` instead (the configuration measured above).

4. Ask it something:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "GLM-5.3-Flash-binarius-1x5090",
  "messages": [{"role": "user", "content": "What is 17 x 23?"}]
}'
```

The reasoning comes back in `reasoning_content` and the answer in `content`. To answer without
reasoning, add `"enable_thinking": false` to the request.

## Other editions

- [GLM-5.3-Flash-binarius-RTX-PRO-6000](https://huggingface.co/lastremix/GLM-5.3-Flash-binarius-RTX-PRO-6000):
  the larger package, 124.9 GB.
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
