---
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
library_name: exllamav3
license: mit
language:
  - en
  - zh
pipeline_tag: text-generation
tags:
  - exl3
  - exllamav3
  - quantized
  - moe
  - dgx-spark
  - gb10
---

# GLM-5.3-Flash · EXL3 2.66 bpw · one DGX Spark

**Built and measured by [Dank AI](https://x.com/dank0296)** — a local-inference lab running open
models on NVIDIA DGX Spark hardware. Repo: [github.com/dank0296/spark-quant-lab](https://github.com/dank0296/spark-quant-lab).

321.3B-parameter hybrid MoE (288 experts, 8 active) quantized from the **FP8** source to EXL3 at
**2.66 bpw**, sized so the whole thing — weights, KV cache and operating system — fits in the
**121 GB unified memory of a single NVIDIA DGX Spark (GB10)**.

Served on one box with the **full 262,144-token context**.

| | |
|---|---|
| Weights | **104 GB**, 16 shards |
| Resident | ~114 GB of 121.7 GB |
| Load time | ~60 s |
| Decode | **15–19 tok/s** (single stream) |
| Prefill | **665–970 tok/s** |
| Context | **262,144 tokens** — KV reservation ~0.72 GB |

## Measured on one GB10

| context | TTFT | prefill | decode |
|---|---|---|---|
| short | — | — | 19.3 tok/s |
| 8.2k | 12.4 s | 665 tok/s | 19.0 tok/s |
| 32.9k | 34.0 s | 970 tok/s | 16.2 tok/s |
| 127k | 168.9 s | 752 tok/s | 17.2 tok/s |
| 261k | 361.0 s | 723 tok/s | 15.3 tok/s |

Raw JSON and the full recipe: <https://github.com/dank0296/spark-quant-lab>

## Why the context is cheap

KV cost is an architecture property, not a quantization one. This model is **34 linear-attention
layers (constant state) + 11 MLA layers** with a 512-dim latent (`kv_lora_rank: 512`,
`qk_rope_head_dim: 0`).

Measured: **127,019 tokens = 0.32 GB of KV**. A 262,144-token cache reservation costs ~0.72 GB.
Estimating this from dense-GQA arithmetic is ~8× too high.

## How it was made

```bash
# exllamav3 1.7.0, torch 2.14.1+cu130, sm_121
python convert.py \
  -i GLM-5.3-Flash-FP8 \
  -o GLM-5.3-Flash-EXL3-2.6bpw \
  -w exl3-work \
  -b 2.6 -hb 6 -mb 4 -hq 2 -ss 8192
```

- `-hb 6` — 6-bit head
- `-hq 2` — promotes attention + shared-expert layers; +0.06 bpw, most of the MoE fidelity
- `-mae` was deliberately **omitted**: per-expert Hessians turn ~24 h into ~37 h

Wall clock: **24.4 hours** on one GB10.

## Serving

Requires **exllamav3 ≥ 1.7.0** (the file format is version 1.7.0; vLLM and SGLang cannot read EXL3).

```bash
~/venvs/exl3/bin/python convert.py --help   # sanity: you have 1.7.0

# load with an explicit GPU split, or modules land on CPU and it runs ~10x slower
python -m exllamav3.examples.chat -m GLM-5.3-Flash-EXL3-2.6bpw -gs 115 -cs 262144
```

Gotchas that cost hours:

- `tokenizer.encode()` is **batched** — `len(ids)` is the batch size, not the token count.
- The chat template uses `{% break %}`: render with `jinja2.ext.loopcontrols`.
- Thinking is emitted inside `<|assistant|>`; split on `</think>`, or set `reasoning_effort: low`.
- Pass `-cs 262144` to use the full window; the default cache is far smaller.

## Caveats

- **No eval.** No KLD, no benchmark-suite comparison against the FP8 source. The quality evidence is
  smoke tests: coherent, on-topic answers at 8k, 32k, 127k and 261k. Do not assume "near-lossless".
- Single-stream decode only; batching was not measured.
- Built by Dank AI, independent of the model authors. Report issues on the Community tab.

## About Dank AI

Dank AI is a Chicago-based lab working on local-first inference: running open-weight models on
hardware you own, publishing the exact commands and the measured numbers rather than marketing
figures. Everything in this card came from a real load and real prompts on a single DGX Spark.

- X: [@dank0296](https://x.com/dank0296)
- Recipes and raw JSON: [spark-quant-lab](https://github.com/dank0296/spark-quant-lab)

## Licence

Inherits **MIT** from [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash).
The upstream model card is preserved as `README.upstream.md`.