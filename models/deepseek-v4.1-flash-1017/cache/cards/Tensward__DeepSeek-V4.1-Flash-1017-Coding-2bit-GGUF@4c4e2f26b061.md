---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
tags:
- gguf
- llama.cpp
- deepseek
- coding
- 2-bit
---

# DeepSeek-V4.1-Flash-1017 Coding 2-bit (GGUF)

A GGUF of **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** by DeepSeek with its routed experts in 2-bit (Q2_K), quantised for coding-agent work so the model runs on one 80 GB GPU with about 230 GB of host RAM. All credit for the model goes to DeepSeek; this repository only changes the precision of its weights.

## Files

Nine shards, 392.9 GB in total, 4.2 bits per weight overall. Shard 8 (202.8 GB) is the n-gram embedding table, kept in MXFP8 and read lazily from disk; the rest is the 190.1 GB backbone.

| Part | Type |
|---|---|
| Routed experts | Q2_K (the down projections of the first three layers: MXFP4) |
| Attention, shared experts | Q8_0 |
| Token embedding / output | Q8_0 / Q6_K |
| `engram_kv` | Q6_K |
| Indexer, compressor | BF16 |
| `hc_*` | F32 |
| N-gram embedding table (`per_layer_token_embd`) | MXFP8 |

Made with `llama-quantize` (Unsloth's llama.cpp fork, `b12776-mix-ef2df21`) from Unsloth's [`UD-Q8_K_XL`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) GGUF. The importance matrix was computed on about 12k tokens of coding, tool-call and general prose text; Unsloth's importance matrix filled the 2.3% of expert slices our text did not reach and 7 whole tensors (including `output.weight`).

## Running it

It needs **Unsloth's llama.cpp fork**; tested with release `b12823-mix-034de92`. A launch line for one H100 80 GB, single user, 64k context:

```bash
llama-server -m DeepSeek-V4.1-Flash-1017-Tensward-Coding-2bit-00001-of-00009.gguf \
  -md dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 -ngld 99 \
  --jinja -ngl 99 -fa on -c 65536 -np 1 --cache-ram 8192 \
  -ot 'per_layer_token_embd=CPU,blk\.[0-9]+\.ffn_.*_exps=CPU' \
  -lm none --moe-cache-mib 55000 --moe-cache-cpu-share 0.80 \
  -b 4096 -ub 4096 -t 13 -tb 24
```

The draft model `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` is in Unsloth's repository. For non-thinking replies pass `"chat_template_kwargs": {"enable_thinking": false}`. Set `-t` to the physical core count, never to all vCPUs.

## Measured quality

We compared this file against the same model served by two API providers (both FP8), on 110 tasks we wrote for this test (none from public benchmarks), non-thinking mode, majority of 3 samples at temperature 1.0:

| Set | API provider A | API provider B | This file |
|---|---|---|---|
| Coding: functions to an invented spec, hidden tests (40) | 38 | 38 | 38 |
| Agent: multi-turn bug fixes in small repos, real tool execution (30) | 30 | 30 | 30 |
| Long context: a detail far from the end of a 30k-54k-token repo (20) | 20 | 20 | 20 |
| Tool calls: the right tool and exact arguments (20) | 19 | 19 | 19 |

**No loss is readable at this size.** On coding, this file and the API differ on 2 of 40 tasks (one each way); the two API providers differ from each other on 4. What this test cannot show:
- a net loss of up to 2 tasks on the coding and tool-call sets (our rule needs more);
- any loss on the agent and long-context sets, where every arm scored full marks;
- thinking mode, which was off.

The reference is two FP8 servings of the model, not the original weights.

Speed on that run (one H100 80 GB, 230 GB RAM, the line above, unpatched build): median decode 99 tok/s on the coding set and 90 tok/s across agent turns; prefill about 680 tok/s on 53k-token prompts.

## Credits and licence

- **Model:** DeepSeek, [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), MIT License (copied in `LICENSE`).
- **Source GGUF, part of the importance matrix, the hosted draft model and the llama.cpp fork:** [Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), MIT License.
- **llama.cpp:** the [ggml / llama.cpp authors](https://github.com/ggml-org/llama.cpp), MIT License.
- **Importance-matrix text:** includes excerpts of the Python 3.12 standard library source (PSF License) and a WikiText-2 slice (CC BY-SA). Neither is redistributed here.
- **Quantisation and measurements:** Tensward.

This repository is released under the MIT License, the same as the original model.
