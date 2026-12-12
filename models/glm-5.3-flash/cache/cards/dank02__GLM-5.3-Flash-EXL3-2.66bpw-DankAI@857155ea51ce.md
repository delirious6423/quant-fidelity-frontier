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
  - tensorfold
  - quantized
  - moe
  - dgx-spark
  - gb10
---

<p align="center">
  <img src="https://huggingface.co/dank02/GLM-5.3-Flash-EXL3-2.66bpw-DankAI/resolve/main/assets/dankai-badge.png" width="340" alt="Dank AI">
</p>

# GLM-5.3-Flash · EXL3 2.66 bpw · one DGX Spark

## Status — v2: vision verified

The `-vb 16` rebuild is live in these shards. The image tower is now stored **unquantized** and
loads in TensorFold: **347 of 347 tensors**, against 247 before.

Verified by image, not by config: the model read back the random nonce **V5N655** from a rendered
PNG and also named the two shapes correctly — *"The text is V5N655, the square is red, and the circle
is green."* Two clean OCR probes (`VISION-OK-42`, `K7QW2M`) also passed.

Language numbers on the new shards, single Spark, TensorFold, `DRAFTER=none`: decode **21.8 tok/s**
median (21.3 / 21.8 / 21.8), **8k** TTFT 1.34 s at 2,365 tok/s prefill, **32k** cold prefill
1,368 tok/s → ~19.2 s TTFT. Bitrate unchanged at 2.66 bpw.

One correction worth stating plainly: the re-convert did **not** produce bit-identical language
weights. Sampled expert tensors differ from the first pack, so the **GSM8K 92.0%** figure below still
belongs to those earlier shards and is pending a re-run on these files.

Engine A/B and caveats: **[discussion #1](https://huggingface.co/dank02/GLM-5.3-Flash-EXL3-2.66bpw-DankAI/discussions/1)**.

---


**Built and measured by [Dank AI](https://x.com/dank0296)** — a local-inference lab running open
models on NVIDIA DGX Spark hardware. Repo: [github.com/dank0296/spark-quant-lab](https://github.com/dank0296/spark-quant-lab).

321.3B-parameter hybrid MoE (288 experts, 8 active) quantized from the **FP8** source to EXL3 at
**2.66 bpw**, sized so the whole thing — weights, KV cache and operating system — fits in the
**121 GB unified memory of a single NVIDIA DGX Spark (GB10)**.

| | stock ExLlamaV3 | TensorFold |
|---|---|---|
| Weights | **104 GB**, 16 shards | same files |
| Resident | ~114 GB | 102 GB |
| Load time | ~60 s | **58 s** |
| Decode (single stream) | 15.3–19.3 tok/s | **21.5–21.6 tok/s**, flat to 261k |
| Prefill | 665–970 tok/s | **1,171–1,262 tok/s** |
| TTFT at 261k | 361 s | **176 s** |
| Context tested | 262,144 | 262,144 (786,432 loads, not benchmarked) |

Two runtimes, one checkpoint. The engine swap below is the headline result.

## Serving it faster: TensorFold

Stock [ExLlamaV3](https://github.com/turboderp-org/exllamav3) ≥ 1.7.0 loads this pack as-is — that is
the baseline in the table. The faster path is **[TensorFold](https://github.com/ashhart/TensorFold)**
(native Zig/CUDA server) driven by the GB10 recipe published by
**[Mia-AiLab](https://huggingface.co/Mia-AiLab)**:
[MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark)
(Apache-2.0 recipe, 93 engine patches, `sm_121`).

Credit is theirs, not ours: the engine is ashhart's, the GB10 tuning and patch set are Mia's. We
supplied a different checkpoint (2.66 bpw, ours) and measured it.

To run **these** weights on it, the recipe supports a local checkpoint — no download of anyone else's
quant:

```bash
MODEL_SOURCE=local
MODEL_DIR=/path/to/GLM-5.3-Flash-EXL3-2.6bpw
DRAFTER=none        # required: the upstream FP8 checkpoint ships no MTP layer (see below)
VISION=0            # this pack's vision tower is 6-bit; see Vision below
CONTEXT=32768       # see Concurrency below
PORT=8888
```

### Engine A/B, weights held constant

Both rows are the same 104 GB checkpoint on the same Spark, driven over `/v1/chat/completions` with
streaming; prefill is `usage.prompt_tokens / TTFT`, decode is
`usage.completion_tokens / (last_token − first_token)`, temperature 0, no drafter on either side.

| prompt tokens | ExLlama TTFT | ExLlama prefill | ExLlama decode | TF TTFT | TF prefill | TF decode |
|---|---|---|---|---|---|---|
| 8.2k | 12.4 s | 665 tok/s | 19.0 | 2.7 s | 1,171 | 21.6 |
| 32.9k | 34.0 s | 970 tok/s | 16.2 | 20.9 s | 1,262 | 21.6 |
| 127k | 168.9 s | 752 tok/s | 17.2 | 84.7 s | 1,247 | 21.5 |
| 261k | 361.0 s | 723 tok/s | 15.3 | 176.0 s | 1,212 | 21.5 |

Prefill +25–60%, TTFT at depth halved, decode +10–35% and flat instead of decaying. Exact prompt
constructs, token counts and raw JSON: [spark-quant-lab](https://github.com/dank0296/spark-quant-lab).

### What did not reproduce

Mia's published card reports **44.7 tok/s decode single-stream and 76.0 tok/s aggregate at ×4** on her
2.5 bpw pack. We did not reach either figure, and the reasons are configuration, not failure:

- **Decode 44.7 → 21.6.** Her run uses the DFlash2 4-bit drafter and a prompt cache. Ours has
  `DRAFTER=none` because the upstream checkpoint contains **zero** `layers.45.*` tensors — declared
  `num_nextn_predict_layers: 1`, never shipped. Count the keys before assuming a re-quant can add one.
- **Concurrency 76 → 16.8.** Aggregate was flat at 16.6–16.8 tok/s at c1, c2 and c4, with per-stream
  collapsing 16.6 / 8.3 / 4.2 — i.e. serialized. We tested this at both a 786,432-token window and an
  explicit 32,768-token window (the smaller one leaves room for 4 simultaneous streams plus 2
  prompt-cache states) and the aggregate did not move. On this pack, with no drafter, streams queue.

The ceiling arithmetic agrees with the second number and not the first: 16B active parameters at
2.66 bpw is ~5.3 GB read per token, and GB10's ~273 GB/s gives ~51 tok/s as the hard ceiling for the
whole batch. 76 tok/s aggregate at ×4 requires either speculative decoding or fewer bytes read per
token — a different configuration, not a faster reading of the same one.

## Measured on one GB10

Stock ExLlamaV3, single stream, `-cs 262144`:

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
- `-vb 16` — the vision tower stored **unquantized**; without it the architecture default (6 bits)
  produces a partial tower that TensorFold refuses to load

Wall clock: **24.4 hours** on one GB10 for the first pass, **28 hours** for the `-vb 16` rebuild.

## Vision

Works on these shards, and it is tested rather than assumed.

The converter's architecture default is `"vision_bits": 6`, which quantizes the image tower and
drops the unfused `.weight` tensors TensorFold's loader needs — the first pack failed with
`PartialVisionTower: 247 of 347 tensors`. This build passes `-vb 16` (the converter's own
`1-8, or 16 to store unquantized`), so all **347** visual tensors are present.

The proof is a rendered PNG containing a random 6-character nonce and two coloured shapes, sent
through `/v1/chat/completions` as a base64 `image_url`. The model returned the exact nonce
(`V5N655`) plus the correct shape colours. A follow-up pair of probes read `VISION-OK-42` and
`K7QW2M` verbatim from clean renders.

One honest note on prompting: with the question phrased shape-first, this model sometimes answers
only about the shapes and omits the text. Asking for the text first, or on its own, reads it
reliably. That is model behaviour at 2.66 bpw, not a broken tower — the same image returns the
nonce when asked directly.

## Caveats

- **No eval against the FP8 source.** No KLD, no benchmark-suite comparison. Quality evidence is
  smoke tests plus **GSM8K 92.0% (n=200, 5-shot, ±1.9)** — measured on this pack under ExLlamaV3 with
  an OpenAI-compatible shim, not on TensorFold.
- Concurrency does not scale on this pack with `DRAFTER=none` — see above. Do not size a multi-user
  service off this repo without re-measuring at your own context and parallelism.
- The 786,432-token window loads but was **not** benchmarked; all published numbers stop at 262,144.
- Built by Dank AI, independent of the model authors and of Mia-AiLab. Report issues on the Community tab.

## About Dank AI

Dank AI is a Chicago-based lab working on local-first inference: running open-weight models on
hardware you own, publishing the exact commands and the measured numbers rather than marketing
figures. Everything in this card came from a real load and real prompts on a single DGX Spark.

- X: [@dank0296](https://x.com/dank0296)
- Recipes and raw JSON: [spark-quant-lab](https://github.com/dank0296/spark-quant-lab)

## Licence

Inherits **MIT** from [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash).

The TensorFold recipe is Apache-2.0; the engine is ashhart's. The optional DFlash2 drafter that would
close the decode gap is **CC BY-NC-ND 4.0** — non-commercial, which is why it is not part of this
recipe's recommended config.
