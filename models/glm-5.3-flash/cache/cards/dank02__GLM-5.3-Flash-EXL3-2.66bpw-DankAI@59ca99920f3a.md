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

Language quality, re-measured on these shards (Inspect AI, `inspect_evals/gsm8k`, n=200, 5-shot,
`max_tokens 2500`): **0.975 ± 0.011** at the server's default sampling and **0.980 ± 0.010** at
temperature 0. The earlier pack scored 0.920 ± 0.019 under the same harness and the same default
sampling, so the rebuild did not cost quality — it is +5.5 points on this sample, roughly 2.5σ, which
is suggestive rather than settled at n=200.

Throughput on the new shards, single Spark, TensorFold, `DRAFTER=none`: decode **21.6 tok/s** median
over four 256-token runs (delivered tokens 256/256/256/256), TTFT 0.24–0.27 s at ~40-token prompts.
The earlier 21.8 row came from 63-token completions, which is the same rate but a softer protocol —
the 256-token measurement above replaces it.

**With the MTP head enabled: 31.4 tok/s decode (+45%).** The checkpoint does ship the MTP layer; the
converter stores its projection quantized, so the drafter needs a **64 MiB overlay** (`eh_proj.weight`
in bf16, one extra shard, four index entries dropped). With it, TensorFold reports `drafts: MTP + copies`.
The cost is memory: the model grows 103.22 → 107.39 GiB and the box can then hold **1 stream, not 4**.
Details under "MTP overlay" below.

Code quality on these shards: **HumanEval pass@1 0.945 ± 0.018** (164 problems, Inspect AI, Docker
sandbox). GSM8K with drafts on: **0.980 ± 0.010**, unchanged from the no-drafter run.

Engine A/B and caveats: **[discussion #1](https://huggingface.co/dank02/GLM-5.3-Flash-EXL3-2.66bpw-DankAI/discussions/1)**.

> **About the "`quantization_config.bits` must be an int" warning.** Hugging Face runs Transformers'
> config validator over `config.json`, and that schema expects an integer bit-width. EXL3 records the
> real figure, **2.66 bpw**, which is fractional by design. The warning is cosmetic: Transformers
> cannot load an EXL3 checkpoint at all, and ExLlamaV3/TensorFold derive the layout from the trellis
> tensors themselves (plus the named `head_bits` / `mtp_bits` keys) rather than from this field.
> Rounding it to an integer would silence the badge by making the config lie about the format, so it
> stays honest instead.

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
DRAFTER=none        # this pack's MTP head is quantized at mtp_bits 4; TF's draft path needs it as a .weight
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

- **Decode 44.7 → 31.4 with MTP, 21.6 without.** Her run uses a DFlash2 4-bit drafter. This pack ships
  an MTP head, but the converter stores its projection quantized, so `DRAFTER=mtp` fails until the
  overlay below is applied:

  ```
  error: checkpoint has no tensor model.language_model.layers.45.eh_proj.weight
  tensorfold: the native CUDA engine cannot load /model with its own glue kernels (MissingTensor)
  ```

  The gap that remains (31.4 vs 44.7) is the drafter: MTP accepts ~2.2 tokens per draft here
  (116 content chunks for 256 tokens), where a dedicated 4-bit DFlash2 model drafts more aggressively.
  *Correction:* an earlier version of this card said the upstream contained **zero** `layers.45.*`
  tensors. That was wrong — it came from searching for keys named `mtp`/`nextn` instead of the extra
  layer, and the claim was published before the tensor list was checked properly.
- **Concurrency 76 → ~21.** Re-measured on these shards: 21.4 tok/s decode at c1, and 20.8 aggregate at
  c4 (per-stream 5.29 / 4.97 / 5.12 / 5.54). The aggregate does not move with streams — extra users buy
  latency, not capacity. That is the arithmetic, not a tuning miss: 16B active parameters at 2.66 bpw is
  ~5.3 GB read per token, and GB10's ~273 GB/s puts the whole-batch ceiling near 51 tok/s, well under
  her 76. With the MTP overlay the single-stream rate rises to 31.4, but only one stream fits.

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

## MTP overlay — 31.4 tok/s instead of 21.6

The checkpoint ships an MTP head at `model.language_model.layers.45.*` (1,760 tensors in the FP8 source,
3,508 here) and `config.json` records `mtp_bits: 4`. TensorFold's draft path wants that layer's
projection **unquantized**, and the converter writes it as EXL3 (`eh_proj.trellis/.suh/.svh/.mul1`), so
`DRAFTER=mtp` fails with `MissingTensor` until you patch it.

Only the projection needs to be bf16 — 64 MiB, not the whole layer. Make an overlay copy:

```bash
# 1. one tensor, bf16, from the FP8 source
python - <<'PY'
from safetensors import safe_open
from safetensors.torch import save_file
K = "model.language_model.layers.45.eh_proj.weight"
with safe_open("/path/GLM-5.3-Flash-FP8/model-00001-of-00062.safetensors", framework="pt") as f:
    t = f.get_tensor(K).to("bfloat16").contiguous()
save_file({K: t}, "mtp-eh_proj.safetensors")
PY
# 2. hardlink the 16 shards into a new dir, copy the small files, add the overlay
# 3. in model.safetensors.index.json: delete the four eh_proj.{trellis,suh,svh,mul1} entries,
#    add  "...eh_proj.weight": "mtp-eh_proj.safetensors"
```

Then serve that directory with `DRAFTER=mtp PARALLEL=1`.

| | no drafter | MTP overlay |
|---|---:|---:|
| decode, 256-token runs | 21.6 tok/s | **31.4 tok/s** (+45%) |
| delivered tokens | 256 | 256 |
| model in memory | 103.22 GiB | 107.39 GiB |
| streams that fit | 4 | **1** |

Measured on the same four prompts and the same protocol as the decode row above. Draft acceptance is
visible in the stream: 116 content chunks for 256 tokens, i.e. ~2.2 tokens per draft.

**Why not `-mb 16` instead of an overlay?** Because the whole MTP layer at bf16 is ~15.3 GB against
3.83 GB at 4 bpw — a ~115 GiB model that leaves no room for KV cache. The overlay exists precisely
because the draft path needs one tensor, not the layer.

Quality with drafts on does not move: GSM8K **0.980 ± 0.010** (n=200, same items), against 0.975 ± 0.011
without. The GSM8K run also finished faster — 16m21s against 22m18s.

## Field tests, not just benchmarks

Run on the MTP build after publication; scripts and raw output are in the repo.

| test | result | what it means |
|---|---|---|
| Needle in a haystack, 10 probes each at 7.1k and 26.5k tokens, 10/50/90% depth | **20/20** | it retrieves at depth, not just fast prefill |
| Soak: 200 sequential requests, 256-token answers | **200/200**, p50 10.19 s, p95 10.82 s | memory floor 3.7 GB, no drift, swap never touched |
| Tool use: 8 multi-step tasks, 3 tools, agent loop | **8/8**, 0 malformed calls | emits valid JSON arguments and chains calls |
| Vision: realistic invoice, full page + table crop + small print + blank control | **12/12 fields** | line items, totals, routing number all exact; blank image correctly answered NONE |
| Real repo: two planted bugs, 4 failing tests, edit-and-verify loop | **green in 13.5 s**, 5 calls, tests untouched | it fixes code rather than describing a fix |

**Image size is configurable in this recipe.** The engine's stock limits — 10 MB encoded, 8192 px a side,
16 MP decoded — are defaults, not a wall: recipe patch `0094` reads two environment variables (the same
change is upstream as [#7942](https://github.com/ashhart/TensorFold/pull/7942), shipping in the next release):

```bash
export TENSORFOLD_VISION_MAX_SIDE=16384        # pixels a side (stock 8192)
export TENSORFOLD_VISION_MAX_PIXELS=89478485   # total pixels (stock 16,777,216)
```

Measured with those set, one image per request, no tiling:

| image | before | now |
|---|---|---|
| 4576x3900 invoice, 17.8 MP, 0.52 MB | `400 image 1 exceeds the limits` | **accepted**, 30.6 s, 4,093 prompt tokens, full page transcribed |
| A4 at 600 dpi, 4960x7016, 34.8 MP, 0.97 MB | refused | **accepted**, 14.0 s, 4,011 prompt tokens, **4/4 fields exact** (invoice no., total, qty, remit) |
| 10,000x10,000, 100 MP | refused | refused as undecodable — the hard ceiling is Pillow's bomb bound, 89,478,485 px |

Two things this does not buy. Prompt tokens stay at ~4.0k at both sizes, because the tower resizes into its
visual-token budget: more megapixels gets the page through the door, but detail past that budget comes from
`--vision-image-tokens`, not resolution. And on a stock build the client workarounds still apply — downscale
to 1600 px, or tile 2x2 / 3x3 — both measured 6/6 fields.

**PDF input works** behind `--vision --vision-pdf` (PDFium, chromium/7725), which is enabled in this recipe.
One trap: GB10 is **aarch64**, so the PDFium library must be the arm64 build — the x86_64
`pdfium-linux-x64` archive fails with the same generic "libpdfium.so is required" message and no hint about
architecture. With `pdfium-linux-arm64.tgz` a PDF page reads in 13 s and returns the same fields as the image
path. The same limits govern PDF page rasterization; with the raised values a page rasterizes at its native size.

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

- **No eval against the FP8 source.** No KLD and no benchmark-suite comparison against the source
  weights. Quality evidence on **these** shards is GSM8K: **0.975 ± 0.011** at default sampling and
  **0.980 ± 0.010** at temperature 0 (Inspect AI, n=200, 5-shot, `max_tokens 2500`), measured through
  TensorFold's own OpenAI-compatible endpoint, plus the vision OCR probes above.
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
