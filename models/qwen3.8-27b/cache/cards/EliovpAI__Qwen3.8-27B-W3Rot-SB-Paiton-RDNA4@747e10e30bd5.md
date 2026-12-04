---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: paiton
pipeline_tag: text-generation
inference: false
tags: [paiton, vllm, amd, rocm, rdna4, gfx1201, int3, w3sb, 3-bit, gptq, hadamard, w3a4, dflash2, speculative-decoding]
---

# Qwen3.8 27B rotated 3-bit weights (W3SB) for Paiton on RDNA4

These are 3-bit replacement weights for the decoder projections of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
calibrated with our own GPTQ run on permissively licensed data. They are an add-on to the
[current Paiton Qwen3.8 release](https://github.com/Eliovp-BV/paiton-vllm-plugin/blob/main/models/Qwen3.8-MXFP4-DFlash2/README.md) on one
AMD Radeon AI PRO R9700, not a standalone checkpoint. The same target checkpoint supplies all other tensors, and the
same DFlash2 drafter is used. Against the previous MXFP4 image, weighted decode rises **19.9 %**, prefill rises
**5–13 %**, and model memory falls from 19.18 to 15.89 GiB. The cost was about 3 points of MMLU-Pro knowledge
recall; the 12 October update recovers an estimated 0.5 to 1 point of it.

**2 December 2026: new 3-bit format (W3SB).** These weights replace the 7 November weights of the earlier
repository. The MLP gate/up, attention q/k/v and Gated DeltaNet `in_proj` projections
now store each weight as h · (2q + b): q is a 3-bit value from −4 to 3, b is one bit shared by 8 neighbouring input
elements, and h is one BF16 step per output row. Each run of 8 weights uses either the even or the odd levels of a
16-level grid, at the same 3.125 bits per weight as before. MLP down, attention o_proj and Gated DeltaNet out_proj keep
INT3 with one BF16 scale per 128 inputs. We ran GPTQ again for the new format and repeated the three scale
distillations of the earlier updates on it. Against the 7 November weights:

- KL divergence to bf16 on 115 held-out texts falls by **8.8 %** (decode) and **5.8 %** (prefill); top-1 agreement
  with bf16 rises by 0.6 and 0.4 points.
- Served on the R9700, five 131K-token documents are predicted better in two of five length buckets (8K to 32K, and
  past 64K) and as well in the other three.
- GSM8K, HumanEval and MMLU-Pro do not change (95.8, 94.5 and 80.0 % against 95.7, 94.5 and 79.8 %).
  On the 80 held-out SWE-bench Verified tasks, on the same image, they solved 46 and 49 in two runs; the 7 November
  weights solved 47. Paired per task, that is no change (p 0.80 and 1.00).
- With image r8, prompts of 2K to 56K tokens are read 2.5 to 3.0 % faster than with the 7 November weights. A decode step takes the same time as on r7 (within 0.5 %) when both draft the same number of
  tokens. Tokens per second follow how many drafted tokens each set of weights accepts, and that varies by prompt:
  +11.7 % with four requests and −2.2 % with eight on two prompt sets.

These weights need image r8 (`qwen38-rocm102-vllm032-20261202-r8`) or newer: image r7 and older refuse them at start, and the
launcher says so before it starts the container ([details](#w3sb-update-date)).

**Earlier weights.** The 3-bit weights from 26 September to 7 November 2026 are in [EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4),
with their card. These weights continue that line: the same rotation, calibration data and scale-distillation data,
and the same history of accuracy updates, listed under [Method](#method) and [Accuracy](#accuracy) below. The
7 November weights are at revision `aee42dfdb78e851462743120a575bf2d6f7b9882` there; they run on image r7 and on r8.

**GPU:** Radeon AI PRO R9700 (`gfx1201`, 32 GB) · **Size:** 9.56 GB · **Context:** 65,536 by default, up to 262,144 (524,288 opt-in) · **Cache:** up to 628,877 tokens, 555,128 with images · **Text weights**

## Requirements

| Component | Requirement |
|---|---|
| GPU | One AMD Radeon AI PRO R9700 (`gfx1201`, RDNA4, 32 GB) |
| Host | Linux x86-64, Python 3, Docker, AMD GPU device access (`/dev/kfd`, `/dev/dri`) |
| Runtime image | `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm102-vllm032-20261202-r8@sha256:fef7eb581183deda93187741642dc639e5509c461c82fd194e1d279f1110c463` (ROCm 10.2, vLLM 0.32) |
| Launcher | `models/Qwen3.8-MXFP4-DFlash2/run-3bit.sh` in the [public plugin repository](https://github.com/Eliovp-BV/paiton-vllm-plugin) |
| Target checkpoint | [`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/tree/f0b7c9e722f5565102fff8481c99e4d86ae099c7) at `f0b7c9e722f5565102fff8481c99e4d86ae099c7` |
| Draft checkpoint | [`tcclaviger/Qwen3.8-27B-DFlash2-FP8`](https://huggingface.co/tcclaviger/Qwen3.8-27B-DFlash2-FP8/tree/ee0cb26a8279b7910cc28d82a8a3e15e4728d56f) at `ee0cb26a8279b7910cc28d82a8a3e15e4728d56f` |
| These weights | This repository at `f02c4a0d59703039a7208ea542120b12c50188f1` |

Use exactly these revisions. The rotated Gated DeltaNet b/a rows were derived from the target revision's bytes.

## Quick start

```bash
git clone --depth 1 https://github.com/Eliovp-BV/paiton-vllm-plugin.git
cd paiton-vllm-plugin

export PAITON_TARGET_DIR="$PWD/model-cache/qwen38-nvfp4"
export PAITON_DRAFT_DIR="$PWD/model-cache/qwen38-dflash2"
export PAITON_W3ROT_DIR="$PWD/model-cache/qwen38-w3rot-sb"
export PAITON_CACHE_DIR="$PWD/runtime-cache/qwen38-rocm10-20261118"
mkdir -p "$PAITON_TARGET_DIR" "$PAITON_DRAFT_DIR" "$PAITON_W3ROT_DIR" "$PAITON_CACHE_DIR"

hf download unsloth/Qwen3.8-27B-NVFP4 \
  --revision f0b7c9e722f5565102fff8481c99e4d86ae099c7 --local-dir "$PAITON_TARGET_DIR"
hf download tcclaviger/Qwen3.8-27B-DFlash2-FP8 \
  --revision ee0cb26a8279b7910cc28d82a8a3e15e4728d56f --local-dir "$PAITON_DRAFT_DIR"
hf download EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4 \
  --revision f02c4a0d59703039a7208ea542120b12c50188f1 --local-dir "$PAITON_W3ROT_DIR"
(cd "$PAITON_W3ROT_DIR" && sha256sum -c SHA256SUMS)

bash models/Qwen3.8-MXFP4-DFlash2/run-3bit.sh
```

Already cloned it? Run `git pull` first; the launcher pins the image above. `run-3bit.sh` serves these 3-bit
weights from `PAITON_W3ROT_DIR`. The image serves the 3-bit weights only: the MXFP4 path (`run-mxfp4.sh`) runs on
image r5 with the launcher of tag `qwen38-rocm10-vllm029-20261123-r5`. Pick one mode by
adding its flag, e.g. `bash models/Qwen3.8-MXFP4-DFlash2/run-3bit.sh --mode long`:

What you get with these weights (one R9700; all commands start with `bash models/Qwen3.8-MXFP4-DFlash2/`):

| You run | Per request (prompt + output) | Shared cache (text) | Cache with `--vision` | Full-length requests that fit together | Prefix caching |
| --- | ---: | ---: | ---: | --- | --- |
| `run-3bit.sh --mode long-kv4`: **coding agents, long documents, screenshots** | 262,144 | **628,877** | **555,128** | 2 (plus one of 100K) | yes |
| `run-3bit.sh --mode long-kv4 --extend-cache` | 262,144 | 628,877 on the GPU, plus about 0.7M to 2.8M in system RAM or on an NVMe/SSD | – | 2 | yes, also after a restart |
| `run-3bit.sh --mode long` | 262,144 (245,000 with images) | 316,325 | 253,298 | 1, plus short ones | yes |
| `run-3bit.sh --mode long-512k` (experimental) | 524,288 | 594,290 | – | 1, plus short ones | yes |
| `run-3bit.sh` (the default, `--mode 65k`): fast everyday chat | 65,536 | 393,216 | 278,050 | 6 | no |

Every mode takes up to eight requests at once and uses the checkpoint's FP8 output head (since the 11 October
launcher update). `--mode long-kv4` keeps the embedding table (2.4 GiB) in pinned
system RAM, uses a 4-bit KV cache, and reads long text-only prompts in
2,048-token steps so short questions from other users are answered meanwhile (about 0.7 s instead of 5.9 s during a
64K read). `--mode long-512k` applies the model's official long-context scaling to every request. Images up to 4K
are read at full resolution. The [plugin README](https://github.com/Eliovp-BV/paiton-vllm-plugin/blob/main/models/Qwen3.8-MXFP4-DFlash2/README.md#what-you-get) has the same table for the MXFP4 path
(`run-mxfp4.sh`), what each row gives up, and the measurements.
Earlier images stay runnable with `--image`; the
[plugin README](https://github.com/Eliovp-BV/paiton-vllm-plugin/blob/main/models/Qwen3.8-MXFP4-DFlash2/README.md#run-an-earlier-release)
lists their exact references.
Once the server is ready, it accepts OpenAI-compatible requests at `http://127.0.0.1:18982/v1` with API model
name `Qwen3.8`.

## Method

The MLP, attention and Gated DeltaNet projections of all 64 layers (24.3 billion weights) take 3.125 bits per weight
in two formats. Since the 2 December 2026 weights, MLP gate/up, attention q/k/v and Gated DeltaNet `in_proj` use W3SB:
weight = h · (2q + b), with a 3-bit q from −4 to 3 per weight, one bit b per 8 consecutive input elements and one
signed BF16 step h per output row. These projections are stored in a block-diagonal Hadamard-128 basis, and the
runtime rotates their inputs to match. MLP down, attention o_proj and Gated DeltaNet out_proj are symmetric INT3 with
one BF16 scale per 128 input elements.

GPTQ for W3SB ran on the same calibration data as the earlier weights (292,864 tokens) with two changes. The row step
is searched before the sweep, and at each 8-column boundary both values of the shared bit are tried with GPTQ's own
error feedback; each row keeps the bit with the lower GPTQ loss. After the sweep, h is refit per row by least squares
with the codes fixed. The INT3 projections were quantized again with the method below.

The three scale distillations described below then ran again, in order and with their recipes and data: all row
steps and group scales on the 12 October data, all of them on the 24 October data, then the MLP gate/up row steps of
layers 32 to 63 on the agent trajectories of the 7 November update. That set now leaves out the one trajectory that
quotes GPL-2.0 code (pylint). No 3-bit code changed during distillation.

At prefill, the W3SB projections take 4-bit activations with an integer multiplier per 128-element group on a
per-token step, so the kernel adds the products of codes and activations in integers and applies the scales once per
group. The INT3 projections, and all projections during decode, take FP8 activations.

### Weights up to 7 November 2026

Until the 7 November weights, all these projections were symmetric INT3 with one BF16 scale per 128 input elements, and
MLP gate/up, attention q/k/v and Gated DeltaNet `in_proj` were stored in the same Hadamard-128 basis.

We ran sequential GPTQ in the rotated basis with an MSE scale search on 292,864 tokens of permissively licensed
data. [CALIBRATION.md](CALIBRATION.md) lists the sources.

In the first scale distillation (12 October 2026), starting from the GPTQ result, the BF16 group scales of all 64
layers were trained end to end so that the 3-bit model's next-token distributions match bf16 Qwen3.8-27B: KL
divergence on assistant and plain-text tokens, under both serving policies (FP8 activations for decode, 4-bit for
prefill). Each scale could move by −18 % to +22 %, and no 3-bit code changed. The data were 5.16 million tokens
(57 % code) from seven of the permissively licensed sources in [CALIBRATION.md](CALIBRATION.md), decontaminated
against the evaluation sets; the manifest's `finetune` block lists them with revisions and licenses.

The second scale distillation (24 October 2026) used the same objective, starting from the 12 October scales, on
4.2 million new tokens (about a third code; also math, chat, multilingual, science and textbook text) from the
permissively licensed sources in [CALIBRATION.md](CALIBRATION.md), none shared with the 12 October data and
decontaminated against the evaluation sets. Each scale could again move by −18 % to +22 % from its 12 October
value, and no 3-bit code changed.

The agentic scale distillation (7 November 2026) used the same objective, starting from the 24 October scales, with
only the MLP gate and up scales of layers 32 to 63 trainable (where the 3-bit model's KL to bf16 on agent
conversations was largest). It trained on 177 bf16 agent trajectories on SWE-bench Verified tasks (2.09 million
tokens, up to 32K tokens each; assistant positions only) mixed with 300 rows (0.68 million tokens) of the 24 October
data; these weights are the snapshot after 48 of the 119 steps of one epoch. 2.41 million of 190.1 million scales changed, no 3-bit code. The SWE-bench tasks used for
training and the 80 test tasks are disjoint. [CALIBRATION.md](CALIBRATION.md) lists the data and its licenses.

During prefill, the rotated projections take 4-bit activations, scaled per token and per 128-element group. The
other projections, and all projections during decode, take 8-bit (FP8) activations. Native RDNA4 kernels in the
Paiton image run these weights. All other tensors come from the pinned target checkpoint.

## Accuracy

<a id="w3sb-update-date"></a>

### W3SB weights, 2 December 2026

**Closeness to bf16** (emulated serving arithmetic on MI355X GPUs, both activation policies; the 7 November weights
re-run in the same evaluation; 4,000-resample bootstrap over texts, 95 % intervals):

| Metric | 7 November weights | These weights | Change [95 % CI] |
|---|---:|---:|---:|
| **KL to bf16, decode** (115 held-out chats, code, math, tool calls, documents) | 0.0677 | 0.0617 | **−8.8 %** [−13.2, −4.4] |
| **KL to bf16, prefill** (4-bit activations, same texts) | 0.0821 | 0.0773 | **−5.8 %** [−8.9, −2.4] |
| Top-1 agreement with bf16, decode / prefill | 89.56 / 88.41 % | 90.17 / 88.77 % | **+0.61 [+0.36, +0.87] / +0.36 [+0.05, +0.61] points** |
| Long documents (22, 8K to 32K tokens), KL in each position bucket | | | decode −6.7 to −9.3 %, prefill −4.5 to −7.6 %, all significant |
| 131K-token documents (5), all positions, KL decode / prefill | 0.2454 / 0.2780 | 0.2304 / 0.2652 | **−6.1 % / −4.6 %**, every bucket better |
| 131K-token documents: gap in log-likelihood to bf16, decode / prefill | +0.175 / +0.205 | +0.163 / +0.195 | −0.012 / −0.011 nats |

By category (decode), chat, code, long text, math, multilingual and plain text come significantly closer to bf16.
Agent conversations, knowledge, science and tool calls change by less than the noise (+0.003 to −0.001).

**Served on the R9700** (131K-token documents, `--mode long-kv4`, token log-likelihood of the true next token, paired
bootstrap over documents and 1,024-token chunks, one-sided 99 % per bucket; measured with the launch settings of image
r6, BF16 output head, for both columns):

| Position bucket | 7 November weights (NLL) | These weights (NLL) | Change | Verdict |
|---|---:|---:|---:|---|
| 0-2K | 0.9989 | 0.9930 | −0.6 % | equal |
| 2-8K | 1.3776 | 1.3725 | −0.4 % | equal |
| 8-32K | 1.2701 | 1.2532 | −1.3 % | better |
| 32-64K | 1.3765 | 1.3697 | −0.5 % | equal |
| 64K+ | 1.4101 | 1.3989 | −0.8 % | better |

**Served tasks** (one R9700, the 65K default mode, thinking on, the same questions and seeds; the 7 November weights on
image r7, these weights on the W3SB kernels of image r8; measured with the launch settings of image r6, BF16
output head, for both columns; paired per question, exact McNemar test):

| Task | 7 November weights | These weights | Change [95 % CI], p |
|---|---:|---:|---|
| GSM8K (1,319) | 95.7 % | 95.8 % | +0.1 [−0.9, +1.0] points, p 1.00 |
| HumanEval (164) | 94.5 % | 94.5 % | +0.0 [−2.9, +2.9] points, p 1.00 |
| MMLU-Pro (1,400) | 79.8 % | 80.0 % | +0.2 [−1.3, +1.7] points, p 0.85 |

No change is significant. The 7 November weights scored 95.8, 97.0 and 79.5 % in their November run on image r2;
HumanEval moves between 92 and 97 % from run to run.

**SWE-bench Verified, the same 80 held-out tasks** and agent settings as the 7 November update below (mini-swe-agent
2.4.6, 250-step limit, temperature 0.7, thinking off, `--mode long-kv4`, 8 agents), all runs on image r7 with the W3SB
kernels of image r8, 1 and 2 December:

| | 7 November weights | These weights, run 1 | These weights, run 2 |
|---|---:|---:|---:|
| Tasks solved | 47 | 46 | 49 |
| Tasks where the agent looped (the same command 3+ times in a row) | 9 | 12 | 9 |
| Tasks stopped by the 250-step limit | 12 | 13 | 10 |

Paired per task against the 7 November weights: run 1 solved 12 tasks the 7 November weights did not and missed 13
(exact McNemar p 1.00), run 2 solved 9 and missed 7 (p 0.80). The two runs of these weights differ from each other
by 8 and 11 tasks. So the table shows no change in either direction. In their November run on the 5 October image,
the 7 November weights solved 49.

In the subsections of the earlier updates below, "these weights" means the weights of that update.

### Agentic update, 7 November 2026

**SWE-bench Verified, 80 held-out tasks** (random, seed 20261105, chosen without looking at outcomes; disjoint from the
training tasks). mini-swe-agent 2.4.6, 250-step limit, temperature 0.7, thinking off, one R9700 with
`run-3bit.sh --mode long-kv4` on the 5 October image; graded with the official SWE-bench harness. Both 3-bit columns were run
on the same tasks in the same period; paired per task, exact McNemar test.

| | 24 October weights | These weights | Paired test |
|---|---:|---:|---|
| Tasks solved | 41 | 49 | 14 only here, 6 only 24 Oct; p 0.12, **not significant** |
| Tasks where the agent looped (the same command 3+ times in a row) | 16 | 7 | p 0.078, borderline |
| Tasks stopped by the 250-step limit | 20 | 12 | p 0.13 |
| For scale: bf16 Qwen3.8-27B (datacenter GPU, same agent settings) | 58 | | |

Agent runs at temperature 0.7 vary between runs: an earlier run of the 24 October weights on the same 80 tasks solved
39.

**SWE-bench Verified, all 500 tasks** (8 November). The same agent settings and mode, one R9700 per run: these weights
on the 7 November image r2, the 24 October weights on the 5 October image (run of 3-5 November), bf16 Qwen3.8-27B on a
datacenter GPU. One run each, paired per task, exact McNemar test. The held-out 250 are the second half of the task
list (by instance id); none of them was used for training.

| | bf16 | 24 October weights | These weights | These vs 24 October | These vs bf16 |
|---|---:|---:|---:|---|---|
| Solved, all 500 | 390 | 284 | 323 | 81 only here, 42 only 24 Oct; p 0.0006 | 25 vs 92; p < 0.0001 |
| Solved, held-out 250 | 191 | 134 | 165 | 48 vs 17; p 0.0002 | 17 vs 43; p 0.001 |
| Looped, all 500 | 12 | 89 | 67 | p 0.03 | p < 0.0001 |
| Stopped by the step limit, all 500 | 8 | 107 | 69 | p 0.0003 | |

These weights solve more tasks than the 24 October weights and loop less; both differences are significant. They still
solve significantly fewer tasks than bf16. The 80 tasks above, which we used to choose these weights, lie inside the
held-out 250; on the other 170 these weights solved 110 against 95 (p 0.04). On the 197 training tasks the two 3-bit
weights are not significantly different (137 vs 145, p 0.26). The two 3-bit runs used different images, so they
compare the weights on solved tasks and loops, but not on time or energy.

**Served tasks** (one R9700, the 65K default mode, thinking on; these weights on the 7 November image r2, the
24 October weights on the 5 October image; paired on the same questions and seeds):

| Task | bf16 (datacenter GPU) | 24 October weights | These weights | Change against 24 October [95 % CI], exact McNemar p |
|---|---:|---:|---:|---|
| GSM8K (1,319) | 95.5 % | 95.8 % | 95.8 % | −0.1 [−1.0, +0.9] points, p 1.00 |
| HumanEval (164) | 95.7 % | 93.3 % | 97.0 % | +3.7 [+0.3, +7.0] points, p 0.07 |
| MMLU-Pro (1,400) | 81.5 % | 79.3 % | 79.5 % | +0.2 [−1.3, +1.7] points, p 0.85 |

No change against the 24 October weights is significant. Against bf16 these weights are within noise on GSM8K and
HumanEval and 2.0 points lower on MMLU-Pro (p 0.02). Until 8 November the bf16 column showed the bf16 scores of Qwen3.8
Flash Next by mistake; it now shows Qwen3.8 27B, measured with the same questions and seeds. HumanEval with these weights scored 92.1 % in an earlier run on the 5 October image and
97.0 % here (sampling diverges between images on long reasoning paths), so we read it as run-to-run variance, not a gain.

**Closeness to bf16** (emulated serving arithmetic, both policies; change against the 24 October weights):

| Metric | Change |
|---|---|
| KL to bf16 on 20 held-out agent trajectories, prefill / decode | **−3.0 %** [−3.9, −2.2] / **−4.1 %** |
| KL to bf16 on general text, decode / prefill | +3.5 % [−0.1, +7.8] / +1.8 % (not significant) |
| Decode top-1 agreement with bf16 | −0.32 points (significant) |
| Long documents 8K-32K, decode / prefill | +0.06 % / −0.5 % |
| 131K-token documents, decode / prefill | −0.11 % / +0.08 % |

So these weights trade a little general-text closeness for closeness on agent conversations.

### Accuracy update, 24 October 2026

Each row pairs these weights with the 12 October weights (`3ef7eb14`) on identical inputs, with a 95 % bootstrap
interval over documents, defined as in the 12 October table below. The R9700 rows come from the Paiton image
served with `run-3bit.sh --mode long-kv4`.

| Metric | 12 October weights | These weights | Change [95 % CI] |
|---|---:|---:|---:|
| **R9700, served:** KL to bf16 (top-20 log-probabilities, 40 texts) | 0.1395 | 0.1353 | **−3.0 %** [−6.4, −0.4] |
| R9700, served: top-1 agreement with bf16 | 88.14 % | 88.29 % | +0.15 points [−0.13, +0.42] |
| R9700, served: 131K-token documents (5), log-likelihood in each length bucket | – | – | none worse, 64K+ better |
| KL to bf16, decode (115 held-out texts) | 0.0673 | 0.0654 | **−2.9 %** [−5.1, −1.0] |
| KL to bf16, prefill (4-bit activations) | 0.0819 | 0.0807 | −1.5 % [−4.0, +1.0] |
| Gap in log-likelihood to bf16, decode / prefill | 0.036 / 0.046 nats | 0.028 / 0.038 nats | **−22 % / −17 %** |
| Long documents (22, 8K to 32K tokens), KL decode / prefill | 0.0746 / 0.0909 | 0.0728 / 0.0888 | −2.4 / −2.2 %, every bucket better |
| 131K-token documents (5), KL decode / prefill | 0.249 / 0.282 | 0.246 / 0.278 | −1.3 / −1.4 %, every bucket better |
| MMLU-Pro subset (1,400), answer log-likelihood, prefill / decode | 62.93 / 63.00 % | 62.36 / 63.00 % | −0.57 [−2.07, +0.93] / 0.00 points |

Knowledge (−8 %), chat (−6 %) and tool-calling agents (−6 %) gain most in decode KL; code is unchanged within
noise (+1 %).

GSM8K 5-shot, HumanEval and the MMLU-Pro subset, with the same prompts and seeds as below, run on a bf16 copy of
each set of weights (weight-only, no activation quantisation) give 95.45 / 94.51 / 63.50 % against
95.53 / 93.90 / 62.86 % for the 12 October weights. No difference is significant (McNemar p 1.0 / 1.0 / 0.11).

Speed is unchanged: same image, launcher and kernels. With `--mode long-kv4` on one R9700, BetterBench 0.6.0
weighted decode reads 169.1 against 169.3 tok/s, and 484.3 against 479.1 tok/s at eight requests. The decode step
is 28.8–29.0 ms with either weights. In the default mode the weighted decode reads 155.5 against 155.9 tok/s, and
565.9 against 564.0 tok/s at eight requests. LocalMaxxing runs the same number of decode steps per second (about 34
at one request). Its single-prompt c1 figure moves with draft acceptance on that one prompt (116.7 against 125.5
tok/s in the median runs).

### Accuracy update, 12 October 2026

Each row pairs the 12 October weights with the 26 September weights (`7a2e3d70`) on identical inputs, with a 95 % bootstrap
interval over documents. KL is KL(bf16 ‖ 3-bit) of the next-token distribution, averaged over assistant and
plain-text tokens; top-1 is how often the 3-bit model's most likely next token is also bf16's. The first rows
reproduce the runtime's arithmetic under both activation policies on MI355X GPUs; the R9700 rows come from the
Paiton image itself.

| Metric | 26 September weights (`7a2e3d70`) | 12 October weights (`3ef7eb14`) | Change [95 % CI] |
|---|---:|---:|---:|
| **KL to bf16, decode** (115 held-out chats, code, math, tool calls, documents) | 0.0851 | 0.0673 | **−20.9 %** [−29.8, −14.1] |
| **KL to bf16, prefill** (4-bit activations, same texts) | 0.1074 | 0.0818 | **−23.8 %** [−39.5, −13.1] |
| Top-1 agreement with bf16, decode / prefill | 88.66 / 87.36 % | 89.70 / 88.38 % | **+1.0 / +1.0 points** |
| Long documents (22, 8K to 32K tokens), KL decode / prefill | 0.0806 / 0.0975 | 0.0746 / 0.0909 | −7.5 / −6.8 % |
| the same, positions beyond 8K tokens | 0.0632 / 0.0770 | 0.0578 / 0.0710 | −8.6 / −7.9 % |
| 131K-token documents (5), KL in each length bucket up to 128K | 0.20 to 0.37 | 0.19 to 0.36 | −2.3 to −4.0 %, every bucket better |
| MMLU-Pro subset (1,400), answer log-likelihood, prefill / decode; bf16: 65.29 % | 61.36 / 62.43 % | 62.93 / 63.00 % | about +0.5 to +1 point (see below) |
| **R9700, served:** KL to bf16 (top-20 log-probabilities, 40 texts) | 0.1732 | 0.1395 | **−19.5 %** [−36.8, −8.5] |
| R9700, served: top-1 agreement with bf16 | 86.90 % | 88.14 % | +1.2 points [+0.6, +2.1] |

No category gets worse under either policy. Chat, code and math gain the most (decode KL −41 %, −35 % and −22 %);
knowledge questions (−1 % decode, −6 % prefill) and tool calls under prefill (−0.7 %) gain least, within noise.

On long context, the gain is smaller at 131K tokens than on shorter texts, but every bucket improves, from the first
8K tokens to 128K. On the R9700, the served 131K check found the new weights better or equal in every bucket.

On MMLU-Pro, this training run scores +1.57 / +0.57 points (prefill / decode policy), a second run with another
seed +0.57 / +0.79 points; the paired intervals include zero. We read this as about +0.5 to +1 point of the 2.9 to
3.9 points by which the previous weights trailed bf16 in this scoring.

Speed is unchanged, as the format and kernels are the same. On one R9700 with the current launcher and image
(`--mode long-kv4`), the decode step takes 28.7–28.9 ms and the first token 66 ms (p50) with either weights, and
prefill from 2K to 64K tokens is within 0.3 %. BetterBench weighted decode reads 170.1 against 172.8 tok/s, and
482.2 against 481.9 tok/s at eight requests; the single-stream difference comes from speculative-decoding
acceptance on replayed conversations, not from kernel speed.

Outputs differ from the previous weights, greedy ones included. The GSM8K, HumanEval, needle and long-session
results below were measured with the 26 September weights and were not re-run for this update.

### Previous weights, 26 September 2026

These results were measured in-model on 2026-09-26 with the Paiton image and the previous weights, using greedy
decoding with thinking off. Each benchmark is paired against the MXFP4 image on identical items. Δ is in points
with a normal-approximation 95 % CI, and p is the exact McNemar test.

| Benchmark | MXFP4 | Previous weights (W3A4) | Δ [95 % CI] | McNemar p |
|---|---:|---:|---:|---:|
| GSM8K 5-shot (1,319) | 95.68 % | 95.30 % | −0.38 [−1.44, +0.68] | 0.58 |
| HumanEval pass@1 (164) | 95.12 % | 93.90 % | −1.22 [−4.99, +2.56] | 0.75 |
| MMLU-Pro subset, 0-shot direct answer (14 × 100) | 62.57 % | 59.71 % | −2.86 [−4.81, −0.90] | 0.005 |
| Needle at 61,440 tokens (80) | 100 % | 100 % | 0 | 1 |

DFlash2 mean acceptance length relative to MXFP4 changes by +0.1 % on 38 chat prompts, −0.4 % on GSM8K,
+2.8 % on HumanEval, +1.8 % on MMLU-Pro and +2.0 % on the needle test.

Math, code and long-context retrieval stay within noise. Knowledge recall drops by about 3 MMLU-Pro points,
which is the trade-off of 3-bit weights. The MXFP4 path (`run-mxfp4.sh`) remains the choice for maximum
knowledge accuracy.

**Long coding sessions.** In 20-turn coding sessions that grow from about 100K to 181K tokens, with a new
HumanEval+ task every turn (8 sessions, 160 tasks), `--mode long-kv4` with the previous weights solved **87.5 %** of the
tasks with no decline from the first turns to the last (change per turn 0.00, 95 % interval −0.71 to +0.64), against
83.75 % for MXFP4 in `--mode long`. Cached turns started in 3.1 to 4.1 s and decoded code at about 210 tok/s
([full table](https://github.com/Eliovp-BV/paiton-vllm-plugin/blob/main/models/Qwen3.8-MXFP4-DFlash2/README.md#long-coding-sessions)).

## Performance

These weights on the W3SB kernels of image r8 (added to image r7 for this measurement) against image r7 with the
7 November weights, one R9700 at 300 W, a fresh server for every run, in the order r7, new, new, r7. Each number is the mean of the two runs per image. Per draft step
is the server's decode time divided by its draft steps.

| Measured | 7 November weights | These weights | Change |
|---|---:|---:|---:|
| Prompt reading, 2K / 8K / 32K / 56K tokens, tok/s | 4,275 / 4,431 / 4,208 / 3,920 | 4,380 / 4,565 / 4,311 / 4,019 | +2.5 / +3.0 / +2.5 / +2.5 % |
| One request, greedy, decode per draft step | 26.71 ms | 26.72 ms | 0.0 % |
| One request, greedy, tok/s | 173.2 | 173.7 | +0.3 % |
| Four requests, one prompt per batch, 512 tokens each, tok/s | 362.4 | 404.9 | +11.7 % |
| Eight requests, one prompt per batch, 512 tokens each, tok/s | 661.7 | 647.2 | −2.2 % |
| `--mode long-kv4`, agent conversation at about 200K tokens, decode per draft step | 35.19 ms | 35.34 ms | +0.4 % |
| `--mode long-kv4 --vision`, one request, decode per draft step | 28.32 ms | 28.41 ms | +0.3 % |
| `--mode long-512k`, reading a new 300K / 500K prompt | 147.0 / 335.9 s | 144.8 / 332.3 s | −1.5 / −1.1 % |
| RAM tier, 120K prompt asked again after eviction, first token | 0.334 s | 0.356 s | +6.6 % |
| SSD tier, first token after a restart, 32K / 64K / 128K | 0.615 / 1.125 / 1.758 s | 0.607 / 1.137 / 1.776 s | −1.3 / +1.1 / +1.0 % |
| Start until ready, warm cache, default mode / `--mode long-kv4` | 94.5 / 105.3 s | 96.5 / 104.3 s | within the gap between runs |

When both images draft the same number of tokens per step, a decode step takes the same time (within 0.5 %). The
DFlash2 drafter chooses how many tokens to draft from what it accepted, and these weights accept more drafted tokens
on some prompts and fewer on others, so tokens per second move by prompt in both directions; the two rows with four
and eight requests come from two prompt sets. The RAM-tier re-ask is 22 ms slower in both runs; the restore copy takes the same time,
and a kernel profile found the same time per call for every kernel.
Image r8 also caches the token ids of long prompts in its API server, which makes the first token of a follow-up turn
in a long conversation 34 % sooner at about 200K tokens; its release notes list those rows. On image r8, these
weights against the 7 November weights (one card, mirrored): prompts are read 2.7 to 3.0 % faster, the 25-turn agent
conversation at about 200K tokens takes 3.1 % less time, a decode step takes the same time within 0.4 %, and the
RAM-tier re-ask is 9 ms slower (0.312 against 0.303 s), less than the gap between two runs of one image.

### Against MXFP4, 26 September weights

The benchmark is BetterBench 0.6.0 (quick preset) with the 65K release profile on one R9700, using two fresh
server processes per image. The reference is the previous MXFP4 image, `qwen38-rocm10-vllm029-65k-20260924-r3`.
These runs used the earlier v3 calibration of these weights. Speed does not depend on the calibration data or on
the 12 October scale update, because the tensor format and runtime are identical. Changes are computed from
unrounded values.

| Metric | MXFP4 | These weights | Change |
|---|---:|---:|---:|
| **Weighted decode, tok/s** | **153.8** | **184.4** | **+19.9 %** |
| chat / code / file edit | 121.2 / 179.9 / 179.9 | 135.8 / 226.0 / 195.0 | +12.0 / +25.6 / +8.5 % |
| json / math / prose | 217.5 / 183.8 / 78.5 | 269.0 / 228.9 / 94.7 | +23.7 / +24.5 / +20.7 % |
| reasoning / summarization | 117.8 / 138.4 | 133.5 / 158.4 | +13.3 / +14.4 % |
| Aggregate at 1 / 2 / 4 / 8 requests, tok/s | 122.0 / 204.2 / 308.2 / 425.3 | 148.8 / 249.3 / 368.3 / 492.1 | +22.0 / +22.1 / +19.5 / +15.7 % |
| Prefill at 2K / 8K / 16K, input tok/s | 3,689 / 3,834 / 3,871 | 4,156 / 4,165 / 4,103 | +12.7 / +8.6 / +6.0 % |
| Prefill at 32K / 64K, input tok/s | 3,751 / 3,455 | 3,958 / 3,629 | +5.5 / +5.0 % |

Time to first token shortens by the same factors as prefill throughput. Model memory falls from 19.18 GiB to
15.89 GiB, and the launcher gives the freed VRAM to the KV cache: 250,578 cached tokens instead of 174,634, or 3.8
concurrent 65K-token requests instead of 2.7. Since 28 September, the 65K mode stores that cache in 4 bits by
default with these weights: vLLM reports 393,216 tokens, and six 61K-token requests run together. Its accuracy and long-session checks are in the
[plugin reference](https://github.com/Eliovp-BV/paiton-vllm-plugin/blob/main/models/Qwen3.8-MXFP4-DFlash2/REFERENCE.md#more-context-capacity-4-bit-kv-cache).

## Files and verification

The repository holds 64 layer shards (`w3rot-L00.safetensors` … `w3rot-L63.safetensors`, 1,568 tensors),
`w3rot-index.json`, `w3rot-manifest.json`, `CALIBRATION.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md` and `SHA256SUMS`.
The manifest records the format, per-shard SHA-256, b/a source hashes and calibration provenance, including 33
dataset entries with revisions and licenses. Its `format` is `paiton-w3sb-v1`, and its `w3sb` block names the three
W3SB sites and the encoding: per W3SB projection, `weight_packed` holds q + 4 as a 3-bit stream, `weight_scale` the
shared bits (bit r of word (row, group) is the bit of run r of that 128-element group) and `weight_rscale` the BF16 row
step. The `finetune` block records the three distillation stages with their data hashes. The paths in the `sources`
section refer to the calibration environment.

```bash
sha256sum -c SHA256SUMS
sha256sum w3rot-manifest.json   # 0e80b1946180133d7bb590581e0062cb810bc5ede2d407c69c359fccc4db61b1
```

In [EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4), the 7 November weights' manifest (revision `aee42dfd`) is `fe158c7bcc4e64b5160f68c222702bb7a6296460212d8109f0b70295ca9af5c8`;
the 24 October weights' manifest (revision `ae09a11f`) is `04ace57455f8f54b7cd330f0cfe6741e641a63bbeaf47f43ac58a037db2eaec4`;
the 12 October weights' manifest (revision `3ef7eb14`) is `2d1f6c312a253397ad5c293d4d7a5dc53c6e50de64e58f05f4fa50d59d211f67`;
the 26 September weights' manifest (revision `7a2e3d70`) is `335c5c834fb3f455203908d2b5aff8131aca2fe64ad73d59feddf32247d41a70`.

## Limitations

- These weights need image r8 or newer. With image r7 or older, use the 7 November weights ([EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4),
  revision `aee42dfd`).
- These weights were checked with KL to bf16 (held-out texts, long documents, 131K-token documents), the served
  131K check, GSM8K, HumanEval, MMLU-Pro and the 80 SWE-bench Verified tasks. Needles, long coding sessions and vision accuracy were not
  re-run with these weights. Greedy outputs differ from the 7 November weights.
- The 7 November update was tested on SWE-bench Verified (80 tasks, then all 500), GSM8K, HumanEval, MMLU-Pro and the KL sets above.
  Needles, long coding sessions, vision and the long modes other than `--mode long-kv4` were not re-run with it.
- The weights are lossy. With the previous weights, MMLU-Pro scored about 3 points below MXFP4 (the 12 October
  update recovers an estimated 0.5 to 1 point). Outputs differ from the MXFP4 path, and greedy generations can
  diverge.
- The served task benchmarks were measured with the 26 September weights. The 12 and 24 October updates were checked
  with KL to bf16 on held-out texts, long documents up to 131K tokens, MMLU-Pro log-likelihood and a served check on
  the R9700. The 24 October update also ran GSM8K, HumanEval and MMLU-Pro on a weight-only bf16 copy. Served
  GSM8K, HumanEval, needles and the long coding sessions were not re-run.
- The evaluation covers GSM8K, HumanEval, a 1,400-question MMLU-Pro subset, 38 chat prompts and needle retrieval
  at 61,440 tokens. Multilingual and tool-calling quality are not measured. For the long modes, the plugin reports
  GSM8K, HumanEval and MMLU-Pro with every question placed after a 257K-token document in `--mode long` (95.83 /
  91.46 / 60.29 against 95.30 / 93.90 / 59.71 at short context, within the paired 95 % intervals), and, in
  `--mode long-kv4`, that the 4-bit cache predicts five 131K-token documents as well as the FP8 cache. With
  prefix caching (`--mode long-kv4`), GSM8K, HumanEval, MMLU-Pro and the 61,440-token needle stay within noise of
  the 2 October mode; `--mode long-512k` stays within noise of `--mode long-kv4` on the same tests and found 4 of 4
  planted facts at 300K and at 500K tokens
  ([long-mode results](https://github.com/Eliovp-BV/paiton-vllm-plugin/blob/main/models/Qwen3.8-MXFP4-DFlash2/README.md#current-benchmark-results)).
- Image r8 serves these weights; we measured the default mode, `--mode long-kv4` (with `--vision`, the
  RAM tier and the SSD tier) and `--mode long-512k`. They cover the language model; with `--vision`
  (not in `--mode long-512k`), image input uses the target checkpoint's vision encoder.
  One R9700 only; Transformers, stock vLLM and llama.cpp cannot load them.
- The default 65K mode uses the 4-bit KV cache. The long modes use the FP8 cache (`--mode long`) or the 4-bit
  cache (`--mode long-kv4` and `--mode long-512k`), all three with prefix caching. The MXFP4 path and other
  settings use the FP8 cache.
- `--mode long-kv4` reads a new long prompt about 3 % slower than without prefix caching (7 to 13 % for short prompts) and
  keeps 2.4 GiB of system RAM pinned; a host that cannot pin it gets a 451,879-token cache instead.
  `--mode long-512k` is opt-in: its long-context scaling applies to every request, it needs that system RAM, and a
  500K-token document takes about 6 minutes to read the first time.
- The weights are tied to the pinned target revision and to Paiton's rotation and activation formats.

## License and attribution

These weights are released under [Apache-2.0](LICENSE). They are a quantized derivative of
[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0), and the rotated b/a rows derive from
[unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) (Apache-2.0). The method builds on
GPTQ and [GSQ](https://github.com/IST-DASLab/GSQ) (Apache-2.0). The target checkpoint and the DFlash2 drafter
([tcclaviger/Qwen3.8-27B-DFlash2-FP8](https://huggingface.co/tcclaviger/Qwen3.8-27B-DFlash2-FP8), Apache-2.0)
are not redistributed here. The calibration and scale-distillation data require these attributions:

### QASC

Tushar Khot, Peter Clark, Michal Guerquin, Peter Jansen and Ashish Sabharwal (Allen Institute for AI),
[allenai/qasc](https://huggingface.co/datasets/allenai/qasc). It is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and provided as is. We reformatted it into calibration
prompts, and it is not redistributed.

### SWE-bench Verified

The agentic scale distillation used bf16 agent trajectories on tasks from
[SWE-bench/SWE-bench_Verified](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified) (MIT); the trajectories
quote code from the tasks' repositories, under those repositories' licenses ([CALIBRATION.md](CALIBRATION.md)). They
are not redistributed.

### ODC-By datasets

The calibration contains information from
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu),
[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and
[FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) (Hugging Face), and the scale
distillation contains information from FineWeb-Edu. They are made available under the
[ODC Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/), and their use is also subject to
[Common Crawl's Terms of Use](https://commoncrawl.org/terms-of-use).

### Notices and links

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) has the full notices ·
[Paiton](https://eliovp.com/products/paiton) · [Public Paiton plugin](https://github.com/Eliovp-BV/paiton-vllm-plugin)
