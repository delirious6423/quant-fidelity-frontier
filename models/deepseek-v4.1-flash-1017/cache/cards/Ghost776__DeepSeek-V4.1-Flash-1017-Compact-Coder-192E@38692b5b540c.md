---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
license: mit
library_name: gguf
pipeline_tag: text-generation
tags:
- deepseek
- deepseek-v4.1-flash
- moe
- expert-pruning
- reap
- code
- gguf
---

# DeepSeek-V4.1-Flash-1017-Compact-Coder-192E-UD-IQ2_XXS

**A modified and compressed coding derivative of DeepSeek-V4.1-Flash-1017** (763B MoE,
40 layers x 384 routed experts). 192 of 384 routed experts are kept in every
layer and the rest are removed outright (expert pruning). The Engram n-gram table is
carried as the set's final shard. Built from the Unsloth UD-IQ2_XXS build by streaming
byte-exact expert slicing — no retraining, no requantisation.

> [!WARNING]
> This is **not** the base model. Expert pruning trades general-purpose quality for
> capacity: coding and agentic behaviour are targeted, other domains (prose, non-English
> chat, translation) degrade measurably. Vision/multimodal is reduced or disabled (the
> ``mmproj`` projector is not included in this repo). See *Limitations*.

- **Base model:** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (revision
  `08c8657f02291e11b6f6b63e0e16014f8e748518`), MIT.
- **Source build:** unsloth/DeepSeek-V4.1-Flash-1017-GGUF UD-IQ2_XXS — pruned here, not re-quantised.
- **Expert pruning:** 192/384 routed experts per layer
  (global count: llama.cpp stores one expert count for the whole model); router
  rows ``ffn_gate_inp`` and selection biases ``exp_probs_b(_vl)`` sliced to match.
- **Active experts:** default top-**6** routed experts per token
  (the base model's routing is unchanged); optional runtime toggle to top-5 via
  ``--override-kv deepseek41.expert_used_count=int:5`` (llama.cpp) or a
  ``--expert-used 5``-stamped variant.
- **Engram:** mounted as the **final split shard** of this set — no separate file or
  ``--ple`` argument needed. It is auto-detected at load.

## Keep-list methodology

REAP mean g_e*||f_e|| (sum/max(count,1)) from reap-codezh.json; top 176 per layer + top 16 general-purpose experts by REAP score from reap-calib-all.json, replacing the same number of lowest-ranked coding picks.

Per-layer kept expert ids are published in [`expert-selection/keeplist.json`](expert-selection/keeplist.json)
(``kept_experts`` maps layer -> ascending base-model expert ids) with full provenance
(revisions, files, hashes). Sources:

```json
{
  "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
  "base_revision": "08c8657f02291e11b6f6b63e0e16014f8e748518",
  "composed_keep_list": "routing/reap176-general16.json (top-176 coding REAP + 16 general-floor experts per layer)",
  "cross_check_reference": {
    "file": "expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json",
    "note": "published for comparison; not used to build this keep-list",
    "repo": "ISTA-DASLab coder GGUF community copy",
    "revision": "dbc771c5553d03c9539037bba2fd7805ad8c4501"
  },
  "routing_dataset": {
    "coding_stats": "routing/reap-codezh.json",
    "general_stats": "routing/reap-calib-all.json",
    "repo": "dataset:cliecy/DeepSeek-V4.1-Flash-1017-pruning-eval",
    "revision": "c77d9fca90d14fe858d32af08d519f000d49caef"
  },
  "source_build": "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
  "source_revision": "dfcee0ec8d6b874c6663eca0fc55d90ab32534c8"
}
```

## Files

| file | size | contents |
|---|---:|---|
| `DeepSeek-V4.1-Flash-1017-Compact-Coder-192E-UD-IQ2_XXS-00001-of-00003.gguf` | 49.9 GB | backbone shard |
| `DeepSeek-V4.1-Flash-1017-Compact-Coder-192E-UD-IQ2_XXS-00002-of-00003.gguf` | 36.8 GB | backbone shard |
| `DeepSeek-V4.1-Flash-1017-Compact-Coder-192E-UD-IQ2_XXS-00003-of-00003.gguf` | 110.6 GB | Engram n-gram table |
| `expert-selection/keeplist.json` | small | per-layer kept experts + provenance |
| `chat_template.jinja` | small | chat template from the GGUF metadata |

## Requirements

- Transformer weights: **86.7 GB**
  plus the Engram table **110.6 GB** (read a few rows per token; SSD-offloadable).
- llama.cpp **b12233+** was required for ``--ple`` Engram loading (PR #31185); MXFP8
  tables additionally need PR #30817. This set needs **no** ``--ple`` flag — the Engram
  is the final shard. Recent builds (b13735+) are verified for the DeepSeek-V4.1
  architecture.
- RAM/VRAM: sized for GPU+CPU hybrid inference at ~2 bpw; the Engram table can stay on
  disk and be streamed.

## Running

```bash
# default top-6 routed experts (Engram table is the final split shard)
llama-server -m DeepSeek-V4.1-Flash-1017-Compact-Coder-192E-UD-IQ2_XXS-00001-of-00003.gguf -c 32768 -ngl 0 -fa on
```

The Engram table is the **final shard of this set** — llama.cpp loads it
automatically, so there is no ``--ple`` argument and no extra file to download.
Start with ``-ngl 0`` on small GPUs (see *Tested hardware* in the card).
See `RUN-EXAMPLES.md` (published next to this card) for the full command set, including
the 6→5 active-expert toggle.



## Verification

Structural + byte-exact verification against the source shards: **passed**.
960 pruned-expert payload blocks (960 probes across 40 layers) and 5 whole-shard untouched tensors were hashed against the source shards (sampled mode, seeded); structural checks cover every tensor, offset and tensor count with 0 errors

## Attribution & license

- Base model and weights: DeepSeek ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)), MIT.
- GGUF build: [Unsloth](unsloth/DeepSeek-V4.1-Flash-1017-GGUF).
- Pruning calibration (REAP routing statistics): cliecy/DeepSeek-V4.1-Flash-1017-pruning-eval (MIT).
- Alternative RCO keep-list: ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF (MIT).
- Engram table: Unsloth (MIT), IQ4_NL quantisation of the base model's Engram table.

## Tested hardware

Measured on the release build with `llama-cli` b13735 (CUDA 12.4). Only one machine
has been tested; treat these as a minimum, not a spec.

| Machine | CPU / GPU | Offload | Prompt | Generation | Notes |
|---|---|---|---:|---:|---|
| Desktop | **i7-14700K**, **RTX 4070 Ti 12 GB**, 64 GB RAM | `-ngl 0` (CPU mmap) | 3.8 t/s | 2.7 t/s | **Fastest measured.** Weights stream from disk. |
| Desktop | same | `-ngl 12` | 2.1 t/s | 1.9 t/s | Best GPU partition: fastest that fits 12 GB. |
| Desktop | same | `-ngl 99` | — | — | **Out of memory** (tried an 82,012 MiB alloc). |

**GPU offload was slower than CPU mmap on this box, despite flash attention being on
for every run.** The model is ~16x larger than the 12 GB of VRAM, so only a small
slice fits and the PCIe traffic outweighs the gain. If your GPU has similar VRAM,
start with `-ngl 0`.

Cold-load time is several minutes; later loads are faster as the OS caches the
portion that fits in RAM.

Quality spot-check on the same build: prompt *"In one sentence, what does this do:
`sum(x*x for x in range(10))`"* returned *"It sums the squares of the integers 0
through 9."* — and the model produced coherent merge-function code. See
*Verification* for the full check.

## Limitations

- Reduced or disabled multimodal/vision capability (no ``mmproj`` shipped here).
- Non-coding domains degrade: expect measurably worse prose, multilingual and
  translation behaviour than the base model (the keep-list is coding-targeted).
- One global expert count per the GGUF format: every layer keeps exactly
  192 experts (per-layer budgets are not expressible).
- Unknown-territory warnings: quality outside the calibration distribution
  (languages, tool ecosystems) is untested; treat as experimental.

*Card generated 2026-12-28 by compact-coder.*
