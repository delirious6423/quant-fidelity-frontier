---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
language:
- en
tags:
- construction
- bim
- ifc
- dxf
- construction-management
- quantity-surveying
- floor-plans
- gguf
- llama.cpp
- aec
- architecture
- engineering
- estimating
- cost-management
- vision
- tool-calling
- mcp
- conversational
---

# Keystone AEC 27B (v0.1 preview)

**An open-weight model that reads construction drawings, documents and spreadsheets, and does the arithmetic in code.**

Keystone AEC 27B opens PDF, Excel, IFC and DXF files, looks at floor plans and site photos, and answers estimating,
scheduling, contract, cost-control and civil questions by writing and running Python rather than guessing. It runs on one
machine with about 20 GB of GPU or unified memory, so project files never leave it.

It is built from Qwen's original Qwen3.8-27B weights with a **construction-calibrated 4-bit quantisation**, and comes with
an open runtime and file tools that were measured task by task. It is the dense companion to
[Keystone AEC 35B](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF).

**One-line file tools for Claude Desktop, Cursor and other MCP clients:** [keystone-aec-mcp](https://github.com/constructelligence-lab/keystone-aec-mcp)

**At a glance**

- **The best-documented open construction model we know of:** every seed, task count and transcript is public on the [results page](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF/blob/main/results/README.md), including a head-to-head with another open construction model and the places where it trails hosted models.
- **100% (84 / 84)** on 84 fresh expert construction tasks with the open Keystone runtime and this build; the 35B and the standard 27B file each scored 80 / 84. The 84 came from two runs of the same arm (72, then the 12 bid-leveling tasks that had not finished); with this few tasks the difference is not statistically significant.
- **More than twice the 35B on images:** 15 / 42 against 7 / 42 on fresh image tasks (symbol counts, crane zones), p = 0.021. Measured on the standard Qwen3.8-27B file; see Images.
- **46 / 48** on fresh PDF, Excel, IFC and DXF tasks (12 of each), run on this build.
- **Calibrated on construction, not chat:** quantised from Qwen's original weights, with the 4-bit precision placed using
  527 KB of construction text. Script, checksum and build details below.
- **File tools for your own agent:** an MCP server that lets Claude Desktop or Cursor read IFC, DXF, Excel and PDF files
  in a folder you choose.
- **Every seed, task count and transcript is public** on the [results page](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF/blob/main/results/README.md).
- Open weights (Apache 2.0), local and private: your project files never leave your machine.

![How Keystone works](assets/overview.svg)

![Which Keystone](assets/choose.svg)

![27B and 35B on the same fresh tasks](assets/comparison-27b.svg)

## What is in this repository

| Part | What it does |
|---|---|
| `Keystone-AEC-27B-v0.1-IQ4_XS.gguf` (15.5 GB) | The model: Qwen3.8-27B, 4-bit, calibrated on construction text |
| `Keystone-AEC-27B-v0.1-mmproj-F16.gguf` (0.9 GB) | Vision projector, for floor plans, drawings and site photos |
| [`runtime/`](runtime) | OpenAI-compatible proxy that retries cut-off tool calls, repairs imports and breaks error loops |
| [`runtime/aec_tools.py`](runtime) | Helpers for IFC, DXF and Excel files, including unit-aware drawing areas and an edit checker |
| [`runtime/keystone_mcp.py`](runtime) | MCP server for Claude Desktop and Cursor, limited to one folder you pick |
| [Results page](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF/blob/main/results/README.md) | Every run, with transcripts, and a check against public IFC and DXF sample files (hosted with the 35B) |

## Results

ConstructBench expert tasks, generated with [ConstructBench](https://huggingface.co/datasets/constructelligence/ConstructBench).
The model can run Python (`run_python`) and submit a structured answer, up to 12 turns per task, temperature 0, one run each.

### Expert tasks (84 fresh, seed 20261216)

| Model, with the Keystone runtime | Correct |
|---|---|
| Keystone AEC 35B | 80 / 84 |
| Qwen3.8-27B, standard file | 80 / 84 |
| **Keystone AEC 27B (this build)** | **84 / 84** (72 + 12 in a second run) |

This build solved every task; the 35B missed 4 and this build missed none (McNemar p = 0.125), so at 84 tasks it is a small-sample edge, not a proven gap. For
comparison, on the same 84 tasks Flywheel's construction 35B scored 69 / 84.

### Files: PDF, Excel, IFC, DXF (48 fresh tasks, seed 20261217)

| File type | Keystone AEC 27B | Standard Qwen3.8-27B | Keystone AEC 35B |
|---|---|---|---|
| PDF (specs, RFI logs, change orders) | 11 / 12 | 9 / 12 | 12 / 12 |
| Excel (estimate audits) | 12 / 12 | 10 / 12 | 12 / 12 |
| IFC (BIM model QA) | 12 / 12 | 12 / 12 | 11 / 12 |
| DXF (floor-plan drawings) | 11 / 12 | 11 / 12 | 10 / 12 |
| **Total** | **46 / 48** | 42 / 48 | 45 / 48 |

![Tasks solved by file type](assets/files.svg)

Against the standard file this build solved 5 tasks the standard did not, and the standard solved 1 that it did not
(p = 0.22). That is encouraging but not conclusive. This build is also about 1 GB larger than the standard file,
so the difference cannot be put down to calibration alone.

### Images (42 fresh tasks, seed 20261218)

| Task | Keystone AEC 35B | Qwen3.8-27B |
|---|---|---|
| Symbol counting | 1 / 6 | 5 / 6 |
| Crane zones | 0 / 6 | 4 / 6 |
| Floor plans, ladders, path planning | 0 / 18 | 0 / 18 |
| Other image tasks | 6 / 12 | 6 / 12 |
| **All image tasks** | **7 / 42** | **15 / 42** |

Image scores were measured on the standard Qwen3.8-27B file with the same vision projector; this calibrated build
has not been re-run on images. Floor-plan reading as a picture is the weak spot: neither model solved those tasks.
If you need drawing quantities, give the model the DXF or IFC file rather than a picture of it.

### Public benchmark: aec-bench release set (engineering calculations)

[aec-bench](https://aecbench.com) (Theodore Galanos) scores models on 552 engineering-calculation tasks: roads, drainage, cable sizing, HVAC,
foundations, structures. The published standings use the benchmark's own `tool_loop` harness. We ran this build on the
same task templates and report both the harness-matched figure and the best figure we reached.

| Model | Harness | Reward | Tasks completed |
|---|---|---|---|
| Grok 4.3 | `tool_loop` | 0.89 | 100 % |
| Grok 4.20 Reasoning | `tool_loop` | 0.87 | 100 % |
| Kimi K2.6 | `tool_loop` | 0.86 | 96 % |
| GPT-5.2 | `tool_loop` | 0.83 | 100 % |
| **Keystone AEC 27B (this build)** | our own adapter, 1 attempt | **0.845** | 549 of 552 |
| Keystone AEC 27B (this build) | `tool_loop`, 1 attempt, 60-task sample | 0.512 | 60 of 60 (13 hit provider errors or timeouts; 0.653 on the other 47) |

Published rows are the top four of 18 models on the leaderboard at aecbench.com, read on 21 December 2026; the other 14 are
not shown here. Read our rows with care:

- **Not the same harness.** The 0.845 used our own adapter, which does the calculator work in code. In the benchmark's
  standard `tool_loop` the model has to do it through tool calls, and it scored 0.512 on a 60-task sample, well below the
  published models. The leaderboard figures are `tool_loop` runs, many with several attempts per task; ours are single attempts.
- **Not the same tasks.** We regenerated the instances from the published templates (549 of 552 came out), so they may
  differ from the leaderboard's. The sample covers every third template.
- **Per discipline (0.845 run):** mechanical 0.938, structural 0.918, ground 0.842, electrical 0.836, civil 0.753.
  The weakest templates were superelevation rate (0.0), roadway spread (0.17) and berthing energy (0.25).
- **Not submitted.** These are our own runs; we have not submitted them to the leaderboard.

### Limits

- One run per setting, on synthetic tasks from Constructelligence's own benchmark. No third-party validation yet.
- The runtime was tuned on Keystone's own failures. The fresh-seed numbers above are the clean ones.
- Hosted models are not compared here. On the older task set, small hosted tiers led the 35B by 5 to 7 points.
- Image tasks, floor plans especially, remain weak.
- Check any figure it produces before using it on a real project. It is not engineering, legal or contractual advice.

## Run it

Needs a recent [llama.cpp](https://github.com/ggml-org/llama.cpp) and about 20 GB of GPU or unified memory.

```bash
llama-server -m Keystone-AEC-27B-v0.1-IQ4_XS.gguf --jinja -c 32768
```

With images:

```bash
llama-server -m Keystone-AEC-27B-v0.1-IQ4_XS.gguf --mmproj Keystone-AEC-27B-v0.1-mmproj-F16.gguf --jinja -c 32768
```

This serves an OpenAI-compatible API on `http://127.0.0.1:8080/v1`. To reproduce the scores above, run through the
runtime (see [`runtime/README.md`](runtime/README.md)). Weights alone, in your own client, behave like the plain tool loop.

For file tools in Claude Desktop or Cursor, see the [MCP quick start](runtime/README.md).

## Calibrated on construction text

Every 4-bit file has to decide which weights keep their precision. That decision comes from an importance matrix, which
is measured by running text through the model. Standard files are typically calibrated on general-purpose text. This one was
measured on construction text.

![How the calibrated build is made](assets/calibration.svg)

- **Source:** Qwen3.8-27B in full precision (bf16), converted directly from Qwen's release, not from someone else's
  quantised file.
- **Calibration text, 527 KB:** 42% construction task prompts (estimating, scheduling, pay applications, delay analysis,
  files), 31% construction guides and prose, and 27% estimating and drawing tool code.
- **Kept clean:** the script refuses any evaluation-seed file. The held-out benchmark split and other models' outputs were
  never used.
- **Reproducible:** the script is in [`build/make_calibration.py`](build/make_calibration.py); the build took 96 minutes
  on two T4 GPUs.

No weights were trained or changed beyond quantisation, and calibration adds no construction knowledge. It decides where
the rounding error goes. Whether it helps is being measured: on 48 fresh file tasks this build solved 46 against 42 for
the standard file (p = 0.22), which is encouraging but not conclusive, and the full comparison is still running.

- Size: 15,544,954,496 bytes
- SHA-256: `74626f43d7bc69da2364cd0b761de5788b82f571ac5cb3d109ddd42ede88fbf6`
- Built with llama.cpp commit `5e2a182d83913362371493031fe8f3a0c3aa1d82`

## Model details

Built on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen team, a dense vision-language model. This
preview has no additional training.

## Licence

Apache 2.0.

[constructelligence.co](https://constructelligence.co)
