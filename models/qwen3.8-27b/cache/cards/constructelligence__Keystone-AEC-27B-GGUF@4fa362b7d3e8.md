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
- construction-ai
- structural-engineering
- mechanical-engineering
- electrical-engineering
- mep
- architectural-drawings
- building-information-modeling
- cost-estimating
- quantity-takeoff
- scheduling
- civil-engineering
- pdf
- excel
- local-llm
- on-premise
- ollama
- qwen
- llm
- construction-llm
- openbim
- cad
- contracts
- cost-control
thumbnail: https://huggingface.co/constructelligence/Keystone-AEC-27B-GGUF/resolve/main/assets/social.png
widget:
- text: "What should a room area schedule include, and how do I check it against the drawings?"
- text: "Size a simply supported timber joist: what inputs do you need, and show the checks in Python."
- text: "How do I calculate cut and fill volumes from a grid of spot levels?"
- text: "Write Python to find the critical path and total float for a construction schedule."
- text: "What should a change order request include before the owner approves it?"
- text: "List the checks to run on a subcontractor pay application with retention."
model-index:
- name: Keystone-AEC-27B-GGUF
  results:
  - task:
      type: text-generation
      name: Construction expert tasks
    dataset:
      type: constructelligence/ConstructBench
      name: ConstructBench expert, 84 fresh tasks, with Keystone runtime
    metrics:
    - type: accuracy
      value: 100
      name: Tasks solved (84 of 84, over two runs)
    source:
      name: Runs, transcripts and re-grading script
      url: https://huggingface.co/constructelligence/Keystone-AEC-27B-GGUF/blob/main/results/README.md
  - task:
      type: text-generation
      name: PDF, Excel, IFC and DXF file tasks
    dataset:
      type: constructelligence/ConstructBench
      name: ConstructBench files, 48 fresh tasks, with Keystone runtime
    metrics:
    - type: accuracy
      value: 95.8
      name: Tasks solved (46 of 48)
    source:
      name: Runs, transcripts and re-grading script
      url: https://huggingface.co/constructelligence/Keystone-AEC-27B-GGUF/blob/main/results/README.md
---

# Keystone AEC 27B: local construction LLM for BIM, drawings, estimating and engineering (GGUF)

[Quick start](#quick-start) · [Security](#security-and-trust) · [Results](#results) · [FAQ](#faq) · [Keystone AEC 35B](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF) · [MCP file tools](https://github.com/constructelligence-lab/keystone-aec-mcp) · [ConstructBench](https://huggingface.co/datasets/constructelligence/ConstructBench) · [Website](https://constructelligence.co/keystone/?utm_source=huggingface&utm_medium=model_card&utm_campaign=keystone)

v0.1 preview.

**An open-weight LLM for architecture, engineering and construction (AEC) that runs locally and does the arithmetic in code.**

With a code tool or the file tools, Keystone AEC 27B reads PDF, Excel, IFC and DXF files. It also looks at floor plans and site photos, and answers estimating,
scheduling, contract, cost-control and civil questions by writing Python for your code tool to run rather than guessing. It runs on one
machine with about 20 GB of GPU or unified memory.

It is built from Qwen's original Qwen3.8-27B weights with a **construction-calibrated 4-bit quantisation**, and comes with
an open runtime and file tools that were measured task by task. It is the dense companion to
[Keystone AEC 35B](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF).

**One-line file tools for Claude Desktop, Cursor and other MCP clients:** [keystone-aec-mcp](https://github.com/constructelligence-lab/keystone-aec-mcp)

**At a glance**

- **84 / 84** on fresh expert construction tasks with the open Keystone runtime, over two runs (72, then the 12 that had not finished). The 35B and the standard 27B file each scored 80 / 84; at this size the gap is not statistically significant.
- **46 / 48 (96%)** on fresh PDF, Excel, IFC and DXF file tasks.
- **Our own build:** converted from Qwen's original weights and compressed using 527 KB of construction text. No additional training.
- **The stronger Keystone base for images:** 15 / 42 against 7 / 42 for the 35B (p = 0.021), measured on the standard Qwen3.8-27B file. Floor plans as pictures remain weak.
- **Open to inspection:** the [runs, transcripts, tasks and a re-grading script](results/README.md) are public.

These are our own synthetic tasks, one run per setting; there is no third-party validation yet. See [Limits](#limits).

## What Constructelligence built

Keystone is a full stack for construction AI, not only a model file. Each layer below is published.

| Layer | What it adds |
|---|---|
| **Construction-calibrated 4-bit build** | Made from Qwen's original weights with our own calibration text; [script and checksum](#calibrated-on-construction-text) are public |
| **[Keystone runtime](runtime/README.md)** | Lifted the 35B from 68 to 80 of 84 on fresh expert tasks, with the same weights ([35B card](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF#results)) |
| **[AEC file tools and MCP server](https://github.com/constructelligence-lab/keystone-aec-mcp)** | IFC, DXF, Excel and PDF access for Keystone, Claude Desktop, Cursor and other MCP clients |
| **[ConstructBench](https://huggingface.co/datasets/constructelligence/ConstructBench)** | A construction benchmark: 378 public tasks across 18 domains, plus 248 held out privately |
| **[Published evidence](results/README.md)** | Tasks, runs and transcripts behind the expert and file scores |

The runtime has been run with three Qwen-based models so far, and the file tools and benchmark work with other models too, so
this work carries over as open models improve. The base weights are Qwen's; see [Model details](#model-details).

## Why run it locally

- **Project files can stay in-house.** With llama.cpp and your own code sandbox, drawings, contracts and costs stay on your machine.
- **No per-token fee.** The weights are Apache 2.0 and run on hardware you control.
- **Checkable arithmetic.** With a code tool, the model writes Python for its calculations, so a reviewer can read how a figure was reached.

## Across architecture, engineering and construction

| Discipline | Typical work | What has been tested |
|---|---|---|
| Architecture | Room and area schedules, door and space checks in IFC, DXF drawing quantities | IFC and DXF file tasks only. Design quality and building-code compliance are not tested. |
| Engineering | Calculations, spec and calculation-input review, scheduling | Engineering calculations in civil, structural, ground, mechanical and electrical work ([aec-bench run](#public-benchmark-aec-bench-release-set-engineering-calculations)), PDF and Excel files |
| Construction | Estimating, cost control, pay applications, contracts, delay analysis | ConstructBench expert and file tasks |

## Use cases: BIM, quantity takeoff, estimating, contracts and scheduling

| Job | Give it | Example request |
|---|---|---|
| BIM model QA | IFC | "Which fire doors on Level 2 have no fire rating?" |
| Quantity takeoff | DXF | "Total the room areas on layer A-AREA, by room name." |
| Estimate audit | Excel | "Find the lines where quantity times rate does not match the total." |
| Spec and contract review | PDF | "Find the retention clause and quote it with its page." |
| Scheduling and delay | Text or a table | "What is the critical path, and how much float has activity D?" |
| Cost control | Cost ledger or pay application | "Check this pay application against the schedule of values." |

File requests need the [Keystone runtime or MCP file tools](runtime/README.md).

## Quick start

llama.cpp (downloads the model and vision file):

```bash
llama-server -hf constructelligence/Keystone-AEC-27B-GGUF:IQ4_XS --jinja -c 32768
```

Ollama:

```bash
ollama run hf.co/constructelligence/Keystone-AEC-27B-GGUF:IQ4_XS
```

The Ollama route has not been tested for the 27B. It runs without the Keystone runtime, so expect results to differ from the scores below.

## How it works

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
| [`results/`](results/README.md) | 27B runs, transcripts, tasks and `verify.py` to re-grade them |
| [35B results page](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF/blob/main/results/README.md) | 35B runs and transcripts, and a check against public IFC and DXF sample files |

## Results

ConstructBench expert tasks, generated with [ConstructBench](https://huggingface.co/datasets/constructelligence/ConstructBench).
The model can run Python (`run_python`) and submit a structured answer, up to 12 turns per task, temperature 0, one run each.

Runs, transcripts and tasks for the expert and file scores: [`results/`](results/README.md).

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

## Run it from a downloaded file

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
the rounding error goes. Whether it helps is not yet settled: on 48 fresh file tasks this build solved 46 against 42 for
the standard file (p = 0.22), which is encouraging but not conclusive.

- Size: 15,544,954,496 bytes
- SHA-256: `74626f43d7bc69da2364cd0b761de5788b82f571ac5cb3d109ddd42ede88fbf6`
- Built with llama.cpp commit `5e2a182d83913362371493031fe8f3a0c3aa1d82`

## Model details

Built on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen team, a dense vision-language model. This
preview has no additional training.

## Security and trust

**Where the weights come from.** Built on [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with no additional training, and
shipped as GGUF only, so there are no pickle files or custom model code to run when loading.

**Verify your download** with `shasum -a 256 <file>` (or `sha256sum -c SHA256SUMS` if you have both files):

| File | Bytes | SHA-256 |
|---|---|---|
| `Keystone-AEC-27B-v0.1-IQ4_XS.gguf` | 15,544,954,496 | `74626f43d7bc69da2364cd0b761de5788b82f571ac5cb3d109ddd42ede88fbf6` |
| `Keystone-AEC-27B-v0.1-mmproj-F16.gguf` | 927,607,488 | `cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e` |

**The model writes code. Treat it as untrusted.** The weights cannot run anything by themselves, and the runtime proxy
does not execute code: your client does. Run model-written code in a sandbox with no network access and no access to
credentials. A PDF, spreadsheet or drawing from someone else can contain text that tries to steer the model (prompt
injection), so review actions before they change or send anything.

**What the runtime and file tools do** (source in [`runtime/`](runtime), read it before you run it):

- `serve.py` listens on `127.0.0.1` only and has no authentication; do not expose it to a network. It talks to your
  `llama-server` and downloads the Qwen tokenizer from Hugging Face on first run. Its `--log` and `--trace` options,
  off by default, write prompts and replies to disk.
- `keystone_mcp.py` reads only files under the folder you pass to `--root`, uses no network, and writes only new Excel
  files, only when you pass `--out`. Text copied from your files is stored as text, not as formulas.

**Privacy.** With llama.cpp and your own code sandbox, prompts and files stay on your machine. If you use the MCP file
tools in a client whose model is hosted (such as Claude Desktop or Cursor), what the tools read is sent to that model.

**Not for sign-off.** It can be confidently wrong. A qualified person must check anything used for design, structural,
safety, cost or contract decisions. See [SECURITY.md](SECURITY.md) to report a problem.

## FAQ

### Is there an open-source LLM for construction and AEC?

Keystone AEC 27B is an open-weight, dense LLM (Apache 2.0) packaged for AEC work: the GGUF weights, the runtime, the
file tools and a public benchmark. It is built on Qwen with no additional training.

### Can it run locally, without sending project files to the cloud?

Yes. The model file is 15.5 GB and needs about 20 GB of GPU or unified memory. It runs on your own machine with llama.cpp.

### Can it read IFC, DXF, Excel and PDF files?

Yes, by running Python against the file through the Keystone runtime, or through the MCP file tools in clients such as
Claude Desktop and Cursor. DWG is not read.

### Can I use a local LLM for construction estimating and quantity takeoff?

Yes, with checks. Keystone audits estimate workbooks and totals areas and lengths from DXF drawings by writing Python, so
you can review the working. It does not include unit prices or cost data: supply your own rates. The model file is 15.5 GB.

### Does it work with Revit, AutoCAD or DWG files?

Not directly. Export to IFC from Revit, or to DXF from AutoCAD, and give it that file. It is not a Revit or AutoCAD plugin.

### Can it read drawings and site photos?

Yes, with the `mmproj` file. Counting and reading floor plans from pictures is weak, so send the DXF or IFC file when you need quantities.

### Which should I use, the 27B or the 35B?

Start with the [27B](https://huggingface.co/constructelligence/Keystone-AEC-27B-GGUF) for the smaller download and for images. The
[35B](https://huggingface.co/constructelligence/Keystone-AEC-35B-GGUF) is the mixture-of-experts alternative, with full transcripts and a comparison against
other models.

## Related

- [AEC and construction AI collection](https://huggingface.co/collections/constructelligence/construction-ai-open-models-and-benchmark-6b19cf9dd68000bcfe66f1c7): open models, demos and the benchmark.
- [ConstructBench](https://huggingface.co/datasets/constructelligence/ConstructBench): the construction AI benchmark used here.
- [keystone-aec-mcp](https://github.com/constructelligence-lab/keystone-aec-mcp): file tools for MCP clients.
- [Keystone on constructelligence.co](https://constructelligence.co/keystone/?utm_source=huggingface&utm_medium=model_card&utm_campaign=keystone).

If you try it on real project files, tell us what worked and what did not in the Community tab.

## Work with us

For pilots on real project files, integrations or independent evaluation, get in touch through
[constructelligence.co](https://constructelligence.co/keystone/?utm_source=huggingface&utm_medium=model_card&utm_campaign=keystone_contact) or the Community tab.

## Licence

Apache 2.0.

[constructelligence.co](https://constructelligence.co/keystone/?utm_source=huggingface&utm_medium=model_card&utm_campaign=keystone)
