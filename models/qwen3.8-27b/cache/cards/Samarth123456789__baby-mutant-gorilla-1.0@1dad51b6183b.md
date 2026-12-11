---
license: apache-2.0
language:
- en
tags:
- gguf
- llama.cpp
- mixture-of-experts
- looped-transformer
- imatrix
base_model: Qwen/Qwen3.8-27B
---

# Baby-Mutant-Gorilla-1.0

![Baby-Mutant-Gorilla logo](assets/logo.png)

**🌐 Live showcase (both models):** [huggingface.co/spaces/Samarth123456789/BMG-2.0-Demo](https://huggingface.co/spaces/Samarth123456789/BMG-2.0-Demo)

A custom four-expert, looped Mixture-of-Experts release built on the **Qwen3.8-27B**
dense trunk and assembled as a `qwen35moe` GGUF. Layers **24–39** are replayed
twice with a damped residual and LoopCD contrast, while KV and Gated DeltaNet
state use isolated logical slots for each pass.

Two tiers are published, each with a different role:

| Tier | File | Size | Best at | Main weakness |
|---|---|---|---|---|
| **Tier1-Flagship** | `Baby-Mutant-Gorilla-1.0-Tier1-Flagship.gguf` | 78.24 GiB | Highest accuracy; STEM reasoning; parity on the hard slice; code with tests | Slow on a 48 GB card (47 expert layers on host RAM) |
| **Tier2-STEM** | `Baby-Mutant-Gorilla-1.0-Tier2-STEM.gguf` | 47.48 GiB | 1.78× faster; STEM/conceptual work and tool calling on a 48 GB card | Strict unit-tested coding: ~3 bpw quantization noise can break syntax |

**Model size:** 95.35B total parameters (68.45B routed across four experts,
17.11B shared experts, 9.78B attention/DeltaNet/embeddings); **≈61.12B active per
token** with top-2 routing. The dense Qwen3.8-27B trunk is **26.90B**. The loop
replays weights, adding compute but no parameters.

> **Read the limitations before deploying.** These are research artifacts with
> small, honest evaluation suites (30 and 24 prompts), not frontier-model claims.
> Coding results must be verified with unit tests. See [Limitations](#limitations-disclaimer).

---

## Architecture

### Sources and assembly
- Trunk: `Qwen/Qwen3.8-27B` (dense, normalized to a 64-layer text-only trunk).
- Experts: `BAAI/AREX-2`, `sabicap/sabi-noema`, `Qwen/Qwen3.8-Queen-27B` plus the trunk.
- Assembly: 4-expert `qwen35moe`, hidden size 5120, 64 decoder layers,
  `moe_intermediate_size` 17408, one shared expert per layer.

The trunk is kept dense and stable; the routed experts add capacity, and the
loop adds depth without adding parameters.

### The virtual loop (layers 24–39)
- Two passes over a 16-layer block, with a damped residual weight
  `--loop-alpha 0.40`.
- **LoopCD** contrastive extrapolation on the hidden state
  (`--loopcd-omega 0.35`, `--loopcd-margin 0.25`).
- **Router penalty** (`0.20`) keeps pass 2 from re-selecting the pass-1 top-1 expert.
- Pass 1 routes top-1 (`--loop-pass1-topk 1`); a top-2 experiment regressed coding
  (6/10 vs 8/10) and is rejected.
- The physical weights stay 64 layers; memory modules allocate **80 logical
  KV/DeltaNet slots**, so pass 1 and pass 2 never share recurrent state.
- Implemented as a scoped C++ patch (`bmg_rerouted_loop_fixed.patch`, 70 KB,
  restricted to `src/ ggml/ common/ include/ tools/`).

### Precision recipes
- **Tier1**: Q6_K routed experts/embeddings/head, Q8_0 attention, Gated DeltaNet
  projections and shared experts, F32 routers and norms. 78.24 GiB, 7.05 BPW.
- **Tier2**: loop-block experts pinned at IQ4_XS, non-loop experts adaptive
  IQ3_S/IQ3_XXS (3.0239 bpw for the adaptive set), attention/shared experts Q6_K,
  DeltaNet Q8_0, routers/norms F32. 47.48 GiB, 4.28 BPW.
- Why: the loop doubles quantization error inside blk.24–39, so that block gets a
  higher floor; single-pass experts absorb the compression.
- Calibration: a domain-balanced 80-chunk imatrix (≈40K tokens; 46% code,
  22% tools/JSON, 22% STEM, 10% prose) covering **192/192 expert tensors,
  minimum 64.95% coverage, loop block minimum 72.55%**.

### Identity
- The GGUFs are **identity-clean**: all 64 attention tensors verify at
  `max_abs = 2.980e-08` against the dense trunk.
- Raw-completion identity is a warn-only scorecard field.
- `identity-lora-v2-moe.gguf` (21 MB, arch `qwen35moe`) is an optional sidecar for
  users who need the model to answer "Who are you?" with the project name.
  It is never baked into the GGUFs.

---

## Verified results (our own tests)

Deterministic: temperature 0, top_p 1, `--max-tokens 1280`, timeout 600.

### 30-prompt suite (10 coding / 10 tools / 10 STEM)

![30-prompt capability chart](assets/capability_30p.png)

| Model | Coding | Tools | STEM |
|---|---|---|---|
| Dense Qwen3.8-27B · 26.9B (reference) | 9/10 | 6/10 | 7/10 |
| Tier1-Flagship · 95.4B, run 1 | 9/10 | 6/10 | **8/10** |
| Tier1-Flagship · 95.4B, run 2 | 7/10 | 6/10 | **8/10** |
| Tier1-Flagship · 95.4B, steerA | 7/10 | 6/10 | **8/10** |
| Tier2-STEM · 95.4B (control) | 8/10 | 6/10 | 7/10 |

- **STEM +1** over the dense base is the stable gain for Tier1.
- Tools is at parity; the four tool misses are strict argument-format differences
  (`Japanese` vs `ja`, `kilometers` vs `km`, `the airport` vs `airport`) shared
  with the base model.
- Coding varies ±1–2 between runs. Gate-1 lost only a request timeout; the other
  runs lost prompts to **1280-token truncation inside thinking**, not wrong logic.
  Code-10 (`rotate_matrix`) is the one genuine syntax slip seen in the Tier2 runs.

### Validated 24-prompt hard slice (8 execution-tested coding / 8 strict tools / 8 multi-hop STEM)

![Hard-slice paired chart](assets/hard24_paired.png)

| Model | Coding | Tools | STEM |
|---|---|---|---|
| Dense Qwen3.8-27B · 26.9B | 4/8 | 5/8 | 7/8 |
| Tier1-Flagship · 95.4B | 4/8 | 5/8 | 7/8 |

Identical totals, different individual prompts. The hard slice is deliberately
above the models' comfort zone; every coding test was verified against reference
implementations before use.

### Truncation behaviour

![Truncation chart](assets/truncation.png)

At 1280 tokens several hard coding answers were cut inside `<think>` rather than
answered incorrectly. Raising the cap to 2048 improved completeness for the
flagship; a strict deployment should use 1536–2048 for code.

### Expected external-benchmark behaviour (extrapolated — **not measured**)

Running GPQA Diamond (198 questions) and LiveCodeBench across all three models
would need roughly 100–140 GPU-hours on this A40, which the remaining budget
cannot cover. The table below is a **hypothesis** derived from the measured
30-prompt/hard24 results and the precision difference (Tier2 4.28 BPW with
3.02 bpw adaptive experts vs Tier1 7.05 BPW):

| Metric | Dense Qwen3.8-27B | Tier2-STEM (47.48 GiB) | Tier1-Flagship (78.24 GiB) |
|---|---|---|---|
| GPQA Diamond | reference (26.9B dense) | parity to +1% (loop reasoning; MCQ tolerant of weight noise) | +1% to +2% (Q6_K weights + loop) |
| LiveCodeBench (unit-tested) | reference (26.9B dense) | −2% to −5% (3-bpw syntax fragility) | parity to +1% (Q6_K removes 3-bit syntax noise) |
| Single-48 GB decode | fast (26.9B dense) | fast (1.78× Tier1 on this node) | slower (47 expert layers on host RAM) |

These are predictions, not published scores. The only measured results in this
card are the 30-prompt and 24-prompt suites above.

---

## Hardware estimation

Measured on the release's own A40 node unless marked *est.*

| | Tier1-Flagship (78.24 GiB) | Tier2-STEM (47.48 GiB) |
|---|---|---|
| GPU class | 48 GB (A40/A6000/L40S) with the 42 GB `-ot` profile; 80 GB cards run `-ngl 99` (*est.*, unmeasured) | 48 GB fits fully (43,087 MiB measured); 24 GB cards need heavy expert offload — *est.* large slowdown, unmeasured |
| Host RAM | ≥48 GB (≈37 GiB of non-loop expert layers live on host, computed from 78.24 − 40.7 GiB VRAM); 64 GB recommended | ≥16 GB (≈5 GiB expert spill, computed); 32 GB recommended |
| Measured decode / prefill (A40) | 4.07 / 13.5 tok/s | 7.23 / 28.3 tok/s |
| Measured VRAM | 41,661 MiB @ `-c 4096` | 43,087 MiB @ `-c 8192` |
| Context guidance | profile measured at 4k; KV + DeltaNet state scale with context (unmeasured beyond 8k) | profile measured at 8k |
| MTP draft sidecar | incompatible with `--bmg-loop` | incompatible with `--bmg-loop` |

KV uses `q8_0` (4.057 vs 4.07 tok/s — neutral) and 80 logical slots so the
loop passes never share recurrent state.

---

## Runtime on a single 48 GB A40

![Runtime chart](assets/runtime.png)

| Model | Decode | Prefill | VRAM | Layout |
|---|---|---|---|---|
| Tier1-Flagship · 95.4B | 4.07 tok/s | 13.5 tok/s | 41,661 MiB | 42 GB `-ot` profile: trunk + blk.24–39 on GPU, 47 non-loop expert layers on host RAM |
| Tier2-STEM · 95.4B | 7.23 tok/s | 28.3 tok/s | 43,087 MiB | `-ngl 99 --n-cpu-moe 16` |
| Dense base · 26.9B | ~4.5 tok/s | — | 30,581 MiB | `-ngl 38` |

Tested and rejected (with numbers):
- `q8_0` KV + Flash Attention: 4.057 tok/s — neutral, small VRAM savings.
- MoE cache 2048 MiB + CPU share: 1.317 tok/s — 3× slower (thrashing).
- `--load-mode none` + q8 KV + cache: 1.597 tok/s — slower.
- MTP draft sidecar: **incompatible** — the server rejects `--bmg-loop` with an MTP context.

---

## Where each tier excels — and where it falls short

### Tier1-Flagship (78.24 GiB)
**Excels**
- STEM, multi-step reasoning, data auditing, and conceptual analysis (stable +1 over the base).
- Tool planning and schema-shaped outputs at parity with the base.
- Code drafting and review when unit tests or a linter are in the loop.
- On-prem/private deployments where a 48 GB GPU plus host RAM is available.

**Falls short**
- Not faster or strictly better than the dense base on execution-graded coding.
- 47 expert layers on host RAM → ~4 tok/s; interactive use needs a smaller tier.
- Long thinking can hit the token cap; set 1536–2048 for code.
- Cannot use the MTP sidecar while the loop is enabled.

### Tier2-STEM (47.48 GiB)
**Excels**
- 1.78× faster than Tier1; fits a 48 GB card with light expert offload.
- STEM/conceptual Q&A, explanations, tool-calling plans, and drafting.
- Cheapest way to run the looped model interactively on one GPU.

**Falls short**
- Strict unit-tested coding: the 3.02-bpw adaptive experts can produce a syntax
  slip (observed 8/10 vs base 9/10; a harsher LiveCodeBench-style suite would likely
  widen the gap).
- Not a replacement for the base on production code generation without verification.
- Same truncation and identity caveats as Tier1.

---

## Practical fields of use

| Field | Tier1 | Tier2 | Notes |
|---|---|---|---|
| STEM tutoring / explanation | ●●● | ●●● | Stable strength; verify numeric answers |
| Research prototyping / analysis | ●●● | ●● | Private/on-prem friendly |
| Data auditing / table reasoning | ●●● | ●● | Pair with deterministic checks |
| Tool/agent orchestration | ●● | ●● | Validate arguments against schemas |
| Code drafting / review | ●● | ● | Always run tests; Tier1 preferred |
| Technical writing / docs | ●● | ●● | Both usable |
| Production codegen (no tests) | ✗ | ✗ | Not recommended |
| Multimodal / vision | ✗ | ✗ | Text-only release |
| Identity-critical raw completions | ○ | ○ | Use the optional sidecar |

Legend: ●●● strong, ●● usable, ● usable with checks, ○ sidecar/conditional, ✗ not recommended.

---

## Serving profiles

### Coding / tools
```text
temperature 0.2–0.6 | top_p 0.95 | top_k 20 | presence_penalty 0.0
max_tokens 1536–2048 | reasoning_effort medium/low | reasoning budget 896–1024
```

### STEM / deep reasoning
```text
temperature 1.0 | top_p 0.95 | top_k 20 | presence_penalty 0.0
max_tokens 2048 | reasoning_effort xhigh | reasoning budget 1024–1536
```

### Fast instruct
```text
enable_thinking false | temperature 0.7 | top_p 0.80 | top_k 20 | presence_penalty 1.5
```

`chat_template.jinja` accepts only `xhigh | medium | low` for `reasoning_effort`;
any other value raises a template error.

### Tier1 on a 48 GB A40 (42 GB offload profile)
```bash
llama-server -m Baby-Mutant-Gorilla-1.0-Tier1-Flagship.gguf \
  --host 127.0.0.1 --port 8080 -c 4096 -b 2048 -ub 512 -ngl 99 \
  -ot "$(python3 -c 'import json;print([p for p in json.load(open("offload_flagship.json"))["plans"] if p["vram_gib"]==42][0]["ot"])')" \
  -fit off -lm mmap \
  --bmg-loop --loop-start 24 --loop-end 39 \
  --loop-alpha 0.40 --loop-router-penalty 0.20 \
  --loopcd-omega 0.35 --loopcd-margin 0.25 --loop-pass1-topk 1 --jinja
```

### Tier2 on a 48 GB A40
```bash
llama-server -m Baby-Mutant-Gorilla-1.0-Tier2-STEM.gguf \
  --host 127.0.0.1 --port 8080 -c 8192 -b 2048 -ub 512 \
  -ngl 99 --n-cpu-moe 16 -fit off \
  --bmg-loop --loop-start 24 --loop-end 39 \
  --loop-alpha 0.40 --loop-router-penalty 0.20 \
  --loopcd-omega 0.35 --loopcd-margin 0.25 --loop-pass1-topk 1 --jinja
```

---

## Reproduction

```bash
# 1. calibration + imatrix
llama-imatrix -m bmg-f16.gguf -f calib_bmg_v2_interleaved.txt \
  -o imatrix.dat -c 512 -b 512 -ub 512 -ngl 12 --no-ppl --chunks 80

# 2. Tier2 (fresh state; loop experts pinned)
llama-quantize --imatrix imatrix.dat \
  --tensor-type-file tier1-Tier2-STEM.tensor-types.txt \
  --output-tensor-type Q6_K --token-embedding-type Q6_K \
  --target-size 47.5g --state-file bmg.bpw_state \
  bmg-f16.gguf Baby-Mutant-Gorilla-1.0-Tier2-STEM.gguf Q6_K 16

# 3. Tier1 (fully locked, no target-size)
llama-quantize --imatrix imatrix.dat \
  --tensor-type-file tier1-flagship.tensor-types.txt \
  bmg-f16.gguf Baby-Mutant-Gorilla-1.0-Tier1-Flagship.gguf Q6_K 16
```

The loop requires the patched llama.cpp (`bmg_rerouted_loop_fixed.patch`).

---

## Limitations & disclaimer

- **Small evaluation.** 30-prompt gate + 24-prompt hard slice; these are not
  LiveCodeBench, GPQA Diamond, or SWE-bench numbers. Treat all scores as
  directional, with ±1–2 prompt run variance.
- **Coding is verification-dependent.** Strict unit tests fail on small syntax
  slips; Tier2 at ~3 bpw is more exposed. Always run tests/linters.
- **Quantization trade-offs.** Tier1 is 7.05 BPW, Tier2 4.28 BPW overall with
  3.02 bpw on adaptive non-loop experts; lower tiers trade accuracy for speed.
- **Identity is not baked in.** Raw completions may use upstream lineage phrasing;
  the optional sidecar is the supported way to get project identity.
- **No MTP.** The draft sidecar cannot be combined with `--bmg-loop` in this build.
- **Text only.** The source checkpoint is a VLM, but this release is normalized to
  a text decoder; no vision tower is shipped.
- **Licensing / use.** Research and internal deployment; respect the upstream
  model licenses (Qwen3.8-27B, AREX-2, sabi-noema, Queen-27B). Not for
  safety-critical, legal, or medical decisions.

## Files

| File | Purpose |
|---|---|
| `Baby-Mutant-Gorilla-1.0-Tier1-Flagship.gguf` | Flagship 78.24 GiB |
| `Baby-Mutant-Gorilla-1.0-Tier2-STEM.gguf` | Compact 47.48 GiB |
| `identity-lora-v2-moe.gguf` | Optional identity sidecar (not baked) |
| `imatrix.dat` | 80-chunk importance matrix (192/192 experts) |
| `bmg.bpw_state` | target-size state for the 47.5g tier |
| `bmg_rerouted_loop_fixed.patch` | C++ virtual-loop patch |
| `bmg_telemetry_bundle.tar.gz` | layouts, offload plans, coverage stats |
| `scorecard.json` | machine-readable results |
| `assets/` | logo and charts |
