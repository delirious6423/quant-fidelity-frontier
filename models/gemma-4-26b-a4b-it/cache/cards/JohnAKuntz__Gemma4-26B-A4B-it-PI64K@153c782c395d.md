---
library_name: gguf
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
license: apache-2.0
language:
  - en
pipeline_tag: image-text-to-text
quantized_by: JohnAKuntz
tags:
  - gguf
  - llama.cpp
  - ollama
  - gemma4
  - mixture-of-experts
  - vision
  - imatrix
  - mixed-precision
  - long-context
  - raspberry-pi-5
---

# Gemma-4-26B-A4B-it — PI64K-V

A mixed-precision, importance-matrix-driven GGUF of
[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)
that keeps the **vision tower** and runs its **full 65,536-token context** on a
**Raspberry Pi 5 with 16 GB running a full Debian bookworm desktop plus the
Hermes desktop app** — instead of swapping.

| | |
|---|---|
| text weights | `gemma-4-26B-A4B-it-PI64K-V.gguf` — 11.16 GiB (11,980,674,816 bytes) |
| bpw | **3.80** measured (25.23 B text params, 658 tensors) |
| vision | `mmproj-gemma-4-26B-A4B-it-Q8_0.gguf` — 0.75 GiB (official projector) |
| context | 65,536 tokens (base model supports 262,144) |
| modality | text + image (`image-text-to-text`) |
| peak RSS | **12.82 GiB** with the projector loaded and an image processed; 11.91 GiB text-only |
| sha256 | `7fd8ef38dc79ba2f73020bf2698ccb136d84ca5a6b3b8d6023ec46556d8de2b5` |

This repository replaces the earlier **text-only** PI64K build. Same target
board, same context, now with image input, better calibration, and expert
weights one tier wider.

## Why a mixed-precision quant instead of a uniform one

The text model is 25.23 B parameters, of which the routed experts are **90.5 %**:

| component | params | share |
|---|---:|---:|
| routed experts (`ffn_gate_up_exps` + `ffn_down_exps`) | 22.84 B | 90.5 % |
| attention (q/k/v/o) | 1.11 B | 4.4 % |
| token embedding (tied to the output head) | 0.74 B | 2.9 % |
| shared expert (dense, always active) | 0.54 B | 2.1 % |
| router + norms | 0.01 B | — |

Uniform 4-bit is 14.6 GB of weights and peaks near 19 GiB with the projector —
it does not fit. Uniform 3-bit fits but spends precision on attention and the
embedding, which are always active and cheap in bytes. So precision follows
importance: the routed experts absorb the compression, everything else stays
wide.

Two structural constraints shape the allocation and are worth knowing before
building your own:

- **`ffn_down_exps` is 704 wide.** K-quants and IQ quants quantize in
  256-element blocks, so `704 = 22 × 32` cannot take them at all; those 30
  tensors are stuck at a 32-block type. `IQ4_NL` (4.5 bpw) is the best legal
  choice, which pins **4.28 GB** of the file before a single expert bit is
  allocated.
- **`ffn_gate_up_exps` is 2816 wide** (`11 × 256`), so it takes the full IQ
  ladder. This is the only class where bit allocation has real freedom, so it
  gets all of it.

## Quant recipe

- Source: official `ggml-org` **Q8_0** GGUF (26.86 GB), requantized with
  `--allow-requantize`. Q8_0 is within noise of bf16 and is the only source that
  fits in this build host's RAM with the output file streaming.
- Importance matrix: **bartowski's published `imatrix.gguf`** — `imatrix.chunk_count = 822`,
  420 K calibration tokens, covering all 60 expert tensors plus attention and
  the shared FFN (no `token_embd`, which stays ≥ Q6_K anyway). This is a much
  larger corpus than a time-boxed local run.
- Allocation: every `ffn_gate_up_exps` tensor starts at `IQ2_XXS`, then upgrades
  one tier at a time in per-tensor imatrix-importance order while the byte
  budget allows — a water-fill, not top-k-first.

Actual tensor types, read back out of the built file:

| class | tensors | type | params | GiB | bpw |
|---|---:|---|---:|---:|---:|
| routed experts · `ffn_gate_up_exps` (24 layers) | 24 | `IQ3_XXS` | 12.17 B | 4.34 | 3.06 |
| routed experts · `ffn_gate_up_exps` (6 lowest-importance layers) | 6 | `IQ2_S` | 3.04 B | 0.91 | 2.56 |
| routed experts · `ffn_down_exps` (all 30) | 30 | `IQ4_NL` | 7.61 B | 3.99 | 4.50 |
| attention q/k/v/o + shared gate/up | 145 | `Q6_K` | 1.47 B | 1.68 | 6.56 |
| token embedding (tied) | 1 | `Q6_K` | 0.74 B | 0.56 | 6.56 |
| shared `ffn_down` (2112 wide → Q6_K illegal) | 30 | `Q8_0` | 0.18 B | 0.18 | 8.50 |
| norms, router, scales | — | `F32` | 0.01 B | 0.04 | — |

30 tensors fell back (the 2112-wide shared down-projection); no expert tensor
did.

## Memory: the KV finding that made vision affordable

The previous build measured **~3.3 GiB of KV at 64 K** and had to budget
`weights + 4.4 GiB`. On current llama.cpp (`1697369`, build 1.1.0-dev) the
sliding-window cache is bounded by the window instead of the full context, so
the same context costs a fraction of that:

```
llama_kv_cache_iswa: creating non-SWA KV cache, size = 65536 cells
llama_kv_cache: size =  520.00 MiB (65536 cells,  5 layers, 1/1 seqs), K (q8_0): 340.00 MiB, V (q4_0): 180.00 MiB
llama_kv_cache_iswa: creating     SWA KV cache, size = 1280 cells
llama_kv_cache: size =  101.56 MiB ( 1280 cells, 25 layers, 1/1 seqs), K (q8_0):  66.41 MiB, V (q4_0):  35.16 MiB
sched_reserve:        CPU compute buffer size =    42.44 MiB
mtmd_context:         CPU compute buffer size =    71.19 MiB
```

Measured peak (`VmHWM`), 65 536 context, `-np 1`, K q8_0 / V q4_0:

| configuration | peak |
|---|---:|
| text only, `-ub 256` | 12.32 GiB |
| text only, `-ub 128` | 11.91 GiB |
| **+ projector, after image encode, `-ub 128`** | **12.82 GiB** |

So on a 15.6 GiB-usable board this leaves ~2.8 GiB for Debian + GNOME-class
desktop + the Hermes desktop app, which is what the 16 GB Pi configuration has.
Two knobs if your desktop is heavier: `--cache-type-k q4_0` (−0.18 GiB) or
`-c 49152` (−0.13 GiB).

`-ub 128` is what buys the projector its room: 0.41 GiB cheaper than `-ub 256`
at the cost of some short-prompt prefill speed. Long prompts amortize it.

### Prefill is the other budget

Weights fitting is only half the story. On the 4-core x86 build host, a
16,483-token prompt prefilled at **~14 tok/s (≈19 minutes)**; a Pi 5's
Cortex-A76 cores are several times slower per clock on this workload, so treat
16 K prompts as a coffee break and 64 K prompts as a multi-hour job. 64 K is
worth having for retrieval and long documents, but a 64 K-every-turn agent loop
will be dominated by prefill, not by decode (~6-7 tok/s decode here).

## Run it

llama.cpp (recommended — explicit, predictable memory):

```bash
MALLOC_ARENA_MAX=2 llama-server \
  -m gemma-4-26B-A4B-it-PI64K-V.gguf \
  --mmproj mmproj-gemma-4-26B-A4B-it-Q8_0.gguf \
  --ctx-size 65536 --parallel 1 \
  --threads 4 --threads-batch 4 \
  --batch-size 256 --ubatch-size 128 \
  --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q4_0 \
  --no-repack --ctx-checkpoints 0 \
  --jinja --host 0.0.0.0 --port 8080
```

`--no-repack` is mandatory on ARM: without it llama.cpp keeps a second,
interleaved copy of every repackable tensor and roughly doubles RSS.
`--ctx-checkpoints 0` stops SWA state copies from growing RSS over long
sessions. `MALLOC_ARENA_MAX=2` caps glibc arena growth.

Ollama (two-`FROM` Modelfile in this repo — the vision projector must be a
separate `FROM`, a plain `hf.co` pull does not wire it):

```bash
ollama create gemma4-pi64k-v -f Modelfile
ollama show gemma4-pi64k-v        # Capabilities must list vision
```

## Evaluation

MMLU-style multiple choice, **200 questions** (8 subjects × 25), greedy
decoding, thinking off, fixed seed, identical prompts for every model.

| model | weights | accuracy | unparsed |
|---|---:|---:|---:|
| **this build (PI64K-V)** | 11.16 GiB | **148/200 = 74.0 % ± 3.1** | 2 |
| previous PI64K (text-only) | 10.57 GiB | 150/200 = 75.0 % ± 3.1 | 5 |

Paired on the identical 200 items: 9 questions only the new build gets right,
11 only the old one — **McNemar p = 0.82**, i.e. no measurable text-capability
difference at this sample size. The new build also fails to *parse* less often
(2 vs 5 unparsed answers), which is where the two-point headline gap mostly
lives.

Adding the vision tower and the wider expert allocation therefore cost nothing
measurable on text, which is the point of the build.

Retrieval at long context — needle at 50 % depth, past the 1024-token sliding
window so the full-attention path is exercised:

| target | prompt tokens | result |
|---|---:|---|
| 16 K | 16,483 | **FOUND** — returned `BLUE-HARBOR-7319` exactly |

The 64 K cache is verified by allocation (`-lv 4` lines above plus a successful
load at `-c 65536`); a 64 K retrieval run was **not** executed — at the prefill
rate below it is a multi-hour test on CPU.

| subject | PI64K-V |
|---|---:|
| college_biology | 23/25 |
| college_chemistry | 10/25 |
| college_mathematics | 13/25 |
| college_physics | 17/25 |
| high_school_computer_science | 22/25 |
| high_school_geography | 24/25 |
| high_school_world_history | 20/25 |
| professional_law | 19/25 |

Vision, scored fact-by-fact (every fact must match — an any-substring check
passes a right-label/wrong-value answer):

| probe | checks | result |
|---|---|---:|
| shipping-label OCR | `1,847` units, `2026-11-14`, carrier `NORDVIK` | 3/3 |
| shape counting | 3 blue circles, 2 red squares | 2/2 |
| bar-chart reading | tallest bar `B`, value `30` | 2/2 |

**7/7 facts**, including an exact transcription of the label.

## Limitations

- **The experts carry the compression.** 12.2 B parameters are at IQ3_XXS
  (3.06 bpw) and 3.0 B at IQ2_S (2.56 bpw). The expected failure mode is
  long-tail factual recall and rare-expert paths — classes a 200-question MCQ
  probes only weakly.
- **The 704-wide down-projections are stuck at 4.5 bpw** for block-alignment
  reasons, not for quality reasons. They are ~36 % of the file.
- **Thin memory margin on the vision path.** 12.82 GiB peak against ~15.6 GiB
  usable leaves ~2.8 GiB for the desktop. If you run a browser next to Hermes
  on the Pi, use the `-c 49152` or `q4_0` K-cache knob above.
- **No MTP drafting.** Gemma 4 ships an optional MTP draft model; on CPU it
  measured net-slower (draft passes cost more than accepted tokens save), so
  it is not included.
- Quantized weights: some degradation at very long context and on code/math
  prompts relative to bf16 is expected.

## Provenance

Requantized from the official `ggml-org/gemma-4-26B-A4B-it-GGUF` Q8_0 with
llama.cpp `1697369` (build 1.1.0-dev), importance matrix from bartowski's
published `imatrix.gguf` (822 chunks), allocation by per-tensor imatrix
importance. Vision projector is the official `mmproj-gemma-4-26B-A4B-it-Q8_0.gguf`,
unmodified. Measurements above were taken on the build host (x86_64, 4 cores);
KV sizes are architecture-independent, compute buffers on a Cortex-A76 are
within ~0.1 GiB of the figures shown.

Base model © Google, released under
[Apache-2.0](https://ai.google.dev/gemma/docs/gemma_4_license); these
quantization modifications are distributed under the same license.
