---
license: apache-2.0
library_name: llama.cpp
base_model:
- asf0/Qwen3.8-27B-DFlash
- Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- gguf
- llama.cpp
- speculative-decoding
- dflash
- draft-model
- block-diffusion
- text-generation-inference
- text-generation
- speculative-decoding-draft
- qwen
- qwen3
- qwen3.8
- arxiv:2602.06036
---

# Qwen3.8-27B-DFlash — GGUF

GGUF builds of the
[`Qwen3.8-27B-DFlash`](https://huggingface.co/asf0/Qwen3.8-27B-DFlash) DFlash
speculative-decoding draft (current release: **v6, epoch 1**) for the
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) verifier. The draft is
trained from scratch against the verifier's teacher signals; it is not a
fine-tune of the 27B weights.

## Files

| file | quantization | size | SHA-256 |
|---|---|---:|---|
| `Qwen3.8-27B-DFlash-Q8_0.gguf` | Q8_0 | 1.91 GB | `0058133baf67d1e796daf717cb82e3c2f2617e567767144ec5a9d85bfe96d691` |
| `Qwen3.8-27B-DFlash-BF16.gguf` | BF16 | 3.58 GB | `8b87e1fa51d5ae77a92aef82d43320d00e80a310f0682db2b29fa11381caefe8` |

Both builds: 58 tensors, `general.name = Qwen3.8-27B-DFlash-v6-ep1`,
`dflash.block_size 16`, `dflash.block_count 5`,
`dflash.target_layers [6,20,34,48,62]`, `dflash.attention.causal false`,
`dflash.sample_from_anchor false`.

Source weights: [`asf0/Qwen3.8-27B-DFlash`](https://huggingface.co/asf0/Qwen3.8-27B-DFlash)
(`model.safetensors` sha256 `ae3fee98…372724`). Converted with a DFlash-aware
llama.cpp converter; the Q8_0 build has been loaded and benchmarked. The draft
was trained against teacher samples and hidden states generated with the BF16
verifier on the same Strix Halo machine.

## Training data

Prompts were sampled from public datasets (chat, WildChat, competitive
programming, science/STEM, code, and math corpora). The answers, teacher
samples, and verifier hidden states were generated locally with the BF16
Qwen3.8-27B on the Strix Halo machine. Totals below combine the v5 and v6
corpora, which are disjoint by `primary_id` (deduplicated):

| category | rows | tokens | supervised tokens | avg tokens/row |
|---|---:|---:|---:|---:|
| chat | 33,643 | 92,794,473 | 46,222,871 | 2,758 |
| competitive_programming | 16,578 | 98,820,566 | 77,684,703 | 5,961 |
| wildchat | 34,401 | 83,283,527 | 42,205,540 | 2,421 |
| science_stem | 11,344 | 59,245,318 | 56,315,634 | 5,223 |
| code | 10,477 | 36,933,155 | 34,377,396 | 3,525 |
| math | 5,003 | 35,662,113 | 35,147,908 | 7,128 |
| **total** | **111,446** | **406,739,152** | **291,954,052** | **3,650** |

"Tokens" counts prompt + answer; "supervised tokens" are the answer tokens used
for the draft loss (~71.8% of the total).

## Requirements

- A llama.cpp build that supports **DFlash** speculation (`--spec-type draft-dflash`).
  This flag is not guaranteed to exist in mainline builds; check your build first.
- The verifier GGUF (e.g. [Qwen3.8-27B Q8_0](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)).

## Usage

```bash
llama-server \
  --model Qwen3.8-27B-Q8_0.gguf \
  --model-draft Qwen3.8-27B-DFlash-Q8_0.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 15 \
  --spec-draft-n-min 0 \
  --spec-draft-p-min 0.3 \
  --spec-draft-ngl all \
  --cache-type-k-draft f16 \
  --cache-type-v-draft f16 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --ctx-size 32768 \
  --flash-attn on \
  --jinja
```

`p-min 0.3` is the recommended setting for v6. Swap `--model-draft` for
`Qwen3.8-27B-DFlash-BF16.gguf` if you prefer the BF16 build; Q8_0 is
recommended (same acceptance, less draft work).

## Benchmarks

Greedy decoding, thinking disabled, Q8_0 verifier, `q8_0` KV,
`--spec-draft-n-max 15`, 18-prompt balanced set, one session.

**Current release (v6 epoch 1):**

| config | tok/s | tok/step | ms/step | drafted/step | acceptance |
|---|---:|---:|---:|---:|---:|
| `p-min 0.3` (recommended) | **18.99** | 3.22 | 169.7 | 5.75 | 38.7% |
| `p-min 0.4` | 18.53 | 3.11 | 167.9 | 4.16 | 50.7% |

**Previous release (v5-e4), same set, same session:**

| config | tok/s | tok/step | ms/step | drafted/step | acceptance |
|---|---:|---:|---:|---:|---:|
| `p-min 0.3` | 18.49 | 3.17 | 171.2 | 5.92 | 36.6% |
| `p-min 0.4` | 18.36 | 3.10 | 168.8 | 4.16 | 50.5% |

v6 is **+3.4%** over v5 at `p-min 0.4` and **+2.7%** at `p-min 0.3`.
Reference controls from an older 12-prompt set (not directly comparable):
native MTP 19.07 tok/s, DFlash2 20.95 tok/s.

### Block size

`dflash.block_size = 16` caps a draft step at 15 proposed tokens, so
`--spec-draft-n-max` above 15 has no effect. The sweep over
`n-max {7,11,15} × p-min {0.1,0.2,0.3,0.4}` confirmed 15 is the ceiling: lower
values lose throughput, higher values are clamped.

## Limitations

- Not faster than DFlash2 or native MTP; close to MTP, still behind DFlash2.
- Depends on a DFlash-enabled llama.cpp build.
- Benchmarks are from one machine and a modest prompt set.

## Author

Built by [asf0](https://asf0.dev).

## Citation

```bibtex
@misc{asf0_qwen38_dflash_2026,
  title        = {Qwen3.8-27B-DFlash: a DFlash speculative-decoding draft for Qwen3.8-27B},
  author       = {asf0},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/asf0/Qwen3.8-27B-DFlash}},
  note         = {Experimental speculative-decoding draft; verifier: Qwen3.8-27B}
}
```

## License and attribution

Apache-2.0. The draft is trained from scratch; it is not a fine-tune of
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), which is used as the
verifier and teacher (Apache-2.0). DFlash architecture from the `speculators`
project (Apache-2.0). See
[NOTICE](https://huggingface.co/asf0/Qwen3.8-27B-DFlash-GGUF/blob/main/NOTICE).
