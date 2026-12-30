---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
library_name: gguf
pipeline_tag: image-text-to-text
tags:
  - gguf
  - goated
  - goat
  - exl3
  - strix-halo
  - expert-streaming
---

# Goated Qw3.8-FN 4.38bpw

Goated weights for Qwen3.8 Flash-Next, built for the Goated runtime: 4-bit
**Goat** routed experts, **EXL3** 5-bit attention and shared experts, and Q8_0
for the rest of the trunk, at 4.38 bits per weight on average.

| | This release | Unsloth UD-Q4_K_XL | BF16 |
| --- | ---: | ---: | ---: |
| **File size** | **90.9 GiB** | 103.7 GiB | 329.7 GiB |
| **Memory (default)** | **82.2 GiB** | 89.8 GiB | (not measured) |
| **Memory (minimal)†** | **75.3 GiB** | 87.2 GiB | (not measured) |
| **Time per turn\*** | **8.99 s** | 9.37 s | (not measured) |
| **Coding tasks solved (of 130)** | 123.0 | 123.0 | (not measured) |

Its files are 12.8 GiB smaller than UD-Q4_K_XL's. It uses 7.6 GiB less memory,
takes 4.0% less time per turn and solves as many tasks. The n-gram table is
26.8 GiB of either size (95.4 GiB in BF16) and is read from disk as needed.
[Quality](#quality) and [Time and memory](#time-and-memory) say
how each was measured.

\* Average of 16 turns, each with a 50K-token context, a short question (about 70
tokens) and a 512-token reply. The first turn reads the 50K context; the other 15
have it cached.

† With `--low-memory --cache-ram-bytes off`: no prompts are kept in RAM, so each new
conversation reads its whole context again.

> **Note:** these formats need the Goated runtime,
> [doctorjei/goated-halo](https://github.com/doctorjei/goated-halo), tag
> `goated-0.3.20261228` or later. Stock Gufo and llama.cpp can't load them yet.
> We're submitting our work to upstream Gufo as pull requests and hope it will
> run these weights in the future. The Goated runtime also includes further
> optimizations that don't fit Gufo's broader goals, so it remains the
> recommended way to run them.

**Upgrading from 0.2:** the files have new names. Download the two main shards
and the MTP file again and delete the old ones. The n-gram table is unchanged
except for its name: rename `Goated-Qw3.8FN-I4R-HT4-ngram-IQ4_NL.gguf` to
`Goated-Qw3.8-FN-4.38bpw-ngram-IQ4_NL.gguf` instead of downloading it again.
The image projector and the DFlash2 drafter are unchanged. The 0.2 files (I4R7S
experts, HT4 trunk) stay in this repository's history and need
`goated-0.2.20261220`; the 0.1 files (I4R128) need `goated-0.1.20261211`.

## Files

| File | Size | Needed for |
| --- | ---: | --- |
| `Goated-Qw3.8-FN-4.38bpw-0000{1,2}-of-00002.gguf` | 68.8 GB | Text |
| `Goated-Qw3.8-FN-4.38bpw-ngram-IQ4_NL.gguf` | 28.8 GB | Text (n-gram table, read from disk) |
| `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` | 0.36 GB | DFlash2 drafting (default) |
| `mmproj-BF16.gguf` | 0.91 GB | Images |
| `MTP/mtp-Goated-Qw3.8-FN-4.38bpw.gguf` | 1.55 GB | MTP drafting (optional; the last release with an MTP head) |

The DFlash2 drafter is incoai's `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`,
included unchanged under its Apache 2.0 license
([LICENSE-Apache-2.0](LICENSE-Apache-2.0)); the original and its other
quantizations are at
[incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF).

Keep all files in one folder. The first shard names the n-gram table and the
drafter, and the runtime finds the other shard and the image projector beside
it. `SHA256SUMS` lists the checksums of the model and license files.

## Formats

- **Goat** routed experts: 4-bit codes with one scale per group of 64 values
  (Goat4s6), 3-bit in gate and up of the first four layers (Goat3s6), each
  expert stored as one slab so it can stream from disk.
- **EXL3** 5-bit trellis codes (EXL3-5b) for attention (QKV and gate),
  attention output, the shared experts and the n-gram keys.
- Q8_0 for linear-attention output, attention Q/K/V, the indexer, the mixers'
  up projections, the embedding and the n-gram values; Q6_K for the output head
  and the mixers' down projections; small tensors in BF16 or F32.
- **N-gram table** in IQ4_NL, in its own file, read from disk as needed.

The main files average 4.38 bits per weight (routed experts 4.27, the rest
7.08); the name gives that figure. The n-gram file is separate.

## Quality

130 Exercism practice tasks in C, C++, Rust and Python, each answered with 4
seeds and graded by the task's own tests. Thinking on, up to 32,768 thinking
tokens. The
score at the top of this card is the number of tasks solved, averaged over the
seeds.

### Quality details

Tasks solved by language:

| Weights | C (43) | C++ (23) | Rust (30) | Python (34) |
| --- | ---: | ---: | ---: | ---: |
| **This release** | 42.50 | 22.75 | 25.25 | 32.50 |
| Unsloth UD-Q4_K_XL | 42.75 | 23.00 | 24.00 | 33.25 |

The equal totals hide a small trade: this release solves more in Rust, UD-Q4_K_XL
more in Python (paired sign test on the totals: p = 1.0).

KL divergence shows how closely the weights follow the BF16 model token by token,
which is a finer measure than tasks but not a measure of solved tasks. ×1000,
lower is better; 8K-token windows of two prose and two code texts, about 131K
positions, weighted 62.5% code and 37.5% prose:

| Release | Size (main files) | Prose | Code | Weighted |
| --- | ---: | ---: | ---: | ---: |
| 0.2 | 62.6 GiB | 58.64 | 55.66 | 56.78 |
| **0.3 (this release)** | **64.1 GiB** | **36.38** | **37.57** | **37.13** |

## Time and memory

The test has 16 turns, one after another (10 code, 6 prose), each a new
conversation behind the same system prompt:

| Part of a turn | Tokens |
| --- | ---: |
| Context (system prompt), read in the first turn, then cached | 50K |
| Question | about 70 |
| Reply | 512 |

Goated runtime `goated-0.3.20261230`, Strix Halo (Radeon 8060S, gfx1151), DFlash2
drafting, temperature 0, thinking off, 128K context limit. Mean of two tests with
different questions. Memory is the peak GPU memory: over both tests for the default,
over the first two turns for the minimal setup.

| Seconds per turn | This release | Unsloth UD-Q4_K_XL |
| --- | ---: | ---: |
| **Average** | **8.99** | 9.37 |
| First turn (reads the 50K context) | 32.4 | 32.4 |
| Later turns, code | 6.59 | 6.84 |
| Later turns, prose | 8.88 | 9.53 |

| Tokens per second | This release | Unsloth UD-Q4_K_XL |
| --- | ---: | ---: |
| Decode | 72.0 | 68.0 |
| Prefill (50K context) | 1,959 | 1,998 |

UD-Q4_K_XL is Unsloth's current version (files of November 4, 2026).

## Streaming experts

When the model doesn't fit in the memory available, the runtime keeps the
routed experts in their files and streams them through a device cache sized to
the memory the sessions leave. No settings are needed. `--stream-experts`
streams even when the model fits, and `--expert-cache-bytes N` caps the cache.
Streaming was measured with the 0.2 files (replies identical to every expert in
memory); it hasn't been measured with this release yet.

## Run

Download the Goated runtime for Linux or Windows from the
[`goated-0.3.20261230` release](https://github.com/doctorjei/goated-halo/releases/tag/goated-0.3.20261230)
or later, or build it from
[doctorjei/goated-halo](https://github.com/doctorjei/goated-halo) (same build
steps as Gufo), then:

```sh
# drafts with DFlash2 (the first shard names the drafter file beside it):
gufo serve llm --model Goated-Qw3.8-FN-4.38bpw-00001-of-00002.gguf
# with MTP drafting instead (future releases will ship DFlash2 only):
gufo serve llm --model Goated-Qw3.8-FN-4.38bpw-00001-of-00002.gguf \
  --mtp-model MTP/mtp-Goated-Qw3.8-FN-4.38bpw.gguf
# without drafting, minimal memory:
gufo serve llm --model Goated-Qw3.8-FN-4.38bpw-00001-of-00002.gguf \
  --speculative off --low-memory --cache-ram-bytes off
```

## Source

Built from Qwen/Qwen3.8-Flash-Next (BF16). The image projector is
`mmproj-BF16.gguf` from unsloth/Qwen3.8-Flash-Next-GGUF, unchanged. The DFlash2
drafter is from
[incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF),
unchanged.

## License

Qwen Community License 1.0; see [LICENSE](LICENSE). The DFlash2 drafter is
incoai's, under the Apache License 2.0; see [LICENSE-Apache-2.0](LICENSE-Apache-2.0).
