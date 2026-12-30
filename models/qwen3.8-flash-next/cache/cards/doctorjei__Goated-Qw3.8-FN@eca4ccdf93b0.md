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

Mean KL divergence of next-token distributions against the BF16 model (×1000;
lower is better), 8K-token windows, two prose and two code texts, about 131K
positions; weighted 62.5% code and 37.5% prose. Both rows were scored with the
same Goated build (December 27):

| Release | Size (main files) | Prose | Code | Weighted |
| --- | ---: | ---: | ---: | ---: |
| 0.2 | 62.6 GiB | 58.64 | 55.66 | 56.78 |
| **0.3 (this release)** | **64.1 GiB** | **36.38** | **37.57** | **37.13** |

On coding tasks (Exercism exercises in C, C++, Rust and Python, each with its
tests, 32K thinking limit), six tasks where earlier builds disagreed, four
seeds each: this release passed 23 of 24. A full 520-answer comparison is
running.

## Speed

Goated runtime `goated-0.3.20261229`, Strix Halo (gfx1151), one session,
DFlash2 drafting, temperature 0, q8_0 KV cache: a conversation of seven turns
from a 50K-token system prompt, up to 1,024 tokens per reply. Both models ran
twice, alternating, on the same machine and runtime:

| Measure | This release | Unsloth UD-Q4_K_XL |
| --- | ---: | ---: |
| Decode, ms per token | **16.30** | 17.15 |
| Prefill, first turn, ms per token | 0.52 | 0.50 |
| Prefill, cached turns, ms per new token | 0.55 | 0.54 |
| Draft acceptance | 65.0% | 61.2% |
| GPU memory in use (peak, mean of two runs) | **78.3 GiB** | 89.2 GiB |

UD-Q4_K_XL is Unsloth's current version (files of November 4, 2026). With less
memory taken by the weights, the runtime also gives the prompt cache more room
(26.1 GB instead of 19.8 GB by default).

## Streaming experts

When the model doesn't fit in the memory available, the runtime keeps the
routed experts in their files and streams them through a device cache sized to
the memory the sessions leave. No settings are needed. `--stream-experts`
streams even when the model fits, and `--expert-cache-bytes N` caps the cache.
Streaming was measured with the 0.2 files (replies identical to every expert in
memory); it hasn't been measured with this release yet.

## Run

Download the Goated runtime for Linux or Windows from the
[`goated-0.3.20261229` release](https://github.com/doctorjei/goated-halo/releases/tag/goated-0.3.20261229)
or later, or build it from
[doctorjei/goated-halo](https://github.com/doctorjei/goated-halo) (same build
steps as Gufo), then:

```sh
# drafts with DFlash2 (the first shard names the drafter file beside it):
gufo serve llm --model Goated-Qw3.8-FN-4.38bpw-00001-of-00002.gguf
# with MTP drafting instead (future releases will ship DFlash2 only):
gufo serve llm --model Goated-Qw3.8-FN-4.38bpw-00001-of-00002.gguf \
  --mtp-model MTP/mtp-Goated-Qw3.8-FN-4.38bpw.gguf
# without drafting:
gufo serve llm --model Goated-Qw3.8-FN-4.38bpw-00001-of-00002.gguf \
  --speculative off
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
