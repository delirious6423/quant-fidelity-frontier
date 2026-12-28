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
  - i4r
  - ht4
  - strix-halo
  - expert-streaming
---

# Goated Qw3.8FN I4R-HT4

Goated weights for Qwen3.8 Flash-Next: rotated 4-bit experts (**I4R**) stored
one expert per slab, so they can stream from disk, and a 4-bit trunk (**HT4**),
built for the Goated runtime.

> **Note:** these formats need the Goated runtime,
> [doctorjei/goated-halo](https://github.com/doctorjei/goated-halo), tag
> `goated-0.2.20261220` or later. Stock Gufo and llama.cpp can't load them yet.
> We're submitting our work to upstream Gufo as pull requests and hope it will
> run these weights in the future. The Goated runtime also includes further
> optimizations that don't fit Gufo's broader goals, so it remains the
> recommended way to run them.

**Upgrading from the 0.1 files:** the main weights are now two shards; download
them and the MTP file again, and delete the four old shards. The n-gram table
and the image projector are unchanged. The 0.1 files
(experts in I4R128 layout) stay in this repository's history and need
`goated-0.1.20261211`.

## Files

| File | Size | Needed for |
| --- | ---: | --- |
| `Goated-Qw3.8FN-I4R-HT4-0000{1,2}-of-00002.gguf` | 67.2 GB | Text |
| `Goated-Qw3.8FN-I4R-HT4-ngram-IQ4_NL.gguf` | 28.8 GB | Text (n-gram table, read from disk) |
| `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` | 0.36 GB | DFlash2 drafting (default) |
| `mmproj-BF16.gguf` | 0.91 GB | Images |
| `MTP/mtp-Goated-Qw3.8FN-I4R-HT4.gguf` | 1.49 GB | MTP drafting (optional) |

The DFlash2 drafter is incoai's `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`,
included unchanged under its Apache 2.0 license
([LICENSE-Apache-2.0](LICENSE-Apache-2.0)); the original and its other
quantizations are at
[incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF).

Keep all files in one folder. The first shard names the n-gram table file, and
the runtime finds the other shards and the image projector beside it.
`SHA256SUMS` lists every file's checksum.

## Formats

- **I4R** routed experts: 4-bit codes in a fixed 128-point rotation,
  4.125 bits per weight, each expert's codes and scales in one 4 KiB-aligned
  slab (the I4R7S layout), so one read loads an expert. The values are the
  0.1 release's, bit for bit; only their order in the file changed.
- **HT4** dense projections (attention, linear attention, shared experts).
- Q6_K output head; BF16 norms and small tensors.
- **N-gram table** (the model's per-layer embedding lookup) in IQ4_NL, in its
  own file. It is read from disk as needed, not held in memory.

Runtime weights average 4.27 bits per weight.

## Quality

Next-token negative log-likelihood (NLL, nats per token; lower is better) on
three texts, IQ4_NL table (this release) against the same build with an 8-bit
FP8G table. Ranges are 95% bootstrap intervals over 512-token blocks.

| Text | Tokens | FP8G table | IQ4_NL table (this release) | Difference |
| --- | ---: | ---: | ---: | --- |
| Prose (wikitext-2 test) | 56,728 | 1.058562 | 1.062492 | +0.37% (+0.09% to +0.63%) |
| Code and docs (Gufo, 2026) | 58,142 | 1.883539 | 1.880029 | −0.19% (−0.29% to −0.08%) |
| Dissertation (2020, mixed technical) | 52,166 | 1.733578 | 1.733338 | −0.01% (−0.05% to +0.03%) |

The prose cost appears only on wikitext. On three novels, two of them first
published on Project Gutenberg in September 2026, the tables tie:

| Novel | Tokens | FP8G table | IQ4_NL table (this release) | Difference |
| --- | ---: | ---: | ---: | --- |
| *The Flapper Wife* (Gutenberg, Sept 2026) | 60,359 | 1.768712 | 1.769294 | +0.03% (−0.03% to +0.10%) |
| *The Treble Clef* (Gutenberg, Sept 2026) | 55,107 | 2.655691 | 2.655403 | −0.01% (−0.06% to +0.05%) |
| *New Grub Street* (1891) | 62,807 | 2.169240 | 2.169782 | +0.03% (−0.03% to +0.08%) |

## Streaming experts

When the model doesn't fit in the memory available, the runtime keeps the
routed experts in their files and streams them through a device cache sized to
the memory the sessions leave. No settings are needed. `--stream-experts`
streams even when the model fits, and `--expert-cache-bytes N` caps the cache.

Replies are the same as with every expert in memory. Three short prompts
(Goated runtime 0.2 code, builds `52f85018` and `1d386463`, gfx1151,
December 20; jobs `gqsp2`, `gqsp3`):

| Expert cache | Experts cached | Route hits | Read per token |
| ---: | ---: | ---: | ---: |
| 44 GiB | 18,545 of 24,576 | 93.5% | 51.9 MiB |
| 22 GiB | 9,224 of 24,576 | 79.9% | 155.8 MiB |

Speed with streaming hasn't been measured yet.

## Speed

Measured on the 0.1 release (Goated runtime tag `goated-0.1.20261211`, commit
`bca023d5`, the same weight values in I4R128 layout), Strix Halo (gfx1151), one session, 1M-token context, q8_0 KV
cache, MTP drafting, temperature 0.

Long agent-style conversation: a 46K-token start, then turns of 0.6K to 44K new
tokens each. Each turn reuses the cached conversation and prefills only its new
tokens.

Night run (job `たね-seed-1`, December 12, 2:24 to 2:39 AM EST), turns 0 to 35,
growing to 404K tokens of context:

| Context | Turns | Prefill, ms per new token | Decode, ms per token | MTP acceptance |
| --- | ---: | ---: | ---: | ---: |
| 46K, cold start | 1 | 0.845 | — | — |
| up to 128K | 9 | 0.930 | 14.64 | 73.5% |
| 128K to 256K | 12 | 0.954 | 12.83 | 79.9% |
| 256K to 404K | 14 | 1.032 | 12.31 | 82.3% |

Full-depth daytime run (job `いど-well-1`, December 13, 10:55 to 11:37 AM EST,
desktop session open), all 91 turns, growing to 971K tokens of context. Its
replies are byte-identical to the night run's through turn 33; on that shared
text it was 5% to 11% slower, from run conditions alone (same build and inputs):

| Context | Turns | Prefill, ms per new token | Decode, ms per token | MTP acceptance |
| --- | ---: | ---: | ---: | ---: |
| 46K, cold start | 1 | 0.892 | — | — |
| up to 128K | 9 | 0.990 | 15.41 | 73.5% |
| 128K to 256K | 12 | 1.062 | 13.62 | 79.9% |
| 256K to 512K | 25 | 1.241 | 13.45 | 81.7% |
| 512K to 971K | 44 | 1.481 | 14.13 | 82.1% |

Decode is weighted by reply length; prefill is total time to first token over
total new tokens in each band.

### MTP drafting (this release)

The `MTP/` file drafts tokens for the main model to verify; replies are
identical with and without it. On this release (Goated main `657a99a2`), eight
real agent prompts of 1K to 10K tokens, 256 tokens out, temperature 0:

| Mode | Decode, ms per token (mean of the eight) | Draft acceptance |
| --- | ---: | ---: |
| No drafting | 31.27 | — |
| MTP (two runs) | 18.27, 18.10 | 68.1% |

On a 56K-token document, MTP decodes at 23.08 to 27.00 ms per token against
31.75 to 32.12 without drafting.

**DFlash2** is the recommended drafter for these weights: incoai's
`Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`, included here and used by default
when it sits beside the first shard. Since `goated-0.2`, the
drafter reads the trunk's BF16 embedding and Q6_K head as stored, with no Q8_0
copies: 1,355 MB less GPU memory than the 0.1 runtime's DFlash2 branch. Its
drafter file is 362 MB against 1.49 GB for MTP.

## Memory

**Measured on the predecessor build** (as above), one session, 1M-token
context, MTP on, over the first nine turns of the same conversation, each run
twice:

| RAM prompt cache | Peak GPU memory | Lowest free system RAM |
| --- | ---: | ---: |
| On (default) | 90.9 to 92.6 GiB | 25.0 to 25.9 GiB |
| Off | 86.3 to 86.4 GiB | 31.7 GiB |

The n-gram table file (28.8 GB) is read from disk as needed and is not held in
memory. Turn the RAM prompt cache off (`--cache-ram-bytes off`) to free about
5 GiB; in these runs it didn't measurably change speed, since each turn reused
the live conversation state.

Memory floor, on the Goated `memory-floor` branch (commit `fdacf9a9`, this
release plus the `GUFO_MEMORY_FLOOR` switch): `GUFO_MEMORY_FLOOR=1` plus
`--cache-ram-bytes off` against default settings on the same build, one
session, 1M-token context, q8_0 KV cache, MTP on, turns 0 to 17 of the same
conversation (to ~196K tokens; jobs `みち-road-1` and `むら-village-1`,
December 13). Host footprint is free system RAM before load minus its lowest
point during the run:

| Settings (to ~196K tokens) | Host footprint | Peak GPU memory |
| --- | ---: | ---: |
| Default | 95.26 GiB | 87.19 GiB |
| Memory floor | 79.42 GiB | 78.65 GiB |

## Run

Download the Goated runtime for Linux or Windows from the
[`goated-0.2.20261220` release](https://github.com/doctorjei/goated-halo/releases/tag/goated-0.2.20261220)
or later, or build it from
[doctorjei/goated-halo](https://github.com/doctorjei/goated-halo) (same build
steps as Gufo), then:

```sh
# drafts with DFlash2 (the first shard names the drafter file beside it):
gufo serve llm --model Goated-Qw3.8FN-I4R-HT4-00001-of-00002.gguf
# with MTP drafting instead:
gufo serve llm --model Goated-Qw3.8FN-I4R-HT4-00001-of-00002.gguf \
  --mtp-model MTP/mtp-Goated-Qw3.8FN-I4R-HT4.gguf
# without drafting:
gufo serve llm --model Goated-Qw3.8FN-I4R-HT4-00001-of-00002.gguf \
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
