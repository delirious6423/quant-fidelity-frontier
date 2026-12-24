---
license: apache-2.0
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - tenstorrent
  - blackhole
  - quietbox-2
  - glm
  - moe
  - speculative-decoding
  - tt-model-catalog
---


# GLM-5.3-Flash on Tenstorrent QuietBox 2

A self-contained server for [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) on one Tenstorrent
QuietBox 2 (four Blackhole p300c chips). It speaks the OpenAI chat and completions API, with GLM's reasoning, tool
calls and image input, and serves contexts up to 1M tokens.

The model's routed experts do not all fit in the four chips' memory. About two thirds stay on the chips, and a
per-session cache follows the conversation's routing. The rest live in host RAM and run on the host CPU when they are
routed to. Prefill streams experts to the chips and splits work between chips and host. The binary is a C++ program
with the chip firmware embedded and its own C and C++ runtime libraries: no Python, no driver stack beyond the
Tenstorrent kernel driver.

The bundle carries the full source in [`extra_code/glm53_regen/`](extra_code/glm53_regen): the host runtime and
server, the chip firmware, the build (`./make.py :build`; the release is built with GCC 12 and
[SFPI](https://github.com/tenstorrent/sfpi) 7.76.0 at `SFPI_PATH`), the unit tests (`./make.py :test`, no device
needed), and the tools that make the weights (`tt-lab requant`, `tools/qb2_dflash2.py convert`) and measure their KL
divergence.

## Features

- OpenAI-compatible `POST /v1/chat/completions` and `POST /v1/completions` (streamed or not), `GET /v1/models`,
  `GET /health`, with usage including `prompt_tokens_details.cached_tokens`.
- GLM-5.3 reasoning (`reasoning_effort`) and tool calls, parsed into `reasoning_content` and `tool_calls`.
- Images in chat messages (base64 PNG, PPM or JPEG), encoded by the vision tower on the chips.
- Prefix caching across the turns of a conversation: the next turn resumes from a checkpoint instead of recomputing
  the history.
- Contexts up to 1,048,576 tokens. The caches grow with the conversation, so short turns do not pay for long ones.
- Speculative decoding with the DFlash2 drafter (`incoai/GLM-5.3-Flash-DFlash2`), on by default (+17% on chat and code), lossless for greedy and
  sampled turns, with the verify width chosen at run time.
- Sampling on the device's top-64 candidates with exact vocabulary sums: temperature, top_p, top_k, min_p, penalties,
  seed, logprobs up to 20.

## Hardware and software

- One Tenstorrent QuietBox 2: four Blackhole p300c chips. Needs kernel driver (KMD) 2.11.0 or later; tested with 2.12.0 and firmware 19.15.0.0.
- Host: Linux x86_64, 256 GB RAM or more (the server holds ~170 GB), a CPU with AVX-512 for full speed.
- About 183 GB of disk for the weights.

## Quick start

Needs one QuietBox 2 (2 x p300c, 4 chips) with kernel driver 2.11.0 or later (tested: 2.12.0, firmware 19.15.0.0), and
[`tt-model`](https://github.com/tenstorrent/tt-model-manager). No Docker, Python runtime or tt-metal is needed on the
host.

```bash
# The bundle and its pinned weights (about 183 GB from tchedaTT/GLM-5.3-Flash-QB2-ttq):
tt-model pull tchedaTT/glm-5.3-flash-qb2-regen --with-weights

# The OpenAI-compatible server on http://127.0.0.1:20000. It runs in the foreground and is ready when it logs
# `serve: accepting requests` (about 75 s):
tt-model serve tchedaTT/glm-5.3-flash-qb2-regen

# From another shell: list it, check text, tool calls and image input
tt-model ps
tt-model check "Explain what a mixture-of-experts model is in two sentences."
tt-model check --tools
tt-model check --task image-text-to-text

# Stop it and release the 4 chips:
tt-model stop tchedaTT/glm-5.3-flash-qb2-regen
```

Arguments after `--` go to the bundle's `run.sh`: DFlash2 speculative decoding is on by default,
`tt-model serve tchedaTT/glm-5.3-flash-qb2-regen -- --no-spec` turns it off, and any other server flag is passed through. The server
locks its host memory, so the memory-lock limit must be unlimited (`ulimit -l unlimited`; see Limitations). The server listens on 127.0.0.1 only; reach it from other machines through an SSH tunnel.

Without `tt-model`, run `sha256sum -c SHA256SUMS` and then `./run.sh --port 20000` in the bundle directory. It finds
the weights in the Hugging Face cache (or `--model-dir DIR`), downloads them when they are missing, and runs
(`TT_MODEL_PRINT=1 ./run.sh` prints the command, with `$W` the weights directory):

```
runtime/ld-linux-x86-64.so.2 --library-path runtime bin/qb2-serve --device \
    -m $W/GLM-5.3-Flash-vocab.gguf --ttq $W/glm53-flash-qb2-im.ttq --vision $W/glm53-flash-qb2-vision.ttv \
    --port 20000 -n 163840 --context 1048576 --served-model-name glm-5.3-flash \
    --spec dflash2 --spec-draft $W/dflash2-incoai-bfp8
```

Stop it with SIGTERM.

```
curl -s localhost:20000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a haiku about silicon."}],
  "max_tokens": 2048
}'
```

## Weights

| File | Contents | sha256 |
| --- | --- | --- |
| `glm53-flash-qb2-im.ttq` | routed experts in BFP4 (imatrix-weighted rounding), attention, shared expert, dense layers and LM head in BFP8, router in BF16 | d94979d63782ed0863b95e2c20d54160522402c58d430c01eae4dd473064ec59 |
| `glm53-flash-qb2-vision.ttv` | vision tower and merger, BFP8 | 8106a94c253d080a963e25044db1fcabd4b27ba91ef023da71a0a920784b33ea |
| `GLM-5.3-Flash-vocab.gguf` | tokenizer | bce3957183500113201f87822b3468b7cb1459b74487dc338b2d83583bc12f0d |
| `dflash2-incoai-bfp8/` | DFlash2 drafter, BFP8 (optional) | `model.safetensors` c66f9b663840d11cd239fbd19319008c028fae1b281f702ff6d7c3da9ecc04e3 |

Made from `zai-org/GLM-5.3-Flash` (FP8) at revision eb9eb208 and `incoai/GLM-5.3-Flash-DFlash2` at revision
6cc6c481. Published at [tchedaTT/GLM-5.3-Flash-QB2-ttq](https://huggingface.co/tchedaTT/GLM-5.3-Flash-QB2-ttq),
revision 1c9ce89ae91c5c7c6100c2dc6e81ca282d00d69c, which `run.sh` pins.

Token similarity against the FP8 release (KL divergence, wikitext-2 test, 1024-token chunks): mean KLD 0.1100,
same top-1 89.60%, perplexity ratio 1.0698 (CPU harness of this format, 48 chunks).

## Accuracy

Thinking on, temperature 1.0, top_p 0.95, `reasoning_effort` max, one attempt per question, the shipping server
(DFlash2 on). Reply caps: 65,536 tokens for AIME and GPQA, 16,384 for MMMU-Pro, 163,840 for the rest. The release
evals are still running; rows marked interim are scored over the replies in so far.

| Benchmark | QuietBox 2 (standard error) | Reference | How comparable |
| --- | --- | --- | --- |
| AIME 2025 (30) | 90.0 (5.5); 3 replies at the cap | none published by Z.ai | |
| MMMU-Pro, vision setting, CoT (100) | 71.0 (4.5); 5 replies at the cap, 6 with no answer | 76.88 (NVIDIA GLM-5.3-Flash-NVFP4 card, BF16 row); 86.01 ± 0.83 (Vals AI) | NVIDIA caps replies at 327,680 tokens and does not say which setting (the standard setting, with the question as text, is easier); ours caps at 16,384 and every capped or unanswered reply counts as wrong |
| GPQA Diamond (198) | 87.9 (2.3); 6 replies at the cap | 92.17 (NVIDIA card, BF16 row); 86.4 ± 2.1 (Vals AI) | NVIDIA caps at 327,680 tokens, ours at 65,536; Vals' settings differ |
| SWE-bench Verified (100) | running | 92.0 ± 1.21 (Vals AI) | Vals uses its own agent harness; ours is mini-swe-agent, one attempt, with no network in the agent's container |
| IFBench, prompt-level strict (interim, 204 of 300) | 57.8 (3.5); loose 69.1 (3.2) | 64.4 (NVIDIA card, BF16 row) | NVIDIA does not say strict or loose, and its own BF16 score moved from 61.3 to 64.4 between two runs; see below |
| MMLU-Pro (1000) | queued | 86.1 ± 0.34 (Vals AI) | Vals scores the full test split; ours is a 1,000-question subset stratified by category |

Every reference is a single run, and its spread between sources (GPQA: 92.2, 91.2, 86.4) is as wide as the gaps in the
table. On IFBench, all routed experts here are BFP4. A LoudBox A/B of the same model scored 57.0 with every routed
expert in BFP4 and 60.3 with the most-used experts in BFP8 (paired difference −3.3 ± 2.4), so about 3 points of the
gap is plausibly the format; the BFP8 build does not fit one QuietBox 2.

## Performance

One user, one QuietBox 2, the shipping defaults (DFlash2 speculative decoding on; plain decoding with `--no-spec` in
parentheses). Overall = output tokens / whole request time including the first token.

| | Result |
| --- | --- |
| Time to first token, 2K / 32K prompt | 2.1 s / 12.6 s |
| Prefill, 128K prompt | 50.8 s (2,528 tokens/s) |
| Prompt of 1M tokens | 512 s to the first token (1,958 tokens/s) |
| Next turn of a 32K / 128K / 1M conversation (prefix cache) | 0.6 s / 0.7 s / 2.1 s to the first token |
| Decode, thinking replies (SPEED-Bench low_entropy, 1024 tokens) at 1K / 8K / 32K / 128K context | 76.3 / 65.2 / 59.9 / 58.8 tokens/s (plain 55.7 / 56.0 / 49.1 / 49.9) |
| Overall, the same requests | 67.4 / 51.8 / 35.0 / 15.3 tokens/s (plain 50.7 / 46.0 / 31.2 / 14.6) |
| Decode, greedy text, short / 32K / 128K / 1M context | 71.9 / 60.3 / 60.8 / 48.5 tokens/s (plain 70.1 / 61.2 / 60.3 / 50.3) |
| Image (448 px) added to a 2K prompt's first token | none measurable (the vision tower takes 0.09 s) |
| 1920 x 1080 screenshot, time to first token | 3.1 s (vision tower 0.41 s) |

## Limitations

- One request at a time; further requests wait.
- Replies are capped at 163,840 tokens (`-n`); a larger `max_tokens` is lowered to that.
- Decode is bounded by the host CPU's share of the experts: replies that touch many rarely used experts (code more
  than chat) run slower.
- Large images add to the first token: a 7,000-8,000-token screenshot takes about 6.3 s to the first token (median of
  26 in a soak, at most 6.8 s); a 1920 x 1080 screenshot about 3.1 s.
- A very small solid-colour image can have its colour misread (a 64 px solid green read as red or orange); screenshots
  are read correctly.
- The server locks all of its host memory once loaded (about 168 GiB: the expert store, the embedding rows, the vision
  tower, the drafter's tables), so nothing goes to swap and no request reads the disk. That needs the memory-lock limit
  unlimited: `memlock unlimited` in `/etc/security/limits.conf` (Docker `--ulimit memlock=-1`, systemd
  `LimitMEMLOCK=infinity`); `run.sh` raises the soft limit to the hard one. Below it the server warns and runs
  unlocked: under memory pressure the kernel may then swap part of the store or heap out, and a request reads it back.
- `/v1/responses` serves vLLM's Responses API without stored responses (`previous_response_id` and `background` are
  refused). Regex or EBNF grammars, prompt logprobs, image URLs, video and audio are not supported.
- Constrained decoding (`json_schema`, `json_object`, `structured_outputs`, forced tool calls) heals at grammar
  boundaries: a token the grammar forbids gives its probability to its longest allowed prefix token (`"],\n` to `"]`)
  instead of being dropped, unlike vLLM, which masks it whole. The outputs allowed are the grammar's; the choice at a
  boundary keeps the model's intent (open-ended arrays end without `maxItems`).
- GLM-5.3 thinks at `reasoning_effort` low (Low), high (High) or anything else (Max); `none`, `minimal` and
  `enable_thinking: false` close the reasoning with an empty think block (the template has no thinking switch).
- Greedy and seeded requests do not repeat exactly in the default mode.
- With tools in the request, the model sometimes writes non-ASCII characters in the text before a tool call as
  mojibake: an em dash comes out as "\u00e2\u0080\u0094" (its UTF-8 bytes read as Latin-1), an arrow likewise. This is
  GLM-5.3-Flash's own habit under the official tools system prompt, not a decoding error: the FP8 reference picks the
  same tokens at the same place (p 0.90 against the device's 0.89). The reasoning text is not affected.
- A device error during a request ends the server after answering that request with an error.

## License

The software in this repository is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); third-party components are
listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), with the full license texts in `LICENSES/`.

The C and C++ runtime in `runtime/` is the GNU C Library (LGPL-2.1-or-later) and GCC's `libstdc++` and `libgcc_s`
(GPL-3.0-or-later WITH the GCC Runtime Library Exception 3.1), unmodified from the build host's Ubuntu packages.
`qb2-serve` loads them dynamically through the bundled loader, so you can replace them with your own builds.
`RUNTIME_SOURCES.txt` names the exact source package and version of each file and where to get it; the packages'
copyright files are in `LICENSES/packages/`.

GLM-5.3-Flash and the weights made from it are under the MIT License, Copyright (c) 2026 Z.AI Co., Ltd
([LICENSES/MIT-GLM-5.3-Flash.txt](LICENSES/MIT-GLM-5.3-Flash.txt), the `LICENSE` of `zai-org/GLM-5.3-Flash`). The
DFlash2 drafter weights are derived from `incoai/GLM-5.3-Flash-DFlash2` (revision 6cc6c481), licensed Apache-2.0 as
declared in that repository's README (it has no LICENSE file; the Apache-2.0 text is [LICENSE](LICENSE)), and were
converted to BFP8 for the chips by Tenstorrent.
