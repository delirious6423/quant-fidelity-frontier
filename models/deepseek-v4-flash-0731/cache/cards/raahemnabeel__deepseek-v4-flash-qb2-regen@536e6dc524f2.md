---
license: apache-2.0
pipeline_tag: text-generation
base_model:
- deepseek-ai/DeepSeek-V4-Flash-0731
base_model_relation: quantized
tags:
- tt-model-cache
- tt-model-catalog
- tt-model-manager
- blackhole
- p300x2
- quietbox-2
- tenstorrent
- thin
- bare-metal
- deepseek-v4
tt_model_summary: 60 t/s B=1, 88-95 t/s B=8, 256K default / 1M ctx, text-only
---

# DeepSeek-V4-Flash-0731 on Tenstorrent QuietBox 2 (p300x2)

> Derived from [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) (`7872f01b`) by DeepSeek-AI, with unmodified upstream weights downloaded directly from the original repository and converted locally on first start. See the original model card for training and base evaluation details.

DeepSeek-V4-Flash-0731 is a 43-layer Mixture-of-Experts causal language model (`DeepseekV4ForCausalLM`, 256 routed experts with top-6 routing plus 1 shared expert per MoE layer, 3 hash-routed entry layers, 64 attention heads, 129,280 vocabulary, 1,048,576 native position embeddings). Text only, served with three elastic context profiles (`default`: 4 × 256K, `1m`: 1 × 1M, `wide`: 8 × 128K), chunked prefill interleaving (`--prefill-chunk 640`, `--decode-burst 4`), and a 16 GiB host RAM session KV cache.

This package runs on **Tenstorrent QuietBox 2** (`2x p300c` = 4 Blackhole ASICs, `P300x2` topology) using a prebuilt native Linux `x86_64` binary (`bin/tt-lab`) with embedded Blackhole RISC-V firmware and a bundled glibc runtime (`runtime/`), requiring no Python runtime, PyTorch, Docker, or tt-metal at serve time.

Packaged with [tt-model-manager](https://github.com/tenstorrent/tt-model-manager) (schema v6).

## At a glance

| | |
| --- | --- |
| **Hardware** | Tenstorrent QuietBox 2 (`4x Blackhole`, `P300x2`) |
| **Context** | 262,144 tokens default (`default`: 4 × 256K elastic); 1,048,576 tokens (`1m`); 131,072 tokens (`wide`: 8 × 128K) |
| **Modality** | Text only |
| **Runtime** | Native `x86_64` C++20 binary (`bin/tt-lab`) + bundled glibc runtime |
| **Weights** | Upstream [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) (`7872f01b`), locally converted to `.ttq` on first start |
| **License** | Apache-2.0 (package and runtime); see upstream model repository for weight license |

## Intended use

General text generation, multi-turn chat, coding, reasoning (thinking mode), and OpenAI-style function/tool calling.

## Prerequisites

- **Tenstorrent CLI (`tt`):** install via `tt-cli` (which bundles `tt-model`).
- **Hardware & driver:** Tenstorrent QuietBox 2 (`4x Blackhole`, `P300x2`), Linux `x86_64` CPU with AVX2 (`x86-64-v3`), `tt-kmd >= 2.11.0`.
- **Host RAM:** 64+ GiB recommended (host expert staging and 16 GiB RAM session KV cache).
- **Disk space:** ~325 GiB free (~156 GiB upstream checkpoint + ~165 GiB locally cached `.ttq` files).

## Quickstart

```bash
# Default profile (4 users x 256K elastic context)
tt serve raahemnabeel/deepseek-v4-flash-qb2-regen

# Full 1M context (1 user x 1,048,576 elastic context)
TT_DSV4_PROFILE=1m tt serve raahemnabeel/deepseek-v4-flash-qb2-regen

# High concurrency (8 users x 128K elastic context)
TT_DSV4_PROFILE=wide tt serve raahemnabeel/deepseek-v4-flash-qb2-regen
```

On the first start, `run.sh` downloads `deepseek-ai/DeepSeek-V4-Flash-0731` (`~156 GiB`) if not already in the Hugging Face cache, converts it once to `.ttq` (`~3–6 min` on CPU, cached under `~/.cache/tt-model/dsv4-flash-ttq/`), loads the 4 Blackhole chips (`~105 s`), and listens on `http://127.0.0.1:20000` (or the port passed via `--port`). Subsequent starts skip conversion and load directly from the cached `.ttq` directory.

Check server status or stop cleanly:

```bash
tt model ps
tt model stop raahemnabeel/deepseek-v4-flash-qb2-regen
```

See [`SERVING.md`](SERVING.md) for `--prepare-only`, local checkpoint/weight overrides, and environment variables.

## Serving profiles

| Profile | Concurrency | Max context / user | Elastic start tier | Resident experts / learned layer (start → max) | Command |
| --- | ---: | ---: | ---: | --- | --- |
| `default` | 4 | 262,144 (256K) | 16K | ~196 → 157 | `tt serve raahemnabeel/deepseek-v4-flash-qb2-regen` |
| `1m` | 1 | 1,048,576 (1M) | 64K | 197 → 158 | `TT_DSV4_PROFILE=1m tt serve raahemnabeel/deepseek-v4-flash-qb2-regen` |
| `wide` | 8 | 131,072 (128K) | 16K | 192 → 155 | `TT_DSV4_PROFILE=wide tt serve raahemnabeel/deepseek-v4-flash-qb2-regen` |

Every profile uses elastic KV allocation: short and medium prompts run at the start tier with maximum on-device expert residency, expanding KV DRAM only when a longer prompt requires it and shrinking back once long sessions finish.

## Capabilities

Exposes an OpenAI-compatible HTTP API on `http://127.0.0.1:<port>`:

- `GET /v1/models`
- `POST /v1/chat/completions` (streaming and non-streaming)
- `POST /v1/completions` (streaming and non-streaming)

Supports reasoning/thinking mode (`"chat_template_kwargs": {"thinking": true}` / `false`) and OpenAI function/tool calling (`tools`, `tool_choice`).

## Expected performance

### Accuracy

| eval | this package | reference | prompts |
| --- | --- | --- | --- |
| GSM8K (exact match) | 98.0% (49/50) | — | 50 |
| MMLU | 83.0%–85.0% | — | 100 |
| Needle retrieval (2K / 8K / 16K / 30K tokens) | 100% (4/4) | — | 4 |
| Teacher-forced 32K prompt KL divergence vs exact reference | 0.00293 (97.66% top-1) | 0.0 | 128 steps |

### Serving speed

Single-user decode reaches **60.9 tok/s** (`1m`) and **60.7 tok/s** (`default`) at short context (up to **62.7 tok/s** peak on short prompts), with **51–52 ms** TTFT on 4K prefix-cache hits and up to **87.9–94.5 tok/s** aggregate decode across 8 concurrent users on `wide`.

| Profile | ISL | OSL | Concurrency | N | TTFT (ms) | Prefill (tok/s) | Decode (tok/s/u) | Total (tok/s) | E2EL (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default` (`4 × 256K`) | 126 | 128 | 1 | 1 | 406 | 310.3 | 60.7 | 51.3 | 2.50 |
| `default` (`4 × 256K`) | 1,134 | 128 | 1 | 1 | 1,008 | 1,125.2 | 60.5 | 41.2 | 3.11 |
| `default` (`4 × 256K`) | 4,698 | 128 | 1 | 1 | 3,869 | 1,214.3 | 50.3 | 20.0 | 6.39 |
| `default` (`4 × 256K`, prefix-cache hit) | 4,698 | 128 | 1 | 1 | 51 | — | 52.6 | 51.9 | 2.47 |
| `default` (`4 × 256K`) | 160 | 128 | 4 | 4 | 1,584 | 404.0 | 22.3 | 70.4 | 7.27 |
| `1m` (`1 × 1M`) | 126 | 128 | 1 | 1 | 413 | 305.3 | 60.9 | 51.2 | 2.50 |
| `1m` (`1 × 1M`) | 1,134 | 128 | 1 | 1 | 1,003 | 1,130.6 | 60.6 | 41.3 | 3.10 |
| `1m` (`1 × 1M`) | 4,698 | 128 | 1 | 1 | 2,724 | 1,724.7 | 50.2 | 24.4 | 5.26 |
| `1m` (`1 × 1M`, prefix-cache hit) | 4,698 | 128 | 1 | 1 | 52 | — | 52.5 | 51.8 | 2.47 |
| `1m` (`1 × 1M`) | 32,768 | 64 | 1 | 1 | 52,000 | 614.0 | — | — | — |
| `wide` (`8 × 128K`) | 154 | 128 | 1 | 1 | 476 | 323.3 | 59.7 | 49.2 | 2.60 |
| `wide` (`8 × 128K`) | 1,386 | 128 | 1 | 1 | 1,199 | 1,155.6 | 58.6 | 38.0 | 3.37 |
| `wide` (`8 × 128K`) | 4,698 | 128 | 1 | 1 | 3,990 | 1,177.6 | 49.9 | 19.6 | 6.53 |
| `wide` (`8 × 128K`) | 154 | 128 | 4 | 4 | 1,232 | 499.8 | 22.3 | 73.8 | 6.94 |
| `wide` (`8 × 128K`) | 154 | 128 | 8 | 8 | 979 | 1,258.4 | 12.0 | 87.9 | 11.62 |

Measured on one Tenstorrent QuietBox 2 (`4x Blackhole`, `P300x2`) over streamed HTTP (`/v1/chat/completions`, greedy, thinking off, distinct prompts per concurrent request). Prefill tok/s = total prompt tokens / mean TTFT; decode tok/s/u = `(OSL - 1) / (E2EL - TTFT)`. `default` and `wide` use chunked prefill interleaving (`--prefill-chunk 640 --decode-burst 4`); `1m` uses unchunked prefill for faster single-user TTFT at 4K+.

## Limitations

- **Text only:** No image, audio, or video inputs.
- **Hardware coverage:** Tested on QuietBox 2 (`4x Blackhole`, `P300x2`) only; other topologies (`p150`, `p300`, Galaxy) are not tested with this bundle.
- **Per-user KV partition:** Multi-user profiles (`default`, `wide`) divide maximum context evenly across user slots (256K/user for `default`, 128K/user for `wide`); use `--profile 1m` when a single request needs more than 256K tokens.
- **Local bind address:** `bin/tt-lab serve` binds `127.0.0.1:<port>` (loopback only).
- **Quantization:** Weights are converted to Blackhole BFP formats on first launch; outputs are close to but not bit-identical to the upstream FP8/BF16 reference (see KL divergence above).
- **First-start footprint:** Requires ~325 GiB total disk and ~3–6 min of CPU time on first start to convert upstream safetensors to `.ttq`.
- **Not for safety-critical use:** Do not rely on unreviewed outputs for medical, legal, financial, or safety-critical decisions.

## Source code

Full C++20 host and Blackhole RISC-V firmware source for `bin/tt-lab` is included under `extra_code/tt_lab_deepseek_v4_flash/` (Apache-2.0), along with `BUILD_INFO.json` recording the exact compiler and toolchain metadata.

To rebuild `bin/tt-lab` from source (requires `g++` with C++20 support, Python 3, and Tenstorrent SFPI 7.76.0):

```bash
cd extra_code/tt_lab_deepseek_v4_flash
python3 make.py --env SFPI_PATH=/path/to/sfpi-7.76.0 _out/tt-lab
```

## Licensing

- **Package, launcher scripts, runtime (`bin/tt-lab`), and source (`extra_code/`):** Apache-2.0 (`LICENSE`, `LICENSE_understanding.txt`, `NOTICE`).
- **Model weights:** Governed by the license in [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731).

## Feedback

- Open a discussion on this repository's Community tab for model-package questions.
- Run `tt report issue` for issues with the `tt` CLI itself, or contact `support@tenstorrent.com`.

## Provenance

- **Base model:** [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) @ `7872f01b1d1fe23eabc4c98b48bffcef5a386062`
- **Bundle schema:** `tt-model-manager` v6 (`tt_kernel_manifest.json`)
- **Integrity:** Verify all shipped files with `sha256sum -c SHA256SUMS` (`PROVENANCE.json` records binary and data digests).
