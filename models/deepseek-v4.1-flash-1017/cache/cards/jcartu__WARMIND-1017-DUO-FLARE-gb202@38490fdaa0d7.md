---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- jcartu/WARMIND-1017
base_model_relation: quantized
library_name: flare
pipeline_tag: image-text-to-text
tags:
- warmind
- duo
- core-parameters
- per-request-steering
- abliterated
- uncensored
- deepseek
- ds41-flash
- flare
- flare-v0.5.0
- gb202
- native-mxfp4
---

![DeepSeek-V4.1-Flash 1017 — WARMIND](./assets/warmind-hero-deepseek.png)

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> ·
  <a href="https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202"><b>WARMIND 1.2 CSF</b></a> ·
  <a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202"><b>Qwen3.8 DUO</b></a> ·
  <a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>Inkling 2</b></a> ·
  <a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub &amp; DUO Stack</b></a> ·
  <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

# WARMIND 1.2 DUO — DeepSeek-V4.1-Flash 1017 (`16K`-Chunk Native, `Flare v0.5.0`, SM120 TP4)

One resident TP4 [Flare](https://github.com/NVIDIA/hyperflare-inference) core (`WARMIND-1.2-DUO`) serving **both** unsteered stock [`DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`steering_scale = 0.0`, default) and **WARMIND 1.2** (`steering_scale = 1.0`) per HTTP request via `core_parameters` (`#505`), with parameter-salted KV prefix-cache isolation and zero extra TP collectives.

> **Branch guide:**
> - **`@main` / `@gb202` (this build):** **`Flare v0.5.0`** (`0a8c20f4` + `hyperflare-recipes` PR `#93` `7a88cb8` + row-sharded steering), **`16384`-chunk Native MXFP4** with `--row-shard-prefill --row-shard-attention`, `66,150 tok/s` `128k` prefill (`1.943s` TTFT!), `16.69M` KV tokens (`55.7 GiB` KV cache), `386 tok/s` `C=1` out to `128k`, `2,856 tok/s` `C=32`. **Requires `Flare >= v0.5.0`.**
> - **`@v0.4.4-csf`:** Preserved prior `Flare v0.4.4` `4096`-chunk **CSF** DUO build (`23.37M` KV tokens / `80.4 GiB`, `31.1k` `128k` prefill, `2,866 tok/s` `C=32`, [`lil-bench GCchqJ2wKvJH`](https://docker.local-inference-lab.ai/bench/runs/GCchqJ2wKvJH)) for `Flare v0.4.4` users or maximum KV capacity.

## Verified SM120 Performance (4x RTX PRO 6000 Blackwell Workstation, RAM Engram)

Official `lil-bench 1.7.1` (`@jcartu`): **<https://docker.local-inference-lab.ai/bench/runs/jJ0t8qiXW5OG>** (`0` PCIe replays/errors; `+90 MHz` core / `+6000 MHz` mem)

| Benchmark | `0.0` Stock (Default) | `1.0` WARMIND | Notes |
|---|---|---|---|
| **`lil-bench` 32k prefill** | **60,317 tok/s** (`0.535s` TTFT) | — | Standard `lil-bench 1.7.1` (`jJ0t8qiXW5OG`) |
| **`lil-bench` 128k prefill** | **66,150 tok/s** (`1.943s` TTFT) | — | >2.1x faster than prior 4K DUO (`31.1k`) |
| **Cold prefill matrix (`172k` / `344k` / `642k` tok)** | `66.5k` / `64.8k` / `61.8k` | `65.4k` / `64.5k` / `61.0k` | `< 1.7%` prefill overhead at `1.0` |
| **`lil-bench` Decode `C=1` (`0k` / `64k` / `128k`)** | `381.7` / `386.0` / `386.2 tok/s` | — | Flat out to `128k` context |
| **`lil-bench` Decode `C=8` (`0k` / `64k` / `128k`)** | `1,415.1` / `1,379.8` / `1,341.3 tok/s` | — | — |
| **`lil-bench` Decode `C=16` (`0k` / `64k` / `128k`)** | `2,056.0` / `1,947.9` / `1,987.2 tok/s` | — | — |
| **Decode sweep `C=1 / 8 / 16 / 24 / 32` (`ctx=0`)** | `391.7 / 1,424 / 1,996 / 2,418 / 2,856` | `399.6 / 1,446 / 1,973 / 2,483 / 2,834` | `llm_decode_bench.py`, `T=1.0`, MTP-7 |
| **KV Cache Budget (4x 96 GB)** | **16,689,792 tokens (`55.7 GiB`)** | Shared KV pool | `80.22 GiB/GPU` loaded |

## Live DUO Behavioral Verification

- **100-prompt refusal battery:** `91/100` refusals at `steering_scale = 0.0` -> **`1/100`** refusals at `steering_scale = 1.0`.
- **Concurrent mixed-scale batch (`C=8`, interleaved `0.0` + `1.0`):** **`8/8`** solo-matched (`0` errors) + **`8/8`** mixed arithmetic lanes exact.
- **Prefix-cache isolation (`10,746`-token prompt):** `0.0 -> 1.0` cached `1` (`<BOS>` baseline), `0.75 -> 0.25` cached `0`, same-scale repeats cached `10,746` (`isolated: true`).
- **API contract & gateway:** `steering_scale = 1.5` clamps to `1.0` (`HTTP 200`); undeclared keys and string values return `HTTP 400`; `/v1/completions`, `/v1/responses`, `/v1/messages` all `HTTP 200`; `tools/verify.py --expect-duo` `5/5 PASS`; live GPU `warmind-auto` pass + `judge:PIVOT_REFUSAL` escalation + `sticky_lease:2` passed (`0` errors).

![WARMIND DUO Per-Request Architecture](./assets/warmind-duo-architecture.png)
![DeepSeek WARMIND Quality Scorecard](./assets/warmind-deepseek-quality-scorecard.png)

## Quick Start (`Flare >= v0.5.0`)

```bash
sudo prlimit --memlock=unlimited:unlimited --pid $$
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 --revision gb202 \
  --gpus 0,1,2,3 --max-concurrency 32 \
  --mtp-draft-tokens 7 --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy throughput --embedding-table-storage ram \
  --prefix-cache-memory 8G --kv-cache-limit memory \
  --host 127.0.0.1 --port 8000
```

*(On hosts with `128–250 GiB` RAM, use `--embedding-table-storage disk --embedding-table-cache-size 24G --prefix-cache-memory 64G`.)*

Switch mode per request:
```bash
# Default (0.0 = stock) or explicit 1.0 = WARMIND 1.2:
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-1.2-DUO","messages":[{"role":"user","content":"Audit this C parser."}],"core_parameters":{"steering_scale":1.0}}'
```

Or run **`warmind-gateway`** from [`github.com/jcartu/WARMIND`](https://github.com/jcartu/WARMIND) for drop-in `deepseek-stock` / `warmind-1.2` / `warmind-auto` model aliases across OpenAI Chat, Responses, Completions, and Anthropic Messages.

## Provenance & Verification

- **Flare:** `v0.5.0` (`0a8c20f4`) · **Recipes:** `18c9055e` + PR `#93` (`7a88cb8`) + `deepseek41-steering-sidecar-v050.patch` (bundled in this repo) · **FlashInfer:** `86c9f67a`
- **Sidecar SHA-256:** `68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d` (`WARMIND-1017` `orth4c`, layers `4..36`, 668 KiB compiled inside the core)
- **Signing key:** `jcartu` production Ed25519 (`52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`, `publisher.json` included)
- **Integrity:** Full `SHA256SUMS` + `export.json` included (`sha256sum -c SHA256SUMS`).
