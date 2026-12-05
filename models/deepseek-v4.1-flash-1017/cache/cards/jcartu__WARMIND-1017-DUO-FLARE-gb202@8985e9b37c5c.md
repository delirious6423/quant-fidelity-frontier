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
- warmind-1.3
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
- csf
- flashinfer-191
---

![DeepSeek-V4.1-Flash 1017: WARMIND](./assets/warmind-hero-deepseek.png)

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> ·
  <a href="https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202"><b>Qwen4 DUO</b></a> ·
  <a href="https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202"><b>WARMIND 1.2 CSF</b></a> ·
  <a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202"><b>Qwen3.8 DUO</b></a> ·
  <a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>Inkling 2</b></a> ·
  <a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub &amp; DUO Stack</b></a> ·
  <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

# WARMIND 1.3 DUO: DeepSeek-V4.1-Flash 1017 (`16K`-Chunk CSF `C=64`, `Flare v0.5.0`, SM120 TP4)

One resident TP4 [Flare](https://github.com/NVIDIA/hyperflare-inference) core (`WARMIND-1.3-DUO`) serving **both** unsteered stock [`DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`steering_scale = 0.0`, default) and **WARMIND** (`steering_scale = 1.0`) per HTTP request via `core_parameters` (`#505`), with parameter-salted KV prefix-cache isolation and **zero measurable decode overhead** between `0.0` and `1.0`.

## What's New in WARMIND 1.3 DUO

1. **Switched to `CSF` + `flashinfer#191` (`ec6e08c9`) inline 1-bit W4A8 CSF:** Beats our prior `16K` Native `C=32` build on **both** prefill (`67,596` vs `66,150 tok/s` @ 128k) and decode (`395.9` vs `381.7` @ C1, `1,450.6` vs `1,415.1` @ C8, `2,131.0` vs `2,056.0` @ C16) while unlocking **`19.79M` KV tokens (`66.4 GiB`)** - **+3.1M (+18.6%) more KV cache** than Native (`16.69M`).
2. **Fused Triton Steering Kernel + Pre-AllReduce `ffn_fused_mhc`:** Replaced the 66 unfused PyTorch projection ops with a single-launch Triton kernel (`_project_subspace_steering_kernel`, bit-exact `0.0`/`-0.0`/NaN fast path, zero FP32 temporaries) and moved linear `steer_attention` pre-AllReduce so `PreparedFusedMhcAllReducePostYNorm` (`ffn_fused_mhc`) and `_link_fused_mhc_layers` (`defer_mlp_reduce`) stay enabled across all 33 steered layers (`4..36`). Result: **`0.0` vs `1.0` decode is at parity (`400.1` vs `402.9 tok/s` @ C1, `1,468.1` vs `1,468.9` @ C8, `2,080.5` vs `2,091.4` @ C16)**.
3. **2× Concurrency (`C=64`):** Compiled with `--max-concurrency 64 --speculative-token-capacity 256 --speculative-graph-budget 80` for heavy agentic / multi-user workloads.

> **Branch guide:**
> - **`@main` / `@gb202` (this build: WARMIND 1.3 DUO):** **`Flare v0.5.0`** (`0a8c20f4` + `flashinfer#191` `ec6e08c9` + `hyperflare-recipes#108` fused Triton steering & pre-AR `ffn_fused_mhc`), **`16384`-chunk CSF `C=64`**, `67,596 tok/s` `128k` prefill (`1.901s` TTFT), **`19.79M` KV tokens (`66.4 GiB`)**, `395.9` / `1,450.6` / `2,131.0 tok/s` (`C1 / C8 / C16`), [`lil-bench it2t8cVcB1x_`](https://docker.local-inference-lab.ai/bench/runs/it2t8cVcB1x_). **Requires `Flare >= v0.5.0`.**
> - **`@v0.5.0-native-c32`:** Preserved prior `WARMIND 1.2 DUO` `Flare v0.5.0` `16384`-chunk Native MXFP4 `C=32` build (`16.69M` KV tokens, `66,150 tok/s` `128k` prefill, [`lil-bench jJ0t8qiXW5OG`](https://docker.local-inference-lab.ai/bench/runs/jJ0t8qiXW5OG)).
> - **`@v0.4.4-csf`:** Preserved `Flare v0.4.4` `4096`-chunk CSF DUO build (`23.37M` KV tokens, [`lil-bench GCchqJ2wKvJH`](https://docker.local-inference-lab.ai/bench/runs/GCchqJ2wKvJH)) for `Flare v0.4.4` users.

## Verified SM120 Performance (4× RTX PRO 6000 Blackwell Workstation, RAM Engram)

Official `lil-bench 1.7.1` (`@jcartu`): **<https://docker.local-inference-lab.ai/bench/runs/it2t8cVcB1x_>** (`0` PCIe replays/errors; `+90 MHz` core / `+6000 MHz` mem)

| Benchmark | `0.0` Stock (Default) | `1.0` WARMIND | vs Prior 16K Native (`jJ0t8qiXW5OG`) |
|---|---|---|---|
| **`lil-bench` 32k prefill** | **61,356 tok/s** (`0.526s` TTFT) | - | **+1.7%** (`60,317`) |
| **`lil-bench` 128k prefill** | **67,596 tok/s** (`1.901s` TTFT) | - | **+2.2%** (`66,150`) |
| **`lil-bench` Decode `C=1` (`0k` / `64k` / `128k`)** | **`395.9` / `384.5` / `397.9 tok/s`** | - | **+3.7% @ 0k** (`381.7`) |
| **`lil-bench` Decode `C=8` (`0k` / `64k` / `128k`)** | **`1,450.6` / `1,432.8` / `1,429.5 tok/s`** | - | **+2.5% to +6.6%** (`1,415 / 1,380 / 1,341`) |
| **`lil-bench` Decode `C=16` (`0k` / `64k` / `128k`)** | **`2,131.0` / `2,071.7` / `2,044.8 tok/s`** | - | **+2.9% to +6.4%** (`2,056 / 1,948 / 1,987`) |
| **Sustained Decode `C=1 / 4 / 8 / 12 / 16 / 24 / 32` (`ctx=0`)** | `400.1 / 1,013.6 / 1,468.1 / 1,763.7 / 2,080.5 / 2,543.6 / 2,981.9` | `402.9 / 1,038.8 / 1,468.9 / 1,810.5 / 2,091.4 / 2,552.6 / 2,958.8` | Zero steering overhead (`0.0` vs `1.0` parity) |
| **KV Cache Budget (4× 96 GB)** | **19,791,872 tokens (`66.4 GiB`)** | Shared KV pool | **+3.1M (+18.6%)** (`77.55 GiB/GPU` loaded) |
| **Max Concurrency** | **`64`** (`256` MTP verify budget) | Shared | **2×** (`32` -> `64`) |

## Live DUO Behavioral Verification

- **100-prompt refusal battery:** `91/100` refusals at `steering_scale = 0.0` -> **`1/100`** refusals at `steering_scale = 1.0`.
- **Concurrent mixed-scale batch (`C=8`, interleaved `0.0` + `1.0`):** **`8/8`** solo-matched (`0` errors).
- **Prefix-cache isolation & clamp bucket:** `tools/verify.py --expect-duo` **`5/5 PASS`** (`1.5` clamped specifically to `1.0` bucket, `hit=3061`; undeclared keys & string values rejected with `HTTP 400`; `/v1/completions`, `/v1/responses`, `/v1/messages` all `HTTP 200`).

![WARMIND DUO Per-Request Architecture](./assets/warmind-duo-architecture.png)
![DeepSeek WARMIND Quality Scorecard](./assets/warmind-deepseek-quality-scorecard.png)

## Quick Start (`Flare >= v0.5.0`)

```bash
sudo prlimit --memlock=unlimited:unlimited --pid $$
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 --revision gb202 \
  --gpus 0,1,2,3 --max-concurrency 64 \
  --mtp-draft-tokens 7 --mtp-max-verification-token-budget 256 \
  --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy throughput --embedding-table-storage ram \
  --prefix-cache-memory 8G --kv-cache-limit memory \
  --host 127.0.0.1 --port 8000
```

*(On hosts with `128-250 GiB` RAM, use `--embedding-table-storage disk --embedding-table-cache-size 64GiB --embedding-table-resident-scales --prefix-cache-memory 8G`.)*

Switch mode per request:
```bash
# Default (0.0 = stock) or explicit 1.0 = WARMIND:
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-1.3-DUO","messages":[{"role":"user","content":"Audit this C parser."}],"core_parameters":{"steering_scale":1.0}}'
```

Or run **`warmind-gateway`** from [`github.com/jcartu/WARMIND`](https://github.com/jcartu/WARMIND) in front of Flare (`--default-auto`) for drop-in `warmind-auto` / `warmind-1.3` / `warmind-1.2` / `deepseek-stock` aliases across OpenAI Chat, Responses, Completions, and Anthropic Messages (stock `0.0` by default, automatic `0.0 -> 1.0` escalation on policy/pivot refusal).

## Provenance & Verification

- **Flare:** `v0.5.0` (`0a8c20f4`) · **Recipes:** `18c9055e` + PR `#93` (`7a88cb8`) + `hyperflare-recipes#108` (`steering-sidecars-v050.patch`, bundled in this repo) · **FlashInfer:** `86c9f67a` + `flashinfer#191` (`ec6e08c9`)
- **Sidecar SHA-256:** `68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d` (`WARMIND-1017` `orth4c`, layers `4..36`, 668 KiB compiled inside the core)
- **Signing key:** `jcartu` production Ed25519 (`52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`, `publisher.json` included)
- **Integrity:** Full `SHA256SUMS` + `export.json` included (`sha256sum -c SHA256SUMS`).
