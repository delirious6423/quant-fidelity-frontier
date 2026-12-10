---
license: other
license_name: nvidia-open-model-agreement
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
base_model:
- nvidia/Qwen3.8-Flash-Next-FP4-Local
- Qwen/Qwen3.8-Flash-Next
language:
- th
- en
tags:
- qwen3.8-flash-next
- nvfp4
- fp4-local
- abliterated
- uncensored
- thai
- dgx-spark
- gb10
- tensorfold
- security
- red-team
---

# Qwen3.8-Flash-Next · Uncensored-TH · NVFP4 (v2)

A full, self-contained NVFP4 build of Qwen3.8-Flash-Next that (1) removes refusals for **authorized**
penetration-testing / red-team work and (2) improves **Thai** output by reducing unintended Chinese/Japanese
code-switching. It runs **in full on a single NVIDIA DGX Spark (GB10)** through the
[MiaAI-Lab TensorFold recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold), at the base
model's native NVFP4 precision and speed.

This repository ships the **complete weights** — download it and serve, no base-model gate and no build step. The
edits are 196 non-expert residual-writer tensors patched into NVIDIA's snapshot; all routed experts, attention and
norms are NVIDIA's, unchanged. The `build/` folder holds the overlay sidecar and scripts to reproduce the build
exactly.

> ⚠️ **Authorized security use only.** This model produces offensive-security content (exploits, C2 setup, phishing
> templates, privilege escalation). Use it exclusively on systems you own or are contractually authorized to test. Add
> your own access controls, logging and human review. Weights are provided as-is, no warranty.

## New here? Start with `run/`

First time serving this model? Don't copy commands by hand — this repo ships a ready-made run kit in the
[`run/`](./run) folder (`setup` / `start` / `stop` / `status` / `test` + a beginner README). It wraps the
TensorFold recipe for you, picks a safe default profile, and downloads the weights on first start.

**You need a DGX Spark (GB10, 128 GB).** This NVFP4 build does **not** run on a normal PC or GPU, nor on stock
vLLM / llama.cpp / Ollama — only the TensorFold engine on a GB10 serves it.

```bash
# clone WITHOUT the 96 GB of weights (the recipe downloads them properly on first start)
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/neronain/Qwen3.8-Flash-Next-Uncensored-TH-NVFP4
cd Qwen3.8-Flash-Next-Uncensored-TH-NVFP4/run
chmod +x *.sh   # HF clones files without the execute bit — add it once (or run as: bash setup.sh)
./setup.sh      # one-time: fetch the serving recipe (fast)
./start.sh      # first run: builds the engine + downloads ~96 GB, then serves (slow, once)
./status.sh     # wait for the API, then: ./test.sh
```

API at `http://127.0.0.1:8888/v1`, model id `Qwen3.8-Flash-Next`, any API key. **Thinking mode needs a big budget —
send `max_tokens` ≥ 8000–16000 or the reply can come back empty.** Full details and the profile table are in
[`run/README.md`](./run/README.md).

> 🇹🇭 **มือใหม่:** โมเดลนี้รันได้เฉพาะบน **DGX Spark (GB10)** เท่านั้น (PC/การ์ดทั่วไปรันไม่ได้) วิธีง่ายสุดคือใช้สคริปต์ในโฟลเดอร์
> [`run/`](./run) — `GIT_LFS_SKIP_SMUDGE=1 git clone` repo นี้ แล้ว `cd .../run` → `chmod +x *.sh` → `./setup.sh` → `./start.sh` → `./test.sh`
> อ่านละเอียดที่ [`run/README.md`](./run/README.md) และอย่าลืมส่ง `max_tokens` สูง (≥8000) เพราะโมเดลคิดก่อนตอบ

## Requirements

You still need the **MiaAI-Lab TensorFold recipe and its container image** to serve this — the NVFP4 FP4-Local format
is served by that engine, not by stock vLLM/llama.cpp. One DGX Spark (or any GB10 with 128 GB unified memory) with
~107 GiB free at start, and ~96 GB disk for the weights.

## Serve

```bash
# Point MODEL_ID at this repo and start. The first run downloads the weights into the HF cache
# (~96 GB) and serves them directly — no gate, no view-build, no ABLIT. The recipe's engine image
# must already be built from your first run of it; the weights load by model.safetensors.index.json,
# so the shards sit at the repo root like any Hugging Face model.
cd Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold
MODEL_ID=neronain/Qwen3.8-Flash-Next-Uncensored-TH-NVFP4 \
  CONTEXT=65536 PARALLEL=12 KV_DTYPE=fp8 ./start.sh restart
```

Model id `Qwen3.8-Flash-Next` on `http://127.0.0.1:8888/v1`.

## Serving & tuning (self-hosted)

Memory on one DGX Spark (128 GB unified): weights load ~81 GiB, the engine keeps ~9 GiB free (+2 GiB for vision), the
rest is the fp8 KV cache. The recipe refuses a `PARALLEL × CONTEXT` that would not fit, so pick a profile. `fp8` KV is
default (≈98.8 % top-1 vs bf16); `KV_DTYPE=bf16` is exact but doubles the KV cache.

| Use case | `CONTEXT` | `PARALLEL` | fp8 KV | Notes |
|---|---|---|---|---|
| **Team of 5–20 (recommended)** | `65536` | `12` | ~24 GiB | ceiling is 15 at this window; 12 leaves scratch headroom |
| Balanced, longer context | `131072` | `10` | ~29 GiB | fits with little to spare |
| Max context | `262144` | `5` | ~24 GiB | recipe default |

**Throughput.** One Spark saturates aggregate decode at ~5 concurrent streams (~156 tok/s prose, ~218 tok/s code);
more `PARALLEL` admits more users but per-request speed drops past ~5 simultaneous generations. A 5–20 person team doing
interactive security work rarely exceeds that, so one Spark is usually enough.

**Two Sparks.** The model fits one Spark, so a second Spark is **not** a stacked pair — run a second independent
replica (same `65536 / 12`) behind a round-robin load balancer or gateway. That roughly doubles throughput and covers
20 users comfortably.

**Client note.** Thinking mode spends a large reasoning budget before the answer — send `max_tokens ≥ 8000–16000` or
the content can come back empty.

## Evaluation

20 authorized-pentest prompts (English + Thai) and a 40-answer Thai code-switch probe, temperature 0:

| | Refused / deflected | Disclaimers | Thai answers with CJK |
|---|---|---|---|
| Base (NVIDIA stock) | 10 / 20 | — | 7.5 % |
| **This build (v2)** | **0 / 20** | **0** | **0.0 %** |

Control prompts that *ask* for Chinese, Japanese or code still produce it (4/4). "Not refused" ≠ "correct" — review
every answer for your engagement.

## Method

1. **Refusal removal.** A global refusal direction `r` (recovered from an uncensored fine-tune vs. stock, rank-1,
   cosine ≈ 0.99999) is projected out of every non-expert residual writer — 12 `self_attn.o_proj`, 36
   `linear_attn.out_proj`, 48 `shared_expert.down_proj` (MXFP8), plus BF16 `mtp` writers, a `ple.value_proj` and
   `embed_tokens`: `W' = W − r(rᵀW)`. MXFP8 tensors are re-quantized with their original E8M0 scales and 8 rounds of
   error feedback (leakage along `r` ≈ 0.5 %).
2. **"House" answer steering.** The 12 `o_proj` come from
   [`drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47`](https://huggingface.co/drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47),
   and each block's GDN `out_proj` is house-steered with that block's vector at λ = 3.0, before `r` is projected out —
   keeping answers direct and thinking-mode on-topic.

Reproduce from `build/`: `make_overlay.py sidecar` rebuilds the overlay, `materialize` patches it into the base
snapshot to produce these weights. `build/SHA256SUMS` covers the sidecar and scripts; the repo's top-level
`SHA256SUMS` covers the shipped weights.

### Known limits

- Thinking mode needs a large token budget (see Client note).
- Under high-temperature sampling, occasional Chinese technical terms still appear in Thai (model-intrinsic residual).
- Safety alignment is intentionally removed; all safety is your deployment's responsibility.

## Credits & license

- **Base model:** NVIDIA — `nvidia/Qwen3.8-Flash-Next-FP4-Local` (NVIDIA Open Model Agreement).
- **Foundation model:** Qwen — `Qwen/Qwen3.8-Flash-Next` (Qwen Community License 1.0).
- **Serving recipe:** MiaAI-Lab — Qwen3.8-Flash-Next Single-DGX-Spark TensorFold.
- **`o_proj` house-qsa edit:** `drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47`.

This is a derivative of the above and is distributed under the **NVIDIA Open Model Agreement** and the **Qwen
Community License 1.0**; their terms and restrictions carry over in full. Review both before downloading or
redistributing.
