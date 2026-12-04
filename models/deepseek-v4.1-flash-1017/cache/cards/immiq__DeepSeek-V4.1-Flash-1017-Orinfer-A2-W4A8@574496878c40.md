---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
language:
- zh
- en
tags:
- orinfer
- ascend910b
- w4a8
- smoothquant
- gptq
- safetensors
- dspark
- vision
inference: false
---

# DeepSeek-V4.1-Flash-1017 — Orinfer A2 W4A8 (`v0.5.1`: 512K Context, EP8-Balanced + INT8 `FRACTAL_NZ` W8)

Native Ascend 910B (TP8, CANN 9.2, Linux aarch64, glibc 2.34+) activation-calibrated quantized model data for **Orinfer `v0.5.1`**, supporting a **512K (`524,288` tokens) context window**, text, thinking, DSML function tools, single/multi-image vision, and DSpark parallel speculative decoding.

> **Drop-In `v0.5.1` Upgrade (2026-12-04 — Zero Weight Re-Download from `v0.5.0`)**: All **205 weight shards (`508.41 GiB`) are 100% byte-identical to `v0.5.0`**. Upgrading an existing `v0.5.0` checkout only requires installing the `v0.5.1` execution package and pulling the updated metadata (`cache/model.json`, `publication.json`, `release-manifest.json`). Historical tags (`v0.5.0`, `v0.4.6`, etc.) remain intact for rollback.
>
> **Upgrading from `v0.4.6`?**: `v0.5.x` preserves the unrotated activation-calibrated weight values introduced in `v0.4.6` (`SmoothQuant + 262K Act-Order Hessian-GPTQ + L15/L39 W8`), applies lossless **EP8 load-balanced expert placement** across all 40 MoE layers (80 GPU W4 shards, `weights/shared/model-common.safetensors`, and `vision.safetensors` router biases), and repacks the **24 INT8 W8 shards** (`weights/gpu/rank-0{0..7}/layer-{15,39}-w8.safetensors` in standard `FRACTAL_NZ` `[48, N/32, K/16, 16, 32]` and `weights/dspark/rank-0{0..7}-layers-40-42.safetensors` in transposed `FRACTAL_NZ` `[16, K/32, N/16, 16, 32]`). All **96 Engram host table shards** (`weights/host/`, ~206 GiB) plus `weights/shared/embedding.safetensors` and `weights/dspark/{embedding,shared}.safetensors` (99 shards / ~209 GiB total) are byte-identical to `v0.4.6` and can be hardlinked before downloading.

## Matching Execution Package (`v0.5.1`, 512K)

```text
8771922f0432f11ae66284c4cb412214457efd05ed409c69ccfb51b760073dba
```

- **Orinfer Release**: [`v0.5.1`](https://github.com/iMMIQ/orinfer/releases/tag/v0.5.1) (`9bb04efb5b91ba8fa3296e7d45a8360baf92d184`)
- **Execution archive**: `orinfer-exec-deepseek-v41-flash-1017-w4a8-ascend910b-v0.5.1.tar.xz` (`sha256: 29250da2442e8d183b0ec47f520e3bc6bfcfff4ab6956b4cbff72bbccb9cf949`)
- **Context window**: `524,288` tokens (512K; exact FP32 YaRN `rope_f32_v1` codec, 128-way `PacketActive`-guarded `topk.merge_tree`, `912 MiB/card` indexer workspace aliasing into `w4.workspace`)
- **Weight shards**: `205` safetensors containers (`508.41 GiB` total, byte-identical to `v0.5.0`, including 206 GiB host-resident Engram tables)

## Quantization & Physical Layout Architecture

- **Unrotated Native-Grid Activation-Calibrated Weights (`v0.4.6+`)**: SmoothQuant across all 40 layers (`q_norm`, `attn_norm`, TP8 `shared_experts`, W4A8-gated `ffn_norm`, per-expert SwiGLU), 262,144-token routing-weight-exact Act-Order Blocked Hessian-GPTQ (+ Gauss-Seidel `CD=1` on `L00, L02–L05, L07, L37–L38`) across 38 W4 routed-expert layers in Ascend Transposed-NZ, lossless INT8 on `L15`/`L39` and DSpark `mtp.0/1/2`, and BF16 KV-source projections on `L02/L08/L14/L20`.
- **EP8 Load-Balanced Expert Placement (`v0.5.0+`)**: Lossless per-layer expert permutation across the 8 EP ranks (`layers-*.safetensors`, `layer-{15,39}-w8.safetensors`, `model-common.safetensors` router `ffn.gate.{weight,bias}`, and `vision.safetensors` `ffn.gate.bias_vl`).
- **Native INT8 `FRACTAL_NZ` W8 Banks (`v0.5.0+`)**: `L15`/`L39` routed experts in standard `FRACTAL_NZ` (`[48, N/32, K/16, 16, 32]`) and DSpark `L40-L42` draft experts in transposed `FRACTAL_NZ` (`[16, K/32, N/16, 16, 32]`).

## Verified Results (8× Ascend 910B3 TP8, CANN 9.2)

| Metric | `v0.4.6` (`0a6c09f4...`, 262K) | `v0.5.0` (`01b9852e...`, 262K) | **`v0.5.1` (`8771922f...`, 512K)** |
| --- | ---: | ---: | ---: |
| Context Window (`max_context`) | `262,144` | `262,144` | **`524,288` (2×)** |
| Idle Free HBM (post-435 ACL Graphs) | `7.35 GiB/card` | `11.57 GiB/card` | **`11.94 GiB/card` (`+375 MiB`)** |
| Frozen 240s Mini-Weka (`c=16`, `seed=20261002`) | `130` reqs (`0` err) | `250 / 249 / 250` reqs (`0` err) | **`250` reqs (`0` err)** |
| Mini-Weka Warmup Wall Time | `99.44 s` | `46.47 s` (`46.57` / `46.67 s`) | **`46.57 s`** |
| Mini-Weka Committed Prefill / Decode Tokens | — / `22,656` | `5,272,621` / `41,728` | **`5,302,652` (+0.57%) / `42,215` (+1.12%)** |
| ACL Graph Hit Rate / Evictions | `99.5%` / `0` | `99.2%` / `0` | **`99.75%` / `0`** (`3,635` hits, `0` dynamic captures) |
| Held-out 1,556-pos NLL / KL vs. Official MXFP4+FP8 | `mean KL = 0.01992` | `mean_nll = 1.6751` (strict) | **`mean_nll = 1.6690`** (`ΔNLL = −0.00087`, `mean KL = 0.0232`, `argmax = 95.50%`, `top-3 = 99.49%`, prod HCCL) |
| Native Batch `test-chat-b8` Prefill | — | `19,086 tok/s` (strict) | **`20,619 tok/s`** (prod HCCL) |

### 512K & High-Concurrency Live Serving (`v0.5.1`)

- **518K Multi-Depth NIAH** (`517,929` prompt tokens, needles at `15K / 217K / 341K / 492K`): cold **`19.10 s`** (`27,111 tok/s`, **4/4 exact recall**); warm prefix hit **`2.62 s`**, exact recall; `>524,288` cleanly rejected with HTTP `400`.
- **16-Concurrency Stress**: shared 414K prefix **`5.98 s`** (`16/16`); mixed `2×361K + 4×64K + 10×8K` **`34.15 s`** (`16/16`); unshared `16×~364K` (`5.83M` tokens) **`186.09 s`** (**`31,308 tok/s`** aggregate prefill, `16/16` exact recall, `0` OOM / `0` errors).
- **Concurrency Envelope** (`10.44 GiB` net KV HBM/card): unshared active requests scale to `32` at ≤64K, `28` at 128K, `19` at 256K, `14–15` at ~364K, and `10–11` at full 512K (`984 MiB/req/card`); shared 512K prefixes reach the full `32`-slot active cap via VMM page sharing.

Historical machine-readable benchmark records are preserved in [benchmarks/a2-v0.5.0-acceptance-20261202.json](benchmarks/a2-v0.5.0-acceptance-20261202.json) and [benchmarks/a2-norot-gptq-sq-20261126.json](benchmarks/a2-norot-gptq-sq-20261126.json).

## Usage

```bash
tar -xf orinfer-v0.5.1-linux-aarch64.tar.xz
bin/orinfer package install orinfer-exec-deepseek-v41-flash-1017-w4a8-ascend910b-v0.5.1.tar.xz
hf download immiq/DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8 --local-dir ./DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8
bin/orinfer validate-model ./DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8

source /usr/local/Ascend/cann/set_env.sh
export ASCEND_COREDUMP_SIGNAL=none
export ORINFER_A2_HOST_TABLE_MIB=212000
export ORINFER_VISION_CACHE_MIB=1024
export HCCL_OP_EXPANSION_MODE=AIV HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_EXEC_TIMEOUT=120
bin/orinfer serve ./DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8 \
  --model deepseek-v4.1 --listen 127.0.0.1:8088 \
  --mtp-drafts auto --max-speculative-tokens 0 --graph full \
  --prefix-cache-mib 8192 --kv-offload-mib 262144 \
  --request-body-mib 64 \
  --queue-timeout-ms 60000 --output-timeout-ms 180000 \
  --drain-timeout-ms 120000
```

## Attribution

Model weights retain the upstream MIT license in `LICENSE`; upstream model documentation is preserved in `SOURCE-README.md`. Orinfer is licensed under LGPL-3.0-or-later.
