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

# DeepSeek-V4.1-Flash-1017 — Orinfer A2 W4A8 (`v0.5.0`: EP8-Balanced + INT8 `FRACTAL_NZ` W8)

Native Ascend 910B (TP8, CANN 9.2, Linux aarch64, glibc 2.34+) activation-calibrated quantized model data for **Orinfer `v0.5.0`**, supporting text, thinking, DSML function tools, single/multi-image vision, and DSpark parallel speculative decoding.

> **Weight Format Upgrade (`v0.5.0`, 2026-12-03)**: Preserves the unrotated activation-calibrated weight values introduced in `v0.4.6` (`SmoothQuant + 262K Act-Order Hessian-GPTQ + L15/L39 W8`), applies lossless **EP8 load-balanced expert placement** across all 40 MoE layers (80 GPU W4 shards, `weights/shared/model-common.safetensors`, and `vision.safetensors` router biases), and repacks the **24 INT8 W8 shards** (`weights/gpu/rank-0{0..7}/layer-{15,39}-w8.safetensors` in standard `FRACTAL_NZ` `[48, N/32, K/16, 16, 32]` and `weights/dspark/rank-0{0..7}-layers-40-42.safetensors` in transposed `FRACTAL_NZ` `[16, K/32, N/16, 16, 32]`) for higher Cube utilization. All **96 Engram host table shards** (`weights/host/`, ~206 GiB) plus `weights/shared/embedding.safetensors` and `weights/dspark/{embedding,shared}.safetensors` (99 shards / ~209 GiB total) are byte-identical to `v0.4.6` and can be hardlinked before upgrading. Historical tags remain intact for rollback.

## Matching Execution Package (`v0.5.0`)

```text
01b9852ebd2bfbc1a141443339c6d00ccfda1ec1293d650752c0903b59537a1b
```

- **Orinfer Release**: [`v0.5.0`](https://github.com/iMMIQ/orinfer/releases/tag/v0.5.0) (`af51da15eaadf82f818583cfaaff4e0824104fe2`)
- **Execution archive**: `orinfer-exec-deepseek-v41-flash-1017-w4a8-ascend910b-v0.5.0.tar.xz` (`sha256: 5f217265ae959df3efc8def1b03cc736abb66e385e2f3c71f1d2d97513f50bee`)
- **Weight shards**: `205` safetensors containers (`508.41 GiB` total, including 206 GiB host-resident Engram tables)

## Quantization & Physical Layout Architecture

- **Unrotated Native-Grid Activation-Calibrated Weights (`v0.4.6+`)**: SmoothQuant across all 40 layers (`q_norm`, `attn_norm`, TP8 `shared_experts`, W4A8-gated `ffn_norm`, per-expert SwiGLU), 262,144-token routing-weight-exact Act-Order Blocked Hessian-GPTQ (+ Gauss-Seidel `CD=1` on `L00, L02–L05, L07, L37–L38`) across 38 W4 routed-expert layers in Ascend Transposed-NZ, lossless INT8 on `L15`/`L39` and DSpark `mtp.0/1/2`, and BF16 KV-source projections on `L02/L08/L14/L20`.
- **EP8 Load-Balanced Expert Placement (`v0.5.0`)**: Lossless per-layer expert permutation across the 8 EP ranks (`layers-*.safetensors`, `layer-{15,39}-w8.safetensors`, `model-common.safetensors` router `ffn.gate.{weight,bias}`, and `vision.safetensors` `ffn.gate.bias_vl`).
- **Native INT8 `FRACTAL_NZ` W8 Banks (`v0.5.0`)**: `L15`/`L39` routed experts in standard `FRACTAL_NZ` (`[48, N/32, K/16, 16, 32]`) and DSpark `L40-L42` draft experts in transposed `FRACTAL_NZ` (`[16, K/32, N/16, 16, 32]`).

## Verified Results (8× Ascend 910B3 TP8, CANN 9.2)

| Metric | `v0.4.6` (`0a6c09f4...`) | **`v0.5.0` (`01b9852e...`)** | Delta |
| --- | ---: | ---: | ---: |
| Frozen 240s Mini-Weka (`c=16`, `seed=20261002`) | `130` reqs (`0` err) | **`250 / 249 / 250` reqs (`0` err)** | **+92.3%** (`+242.5%` vs. `v0.4.0` `73`) |
| Mini-Weka Warmup Wall Time | `99.44 s` | **`46.47 s`** (`46.57` / `46.67 s`) | **−53.3%** |
| Mini-Weka Committed Decode Tokens | `22,656` | **`41,728`** (`41,975` / `41,951`) | **+84.2%** |
| ACL Graph Hit Rate / Evictions | `99.5%` / `0` | **`99.2%` / `0`** (`3,693` hits, `0` prefix evictions) | Sustained stability |
| Held-out 1,556-pos NLL (`HCCL_DETERMINISTIC=strict`) | `mean KL = 0.01992` (−35.2% vs. rotated) | **`mean_nll = 1.675096`** (`ΔNLL = +0.003942`, `argmax = 94.67%`) | Preserved fidelity |
| Native Batch Prefill / Decode (`nll-prod-safe`) | — | **`19,086 tok/s`** (`B8` prefill) / **`18,404 tok/s`** (`tail2049` B1) / **`1,510 tok/s`** (`B8` decode) | M=6144 Cube + SP8 |

Full machine-readable metrics are recorded in [benchmarks/a2-v0.5.0-acceptance-20261202.json](benchmarks/a2-v0.5.0-acceptance-20261202.json) and [benchmarks/a2-norot-gptq-sq-20261126.json](benchmarks/a2-norot-gptq-sq-20261126.json).

## Usage

```bash
tar -xf orinfer-v0.5.0-linux-aarch64.tar.xz
bin/orinfer package install orinfer-exec-deepseek-v41-flash-1017-w4a8-ascend910b-v0.5.0.tar.xz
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
