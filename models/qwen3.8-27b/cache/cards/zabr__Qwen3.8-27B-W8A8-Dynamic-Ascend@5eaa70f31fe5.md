---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
language:
  - en
  - zh
pipeline_tag: image-text-to-text
library_name: vllm
tags:
  - ascend
  - huawei-ascend
  - npu
  - cann
  - modelslim
  - w8a8
  - quantization
  - qwen3.8
  - vllm-ascend
  - sglang
  - gated-deltanet
---

# Qwen3.8-27B-W8A8-Dynamic-Ascend

![1x Ascend 910C Decode](https://img.shields.io/badge/1x%20Ascend%20910C-3.05x%20vs%20BF16--Eager%20(1.60x%20Same--Graph)-A94E28?style=flat-square)
![64K Zero OOM](https://img.shields.io/badge/Single--Card%2064K-25.0%20tok%2Fs%20Zero%20OOM-17171A?style=flat-square)
![Size Saved](https://img.shields.io/badge/Weights-51.75%20%E2%86%92%2030.51%20GiB-17171A?style=flat-square)
![Zero Hooks](https://img.shields.io/badge/ModelSlim%20AscendV1-Zero%20Hooks%20%C2%B7%2021%2F21%20SHA--256-4A4845?style=flat-square)

![Qwen3.8-27B 1x Ascend 910C Benchmark Scorecard](./assets/hero_qwen38_27b_16x9.png)

| Drop-In 1× Ascend 910C (`64GB`, CANN `9.0.0`) | BF16 Baseline | **This Release (`W8A8_DYNAMIC`)** | Verified Gain & Measurement Scope |
| --- | ---: | ---: | --- |
| **Single-Card Decode (`B=1`)** | `9.3 tok/s` (`Eager`*) | **`28.4` med / `29.1` peak** (`NPUGraph`) | **`3.05–3.13×`** combined (`NPUGraph` + `INT8` vs BF16-Eager); strict same-graph `ACLGraph`: **`19.22 → 30.8` (`1.60×`)** |
| **2K Prefill (`0` Cache Hit)** | `3.79 s` (`Eager`) | **`1.60 s`** (`Eager`) | **`2.37×`** strict apples-to-apples (both `Eager`, `0` prefix cache) |
| **Weights & Single-Card `64K` / `B=32`** | `51.75 GiB` (OOM @ `64K`) | **`30.51 GiB`** (`25.0` @ `64K` · `159.2` @ `B=32`†) | **`1.696×` smaller (`-21.24 GiB`), 0 OOM** |
| **Unique PPL (`N=2048`) & 12-Prompt Greedy** | `6.1695` (`12/12`) | **`6.4646`** (`Δ+0.2951`, **`11/12`**‡) | Full 27L vision + built-in `MTP` intact (`21/21 SHA-256`) |

```bash
vllm serve zabr/Qwen3.8-27B-W8A8-Dynamic-Ascend --quantization ascend --trust-remote-code --tensor-parallel-size 1 --max-model-len 65536 --gpu-memory-utilization 0.88
```

> **Transparent Benchmark Disclosures (Raw `.server.log` Verified)**:
> - **\*Decode Graph Mode**: On 1× 64GB 910C, stock BF16 weights (`51.75 GiB`) leave only `4.34 GiB` free after KV pool allocation, so BF16 (`9.3 tok/s`) ran **Eager** (`npu graph: False`, decode graph disabled, `--max-running-requests 2`, `38/38` batches). Freeing `21.24 GiB` via `W8A8` unlocks **`npu graph: True`** (`69/69` batches) at **`28.4` median / `29.1` peak `tok/s`** (`3.05–3.13×` combined `NPUGraph + INT8` gain). For a strict apples-to-apples same-graph comparison (both under `ACLGraph` in our standalone dual-die runtime), `BF16 → W8A8` speeds up **`19.22 → 30.8 tok/s` (`1.60×`)**.
> - **†`B=32` Concurrency Cap**: Under the single-card `B=32` sweep, the Mamba/GDN state cache caps active running requests at **`15` active + `17` queued**; end-to-end measured throughput across all 32 requests is **`159.2 tok/s`**.
> - **‡`11/12` Gate-2b Preview Note**: `11/12` bilingual greedy prompts passed outright. On the single flagged prompt (`en_systems_design`), ASCII architecture box borders (`____`) inside a code block tripped the automated 4-gram repetition heuristic; **note that only the first 160-character output preview was saved in the test log (full 128-token output was not persisted)**.

---

## Mirrors, Collections & Technical Exchange

- **ModelScope (China high-speed mirror)**: [zabr1314/Qwen3.8-27B-W8A8-Dynamic-Ascend](https://modelscope.cn/models/zabr1314/Qwen3.8-27B-W8A8-Dynamic-Ascend)
- **Ascend W8A8 Collection**: [Single-Card Ascend 910B/910C Drop-In W8A8](https://huggingface.co/collections/zabr/single-card-ascend-910b-910c-drop-in-w8a8-6b37770ad617dd42fee292dd)
- **Companion Ascend Releases**: [zabr/Qwen3.5-9B-W8A8-Dynamic-Ascend](https://huggingface.co/zabr/Qwen3.5-9B-W8A8-Dynamic-Ascend) · [zabr/Matrix-Game-4.0-W8A8-Ascend](https://huggingface.co/zabr/Matrix-Game-4.0-W8A8-Ascend) · [zabr/SenseNova-Loop-9B-W8A8-Dynamic-Ascend](https://huggingface.co/zabr/SenseNova-Loop-9B-W8A8-Dynamic-Ascend) · [`PolarNPU-Ascend-910C-Benchmarks`](https://huggingface.co/datasets/zabr/PolarNPU-Ascend-910C-Benchmarks) · [`PolarNPU-Ascend`](https://github.com/zabr1314/PolarNPU-Ascend) · [`npu-truth`](https://github.com/zabr1314/npu-truth)
- **Author & Technical Contact**: Yulin Hong (`zabr1314`) — [GitHub](https://github.com/zabr1314) · [X (`@Gprofessor516`)](https://x.com/Gprofessor516) · [ModelScope](https://modelscope.cn/profile/zabr1314) · Ascend 910B/910C deployment, quantization recipes, or technical exchange: `yulin@yuyuanaigc.com`

---

## SGLang NPU & Integrity Verification (`21/21` `SHA256SUMS.txt`)

```bash
huggingface-cli download zabr/Qwen3.8-27B-W8A8-Dynamic-Ascend --local-dir ./Qwen3.8-27B-W8A8-Dynamic-Ascend
cd ./Qwen3.8-27B-W8A8-Dynamic-Ascend && sha256sum -c SHA256SUMS.txt

python3 -m sglang.launch_server --model-path ./Qwen3.8-27B-W8A8-Dynamic-Ascend \
  --quantization modelslim --device npu --trust-remote-code --tp-size 1 --context-length 65536 --mem-fraction-static 0.88
```

---

## Layer-Wise Selective Protection (`352` Quantized / `1,199` Original Tensors)

`Qwen/Qwen3.8-27B` uses **64 layers = 48 Gated DeltaNet (`3:1 GQA`) + 16 Full Attention** plus 27 vision layers and built-in `mtp.*`. Blind all-linear INT8 triggers a `19×` activation outlier spike after `final_norm` (EOS collapse) and GDN recurrent drift. This zero-offset `AscendV1` export protects every sensitive layer while honoring packed-group uniformity (`qkv_proj`, `gate_up_proj`, `in_proj_qkvz`, `in_proj_ba`):

| Module Group | Count | Precision | Rationale |
| --- | ---: | --- | --- |
| `mlp.{gate,up,down}_proj` | `192` | **`W8A8_DYNAMIC`** | Dominant footprint (`31.87 → 15.94 GiB`), routed to Ascend INT8 Cube |
| `self_attn.{q,k,v,o}_proj` | `64` | **`W8A8_DYNAMIC`** | Full-attention projections with dynamic per-token INT8 activations |
| `linear_attn.{in_proj_qkv,in_proj_z}` | `96` | **`W8A8_DYNAMIC`** | Compresses GDN inputs (`7.50 → 3.75 GiB`), uniform `in_proj_qkvz` |
| `linear_attn.{in_proj_a,in_proj_b,out_proj}` | `144` | **`FLOAT` (BF16)** | Guards decay-gate stability and long-context recurrent hidden state |
| `lm_head` / `embed_tokens` / RMSNorm | All | **`FLOAT` (BF16)** | Eliminates `final_norm` `19×` outlier EOS collapse |
| `model.visual.*` (`27L`) & `mtp.*` (`1L`) | All | **`FLOAT` (BF16)** | 100% preserves multimodal vision understanding & built-in `MTP (K=3)` |

---

## Companion Dual-Die 910C Silicon Headroom (Standalone Text-Only `ACLGraph` Runtime)

On a single dual-die Ascend 910C (`121.76 GiB` HBM, text-only `26.27 GiB` weights), replacing 128-AllReduce `TP=2` with zero-HCCL `DP=2` further demonstrates the hardware ceiling of `Qwen3.8-27B` `W8A8` vs the `vllm-project/vllm-ascend#23260` 2-die `BF16 TP=2` baseline:
- **Strict Same-Graph Single-Die AR (`ACLGraph` ON for both)**: `BF16` `19.22 tok/s` → `W8A8` **`30.8 tok/s` (`1.60×`)**.
- **Single-Die Speculative**: Built-in `MTP (K=3)` avg `76.4` / peak **`88.8 tok/s`**; official `DFlash2 (K=8)` avg `78.3` / peak **`104.1 tok/s`** (`code_python 98.2`, `256/256` exact).
- **Zero-HCCL Dual-Die `DP=2`**: `B=8: 219.9` (`2.95×`), `B=32: 759.9` (`2.66×`), `B=128: 1,891.2`, **`B=256: 2,642.3 tok/s`** (`1,326.4 tok/s/die`, `24.8 GiB` spare).
- **`W4A16` vs `W8A8` Serving Crossover**: Above `B_loc = 16`, CANN `9.0.0` `W4A16` hits an AIV dequant cliff (`TPOT 56.0 → 122.4 ms`), while **`W8A8` rides native `752 INT8 TOPS` Cube all the way to `B=256`**.

## License
Apache-2.0 (matching upstream [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)). Technical exchange: `yulin@yuyuanaigc.com`.
