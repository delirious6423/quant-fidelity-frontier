---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
tags:
  - exl3
  - quantized
  - vllm
  - dgx-spark
  - gb10
  - local-ai
  - moe
---

> **Which pack should I use?** This 1017 checkpoint is superseded for new deployments by [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3) (58.61 tok/s C1 prose, 5,000 tok/s 64K cold prefill on Round 48).
> Compare every verified 1x and 2x DGX Spark stack in the [DGX Spark Fit Explorer](https://huggingface.co/spaces/sfxnz/dgx-spark-fit-explorer) or browse [spark-recipes](https://github.com/sfxnz/spark-recipes).
> Benchmark your own cluster with [Sparkline](https://github.com/sfxnz/sparkline).

# DeepSeek-V4.1-Flash-1017 EXL3 2.7 bpw MCG (mixed K)

EXL3 pack of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017). Only the routed experts are re-encoded: EXL3 MCG trellis with an integer K in {2, 3, 4} per layer and projection group, exactly 2.70 bpw on average, encoded with real activation Hessians. K follows the measured sensitivity of the official 1017 model. The lm_head is MXFP8. The DSpark/MTP drafter experts and every other tensor keep the source dtypes. Engram tables stay on NVMe at serve time.

This pack exists so 2× NVIDIA DGX Spark (GB10) can serve the model at tensor-parallel 2. Native MXFP4/MXFP8 is about 510 GB and does not fit 2× Spark UMA.

## Download

```bash
hf download sfxnz/DeepSeek-V4.1-Flash-1017-EXL3 --revision 2.7bpw-mcg-hq
```

The two Engram shards are about 95 GiB each. Keep Hugging Face xet enabled. Do not set `HF_HUB_DISABLE_XET`.

## Quick start (2× DGX Spark)

The recipe builds the image, downloads this pack on both nodes, and starts TP=2 vLLM plus the DeepSeek API gateway:

```bash
git clone https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark
./run.sh
```

API: `http://<head>:8000/v1`. Stop both nodes with `./stop.sh`.

## Hardware requirements

- Two NVIDIA DGX Spark (GB10) nodes, tensor-parallel 2, linked over the direct ConnectX RoCE cable. Defaults: `HEAD_IP=10.100.8.1`, `WORKER_HOST=spark2`, `IFACE=enp1s0f1np1`, dual-rail RoCE `HCA=rocep1s0f1,roceP2p1s0f1`.
- Docker and `hf` (or `huggingface-cli`) on both nodes, and passwordless SSH from head to worker.
- About 450 GB free disk per node.
- Stock vLLM and ExLlamaV3 wheels do not load this model, and the earlier `canonical-e14` image cannot load mixed K. The recipe builds `dsv41-flash-exl3-sm121:e22-perf7` (layered on `e21-perf6` when present).

## Results (2× DGX Spark, `e22-perf7`)

Measured on `e22-perf7` (`2026-12-04`, `DROP_HOST_CACHES=1 SKIP_DOWNLOAD=1 AUDIT=strict WARMUP=1 ./run.sh`, steady 2,200 MHz host GPU clock lock; receipts in the recipe's `results/2026-12-03-1017-perf7/`):

| Metric | `e22-perf7` (current) | `e21-perf6` | `e20-perf5` |
|---|---|---|---|
| **C1 Prose Decode** (L.A.I.L 512 tok, t=0.2) | **41.2 tok/s** (`41.0-42.5`, `+0.8%`) | 40.9 tok/s (40.3-41.9) | 39.4-42.2 tok/s |
| **C1 Greedy** (`bench_decode.py` prose / structured) | **53.9 / 120.9 tok/s** (pk **59.3 / 124.2**, `+6.5% / +17.1%`) | 50.6 / 103.2 tok/s (52.3 / 57.0 ms/step) | 51.7 / 105.5 tok/s (52.1 / 55.7 ms/step) |
| **C4 Aggregate** (4 distinct streams, prose / structured) | **102.4 / 279.3 tok/s** (96.9 / 85.1 ms/step, `+0.5% / +1.9%`) | 101.9 / 274.2 tok/s (TTFT 233 ms) | 98.1-107.1 / 275.3-276.2 tok/s (TTFT 226 ms) |
| **Cold Prefill** (`pp_novel`, 4K / 16K / 64K) | **2,684 / 4,059 / 4,499-4,572 tok/s** (`+2.0% / +14.3% / +16.1%`) | 2,632 / 3,550 / 3,876-3,888 tok/s | 2,405 / 3,326 / 3,568-3,661 tok/s |
| **Short-Prompt Cold TTFT** (`max_tokens=1`, `:8000` words=2 / 6) | **91.0 / 118.1 ms** (min **89.1 ms**, `-12.2%`; 0 DSpark kernels) | 103.6 / 119.2 ms (15-26 tok) | 135.3 ms (27 tok) |
| **KV Cache Capacity** (500K window, batch 8192) | **3,038,615 tokens** (`8.0 GiB` lossless FP8, `6.08×`, `+33.3%`; 4x256K soak PASS, 0 B `spark2` swap) | 2,278,965 tokens (`6.0 GiB`, `4.56×`; soak 304.1 s) | 2,278,965 tokens (`6.0 GiB`, `4.56×`; soak 338.5 s) |
| **Cold Startup** (`DROP_HOST_CACHES=1`, `WARMUP=1`) | **66.0 s** ready / **82.3 s** total @ 8 GiB (**60.8 s / 73.6 s** @ 6 GiB, `-24.5%`; co-load **18.87 GB/s = 99.3% SOL**) | 80.5 s ready / 87.2 s idle | 91.3 s ready / 96.7 s idle |
| **Quality & Hardware Audit** (`--full` + `--api` + sanitizer + soak) | **PASS** (14/14 full, 8/8 API, NLL `0.14583`, GSM8K `98%`, think `97.5%`, MMLU `92.54%` [211/228], tools `100%`, needle `9/9`, vision `Red`, `served_kl 0.0260`, `0/0` sanitizer errors, `1.024M`-tok soak PASS) | PASS (14/14 full, 8/8 API, NLL `0.144616`, GSM8K `97%`, MMLU `90.8%`, needle `9/9`) | PASS (NLL `0.144748`, GSM8K `98%`, MMLU `92.1%`, needle `9/9`) |

<details>
<summary>Earlier results: perf2 defaults (2026-10-20) and release defaults (2026-10-18)</summary>

Measured on 2× DGX Spark at the recipe's perf2 defaults (four sessions at a 500,000-token window, KV pool 3.875 GiB = 1,471,832 tokens with packed KV groups, DSpark verify k=5 at 1-2 sessions and k=3 at 3-4 with adaptive verify), boot FINAL, 2026-10-20, a plain `./run.sh` from the recipe's perf2 tip. The right column is the 2026-10-18 release defaults (DSpark k=3, `MAX_NUM_SEQS=2`, 1,048,576-token window), boot D1, kept as history. Evidence: the recipe's `results/2026-10-19-1017-perf2/FINAL/` and `results/2026-10-18-1017/`.

| Cell | perf2 defaults (FINAL) | release defaults (D1, history) |
|---|---|---|
| L.A.I.L prose c=1 (512 tokens, t=0.2) | 40.5 tok/s | 39.6 tok/s |
| Greedy prose c=1 / structured c=1 (200 tokens, `ignore_eos`; the prose prompt stops naturally at 83) | 51.3 / 103.6 tok/s | 49.6 / 77.0 tok/s |
| c=2 aggregate, prose / structured | 74.6 / 183.4 tok/s | 75.8 / 140.3 tok/s |
| c=4 aggregate, four distinct prompts, prose / structured | 96.4 / 201.1 tok/s | - |
| Prefill, novel text, 4k / 16k / 64k | 1,830 / 2,236 / 2,932 tok/s | 795 / 755 / 733 tok/s |
| Teacher-forced NLL, 40 passages | 0.1458 nats/token | 0.1445 nats/token |
| GSM8K-100 thinking off / GSM8K-40 thinking on | 98/100 / 38/40 | 97/100 / 39/40 |
| MMLU 4×57 | 211/228 (92.5%) | 208/228 (91.2%) |
| Tool calls | 22/22 exact args, 8/8 no-call | 22/22 exact args, 8/8 no-call |
| Needle 8k / 32k / 128k × 3 depths | 9/9 | 9/9 |
| Long needles, 3 depths each | 256k 3/3, 500k 3/3 | 256k 3/3, 1M 3/3 |
| Served KL vs native unquantized 1017 (72 rows, 92,818 tokens) | 0.0253 nats/token, ΔNLL +0.58%, top-1 95.2% (encyclopedic worst: 0.112, 87.5%) | 0.025 nats/token, ΔNLL +0.63%, top-1 95.3% (encyclopedic worst: 0.114, 88.1%) |
| Soak | 4 sessions of ~447K tokens resident, 0 preemptions, KV usage peak 0.876 | 60-minute c=2 mixed checked traffic: 4,296 requests, 0 errors, 4,295 correct |

GSM8K-40 with thinking on scored 38/40 against the baseline's 39/40: inside the quality gate's Wilson bound, one problem below the baseline.

The recipe's README has the full table, the memory notes and the quality baseline.

</details>

## Pack

| Field | Value |
|---|---|
| Source | `deepseek-ai/DeepSeek-V4.1-Flash-1017` commit `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Revision | `2.7bpw-mcg-hq` |
| Quant | `quant_method=exl3`, codebook MCG. Routed experts (40 layers × 384, source MXFP4) at 2.70 bpw, K per layer and group in `quantization_config.expert_bits` = `{"<layer>": [K_gu, K_d]}` (GU = w1+w3, D = w2; layer bpw = (2·K_gu + K_d)/3) |
| Allocation | Layers 0-6 2/2; 7-9 2/3; 10 3/3; 11 2/3; 12 3/3; 13 2/3; 14-15 3/3; 16 2/3; 17-18 3/3; 19 3/4; 20-33 3/3; 34 2/3; 35 3/3; 36 2/3; 37-39 3/3 |
| Encoder | ExLlamaV3 1.5.1 tail-biting Viterbi + scale refit with real activation Hessians (`dsv41-hessian-v1`) |
| Non-routed | Dense, attention, shared-expert and indexer weights: source MXFP8. lm_head: MXFP8 (source shard 43 converted). Embeddings and vision: source BF16. DSpark/MTP drafter experts: source MXFP4, never quantized. Engram tables: source FP8 (shards 47-48) |
| Shards | `model-00001-of-00048.safetensors` through `model-00048-of-00048.safetensors`, plus sidecars |
| Size on disk | 405.1 GB (377.2 GiB) |
| Model memory | 97.73 GiB per TP=2 rank |

Model weights are MIT from DeepSeek. `vllm-exl3` is AGPL-3.0. The recipe image clones it at build.

## How it was made

The allocation comes from a native (unquantized) layer-streaming harness of the official 1017 model, in lockstep with the official `model.py` (NLL 0.64707 vs 0.64705). Per projection group it measured the KL from injected noise on a held-out panel of 8 domains (including images, tools, code, math and multilingual), with the noise calibrated to the real per-K error of real-Hessian encodes. An exact dynamic program chose K under the 2.70 bpw budget from an ensemble of 6 estimators (regret ≤ 2.6%; ≤ 4.6% under ±14% calibration jitter); two panels agree (Spearman 0.94).

Validated with every group perturbed at once (2 seeds), KL_eq was 0.050 / 0.049 for this allocation, 0.066 / 0.061 for a code-optimised one, 0.088 / 0.087 for uniform 3/2 (2.67 bpw) and 0.137 / 0.135 for uniform 2/2 (2.0 bpw).

The Hessians were captured from the native 1017 stream on 410,542 calibration tokens (218 sequences of chat, code, math, tools, multilingual and images, disjoint from the panel): per expert, routed-weight-weighted over that expert's tokens and mixed with an all-token prior for cold experts. The encode took 13.9 h and 14.3 h on two Sparks in parallel. All 41 per-unit gates passed with no fallback. Mean relative weight error is 0.32-0.34 at K=2, 0.160-0.172 at K=3 and 0.087 at K=4 (down projection); the lm_head MXFP8 relative error is 0.027.

The recipe ships the tools to rebuild it: `tools/calib/` (Hessian capture and sensitivity allocation) and `tools/build_pack_1017.py` (`plan`, `run --alloc --hessian-mode real`, `assemble`), driven per node by `tools/phase_c.py`.

## Links

- Recipe (GitHub): [sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark)
- All recipes: [sfxnz/spark-recipes](https://github.com/sfxnz/spark-recipes)
- Cluster telemetry: [sfxnz/sparkline](https://github.com/sfxnz/sparkline)
- Collection: [2× DGX Spark EXL3 Packs](https://huggingface.co/collections/sfxnz/2-dgx-spark-exl3-packs-6b266bba41fe0c498ab002dd)
- Other EXL3 packs: [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3) · [sfxnz/GLM-5.3-Flash-EXL3-4bpw](https://huggingface.co/sfxnz/GLM-5.3-Flash-EXL3-4bpw) · [sfxnz/DeepSeek-V4.1-Flash-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-EXL3)
- X: [@sfxnz](https://x.com/sfxnz)
