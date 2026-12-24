---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
base_model_relation: quantized
library_name: vllm
pipeline_tag: text-generation
tags:
  - exl3
  - quantized
  - vllm
  - exllamav3
  - dgx-spark
  - gb10
  - local-ai
  - moe
---

> **Which pack should I use?** This earlier 2.0 bpw pack is superseded for new deployments by [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3) (2.78 bpw per-expert mixed-K, 58.61 tok/s C1 prose, 5,000 tok/s 64K cold prefill).
> Compare every verified 1x and 2x DGX Spark stack in the [DGX Spark Fit Explorer](https://huggingface.co/spaces/sfxnz/dgx-spark-fit-explorer) or browse [spark-recipes](https://github.com/sfxnz/spark-recipes).
> Benchmark your own cluster with [Sparkline](https://github.com/sfxnz/sparkline).

# DeepSeek-V4.1-Flash EXL3 2.0 bpw MCG

EXL3 pack of [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash). Routed experts are 2.0 bpw MCG. In the default revision they are re-encoded with tail-biting Viterbi plus a scale refit, and the lm_head is MXFP8. Other tensors keep the source dtypes. Engram tables stay on NVMe at serve time.

This pack exists so 2× NVIDIA DGX Spark (GB10) can serve the model at tensor-parallel 2. Native MXFP4/MXFP8 is about 511 GB and does not fit 2× Spark UMA.

## Download

```bash
hf download sfxnz/DeepSeek-V4.1-Flash-EXL3 --revision 2.0bpw-mcg-viterbi-lmhead-mxfp8
```

The two Engram shards are about 95 GiB each. Keep Hugging Face xet enabled. Do not set `HF_HUB_DISABLE_XET`. The recipe measured the Viterbi revision against `2.0bpw-mcg-lmhead-mxfp8` in an interleaved 2+2 boot comparison (round 35 P4). Teacher-forced NLL on 40 fixed passages was 0.139 vs 0.243 nats/token (−42%, 39 of 40 passages lower). GSM8K-100 read 97/97 vs 95/94, MMLU 4×57 206/204 vs 196/198, and tool-call exact args 88/88 vs 84/88. Decode ms per step is unchanged; speed moves only through speculative acceptance (prose_long +7.0%, L.A.I.L prose −2.4% in that comparison).

## Quick start (2× DGX Spark)

Clone the recipe, then follow its steps to download this revision and build the image on both nodes:

```bash
git clone https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark
```

Then run `./run.sh`, and `./stop.sh` when done.

## Results (2× DGX Spark, round 36, `2.0bpw-mcg-viterbi-lmhead-mxfp8`)

From the recipe README. `bench_decode.py` is streamed greedy, 200 completion tokens; the table pools 9 runs from each of two identical-config boots (`V-1` and `V-2`) at the current defaults (DSpark-3 with matched cudagraph captures, vision on, 8 GiB KV pool). `tools/measure_lail_prose.py` matches L.A.I.L streams prose (512 tokens, temperature 0.2): 42.58 tok/s (n=20).

| Phase | Concurrency | Decode tok/s (median per stream) | Aggregate tok/s | TTFT p50 |
|---|---|---:|---:|---:|
| prose | 1 | 50.41 | 50.39 | 0.23 s |
| prose | 2 | 41.57 | 81.02 | 0.25 s |
| structured | 1 | 84.20 | 84.18 | 0.21 s |
| structured | 2 | 78.17 | 156.29 | 0.23 s |
| lail_prose | 1 | 42.58 | 42.58 | 0.32 s |

## Pack

| Field | Value |
|---|---|
| Source | `deepseek-ai/DeepSeek-V4.1-Flash` commit `dba1be0a40aa45a94ad051997016db3960a90277` |
| Quant | EXL3 2.0 bpw, codebook MCG, `quant_method=exl3` |
| Revision `2.0bpw-mcg-viterbi-lmhead-mxfp8` (serve pin since round 36) | All 46,080 routed-expert tensors re-encoded from the MXFP4 source: exllamav3 1.5.1 tail-biting Viterbi + `refit_scales`, same 2.0 bpw MCG K=2 format and bytes, mean relative error 0.262 vs 0.378. `model-00043` (lm_head MXFP8) is the same as in `2.0bpw-mcg-lmhead-mxfp8` |
| Revision `2.0bpw-mcg-lmhead-mxfp8` (serve pin in rounds 33-35) | `2.0bpw-mcg` with only `model-00043` re-encoded (lm_head MXFP8, +5.9% L.A.I.L in round 33) |
| Revision `2.0bpw-mcg` | The original MCG pack; the lm_head MXFP8 path turns itself off on it |
| Shards | `model-00001-of-00048.safetensors` through `model-00048-of-00048.safetensors` |
| Size on disk | about 357 GB (333 GiB) |

Model weights are MIT from DeepSeek. `vllm-exl3` is AGPL-3.0. The recipe image clones it at build.

## Rebuild

The GitHub recipe documents `tools/quantize_experts_exl3.py --codebook mul1` and `tools/assemble_pack.sh`. That writes revision `2.0bpw-mul1`. Serve pins `2.0bpw-mcg-viterbi-lmhead-mxfp8`, built by the recipe's `tools/requant_full.py` (Viterbi re-encode of the routed experts on top of `2.0bpw-mcg-lmhead-mxfp8`). MUL1 + p2b `cb=2` lost prose decode (23.52 vs 27.98). A pack-only swap without `cb=2` also drops the fused path. Stay at K=2 and calibrate before raising bits.

## Links

- Recipe (GitHub): [sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark)
- All recipes: [sfxnz/spark-recipes](https://github.com/sfxnz/spark-recipes)
- Cluster telemetry: [sfxnz/sparkline](https://github.com/sfxnz/sparkline)
- Collection: [2× DGX Spark EXL3 Packs](https://huggingface.co/collections/sfxnz/2-dgx-spark-exl3-packs-6b266bba41fe0c498ab002dd)
- Other EXL3 packs: [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3) · [sfxnz/DeepSeek-V4.1-Flash-1017-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3) · [sfxnz/GLM-5.3-Flash-EXL3-4bpw](https://huggingface.co/sfxnz/GLM-5.3-Flash-EXL3-4bpw)
- X: [@sfxnz](https://x.com/sfxnz)
