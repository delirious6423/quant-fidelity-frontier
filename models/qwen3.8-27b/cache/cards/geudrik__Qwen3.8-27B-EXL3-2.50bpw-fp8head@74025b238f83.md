---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
library_name: vllm
pipeline_tag: text-generation
tags:
- qwen3.5
- qwen3.8
- exl3
- fp8
- vllm
- speculative-decoding
- mtp
- blackwell
- sm120
- 2-bit
- exl3_dense
---

# Qwen3.8-27B-EXL3-2.50bpw-fp8head

`Qwen3.8-27B-EXL3-2.50bpw-fp8head` converts [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`) directly from `BF16` weights to an untied integer and half-integer (`mul1`, `min_k = 2.0`) `2.5000 bpw` EXL3 trunk (`400 / 400` trunk matrices matching [`recipe_2.50bpw.yaml`](recipe_2.50bpw.yaml)), paired with a per-row `float8_e4m3fn` `lm_head`, symmetric 4-bit group-64 (`q4_g64_sym`) token embeddings, 4-bit vision weights, and all 48 Gated DeltaNet `A_log` tensors stored on disk as exact `F32` (`9.58 GiB` total `.safetensors` on disk, `9.37 GiB` language and MTP weights in VRAM). Qualified across all six gates in `vLLM` via the bundled Apache-2.0 `vllm-exl3-dense` (`v0.3.4`) plugin (`13.69 GiB` active GPU memory inside a `16.0 GiB` VRAM cap at `26,788` context tokens, `112.33 tok/s` pure decode throughput with `MTP=k3`), it reaches `0.18631` exact full-vocabulary mean KL across the 60,433-token 6-stratum `dev_oracle_v2` suite (`42.2%` lower than `NariQ 2.5bpw` at `0.32254`, `38.9%` lower than `SCP_2.20bpw` at `0.30500`, and `5.2%` lower than `NariQ 3.0bpw` at `0.19662`) and `0.17964` live `vLLM` `short4` strict lower-bound KL.

Higher-bitrate `3.00 bpw` companion (`0.12220` `dev_oracle_v2` KL, `0.12297` live `vLLM` `short4` strict lower-bound KL vs `0.15108` on 4-bit `QUASAR-NVFP4`) is published at [`geudrik/Qwen3.8-27B-EXL3-3.00bpw-fp8head`](https://huggingface.co/geudrik/Qwen3.8-27B-EXL3-3.00bpw-fp8head).

## Sub-3 bpw (`2.0` to `2.5 bpw`) evaluation scoreboard

All checkpoints below were evaluated against the `Qwen/Qwen3.8-27B` teacher (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, with `A_log` promoted losslessly from upstream `BF16` to `F32`) across `60,433` tokens spanning six strata (`s0_code_tools`, `s1_math_physics`, `s2_rare_facts_cjk`, `s3_long_ctx` to `128k`, `s4_multimodal`, and `s5_control_tokens`) plus `131,072`-token Gated DeltaNet recurrent state relative Frobenius drift.

| Checkpoint | Trunk Rate | Head / Embed | Disk / Text Footprint | All-6 KL | Text-5 KL | `s0` Code/Tools | `s3` 128k Ctx | 128k GDN Drift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [`Qwen3.8-27B-EXL3-3.00bpw-fp8head`](https://huggingface.co/geudrik/Qwen3.8-27B-EXL3-3.00bpw-fp8head) (v2) | `3.00 bpw` | `FP8 / q4` | `10.60 GiB` LM+MTP (`10.99` disk) | `0.12220` | `0.12344` | `0.19411` | `0.08895` | `0.1567` |
| **This model (`2.50bpw-fp8head` v2)** | **`2.50 bpw`** | **`FP8 e4m3fn` / `q4`** | **`9.37 GiB` LM+MTP (`9.58` disk)** | **`0.18631`** | **`0.18794`** | **`0.27407`** | **`0.15342`** | **`0.2117`** |
| `NariQ 3.0bpw` (`GGUF` trellis) | `3.00 bpw` | `GGUF / GGUF` | `9.43 GiB` text-only | `0.19662` | `0.20097` | `0.25639` | `0.14691` | `0.2133` |
| `2.50bpw` `4-bit` EXL3 head control (Wave 2) | `2.50 bpw` | `EXL3 4b / q4` | `8.78 GiB` LM+MTP | `0.20698` | `0.20867` | `0.30430` | `0.18811` | `0.2149` |
| `2.50bpw-fp8head` Wave 2 PTQ baseline | `2.50 bpw` | `FP8 / q4` | `9.37 GiB` LM+MTP | `0.20811` | `0.21010` | `0.30858` | `0.18932` | `0.2141` |
| Strict `<= NariQ 2.5b` byte-locked control | `2.36 bpw` | `EXL3 3b / q4` | `7.813 GiB` text-only (`< 7.863`) | `0.22684` | `0.22823` | `0.32707` | `0.18755` | `0.2557` |
| `2.50bpw-fp8head` with `YAQA` 1-sided `-h1` | `2.50 bpw` | `FP8 / q4` | `9.37 GiB` LM+MTP | `0.25430` | `0.25873` | `0.36942` | `0.21218` | `0.2424` |
| `2.50bpw-fp8head` + `2k`-window Arm 2A (with trained norms, rejected) | `2.50 bpw` | `FP8 / q4` | `9.37 GiB` LM+MTP | `0.25944` | `0.26166` | `0.25376` | `0.25252` | `0.2559` |
| `2.38bpw` with `YAQA` 1-sided `-h1` | `2.38 bpw` | `EXL3 3b / q4` | `7.86 GiB` text | `0.26755` | `0.26757` | `0.38201` | `0.22915` | `0.2706` |
| `Upstream SCP_2.20bpw` | `2.20 bpw` | `EXL3 / q4` | `7.54 GiB` text | `0.30500` | `0.30650` | `0.41200` | `0.24900` | `0.2840` |
| `NariQ 2.5bpw` (`GGUF` trellis) | `2.50 bpw` | `GGUF / GGUF` | `7.863 GiB` text-only | `0.32254` | `0.32538` | `0.39230` | `0.31093` | `0.2999` |
| `Upstream SCP_2.00bpw` | `2.00 bpw` | `EXL3 6b / q4` | `6.80 GiB` text | `0.36616` | `0.36679` | `0.48912` | `0.29510` | `0.3210` |

### Why hardware `FP8` `lm_head` was retained over 4-bit and 8-bit EXL3

On `Qwen3.8-27B`'s `[248320, 5120]` output classifier, we benchmarked 4-bit EXL3, per-row `float8_e4m3fn` (`FP32` row scale), and 8-bit EXL3 on NVIDIA Blackwell `SM120`:

| `lm_head` format | Weight size | Probe $\Delta\text{KL}$ vs `BF16` | Decode latency (`M=1`, `M=4`) | Prefill chunk latency (`M=256`) | Tradeoff |
| --- | --- | --- | --- | --- | --- |
| `4-bit EXL3` (`mul1`) | `0.593 GiB` | `~0.002` nats (mean) | `0.24 ms` | `0.91 ms` | Fastest at `M=1..4` and `0.59 GiB` smaller, but applies 4-bit trellis compression across `248,320` vocabulary rows including rare tool, CJK, and identifier tokens |
| **`FP8 e4m3fn` (`vllm_cutlass_kw`)** | **`1.185 GiB`** | **`0.00077` nats** | **`0.86 ms`** | **`1.43 ms`** | **Direct per-row `FP8` TensorCore GEMM without Hadamard or trellis decode (`3.35x` faster than 8-bit EXL3 at `M=256`), exact per-row dynamic range, and still fits inside `13.69 GiB` at `26.8k` context** |
| `8-bit EXL3` (`mul1`) | `1.185 GiB` | `0.00015` nats | `0.86 ms` | `4.79 ms` | Same `1.185 GiB` footprint and `M=1..4` latency as `FP8`, but `3.35x` slower on `M=256` prefill chunks |

Because `2.50bpw-fp8head` already runs at `13.69 GiB` active GPU memory (`2.31 GiB` below `16.0 GiB`) at `26,788` context tokens, keeping hardware `FP8` (`float8_e4m3fn`) on `lm_head` avoids 4-bit tail-token risk across `248,320` vocabulary items while preserving `112.33 tok/s` pure decode speed and accelerating `M=256` prefill `3.35x` over 8-bit EXL3. `vllm-exl3-dense v0.3.4` deduplicates the `1.185 GiB` `FP8` `ParallelLMHead` across the base model and `Qwen3_5MTP` (saving `1.185 GiB`), compresses `embed_tokens` from `2.368 GiB` (`BF16`) to `0.629 GiB` (`q4_g64_sym`, saving `1.739 GiB`), and deduplicates `q4_g64_sym` across `Qwen3_5MTP` (saving an additional `0.629 GiB`).

## Observations on lowering KL in the sub-3 bpw (`2.0` to `2.5 bpw`) regime

Getting sub-3 bpw KL on `Qwen3.8-27B` down from the `0.305` to `0.323` baseline band to `0.18631` (`2.50 bpw`) and `0.22684` (`7.813 GiB` text-only, `50 MiB` smaller than `NariQ 2.5bpw`) came down to four empirical mechanisms across calibration, Hessian estimation, bit allocation, and post-PTQ scale optimization:

1. **Unpadded `16k` calibration trajectories, clean IEEE FP32 Hessian accumulation, and exact `F32` `A_log` drive the largest sub-3 bpw gain.** `Qwen3.8-27B` interleaves 48 Gated DeltaNet recurrent blocks with 16 full-attention blocks. When activation Hessians are captured solely on `2,048`-token slices, Gated DeltaNet states never reach their long-context steady-state covariance, and allowing TF32 cuBLAS overrides during `convert.py` adds unnecessary rounding noise at `2.0` to `2.5 bpw`. Converting directly from `BF16` weights with `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` unset (lowering `2.50 bpw` KL by an extra `10.5%`, from `0.20811` in Wave 2 to `0.18631` in v2) on `720,896` unpadded tokens (`288 x 2,048` code, math, tool-use, and multilingual rows plus `8 x 16,384` long-context rows gated by an explicit `lengths` tensor) cut `128k` `s3_long_ctx` KL to `0.15342` versus `0.31093` on `NariQ 2.5bpw` (`-50.7%`) and lowered overall 6-stratum KL below `NariQ 3.0bpw` (`0.18631` vs `0.19662`).
2. **Online sequential 1-sided LDLQ (`v1.6.8 --scaled_hessian`) outperformed offline `YAQA` 1-sided and 2-sided Kronecker `ldlq_2hess`.** Testing both upstream `exllamav3` `YAQA` modes (`util/yaqa_hessians.py` with `-hess --out_scales yaqa`, with and without `-h1`) showed standard `v1.6.8` `--scaled_hessian` outperformed 1-sided diagonal `YAQA` at both `3.00 bpw` (`0.12574` vs `0.13471` KL) and `2.50 bpw` (`0.20811` vs `0.25430` KL), and outperformed 2-sided Kronecker `ldlq_2hess` (`0.16289` KL at `3.00 bpw`). Online `convert.py` updates each layer's input Hessian on the quantized residual stream from preceding layers rather than clean teacher activations, whereas offline backward Hessians across Gated DeltaNet gated projections (`in_proj_qkv` and `in_proj_z`) over-attenuated output scales (`g_sc` dropping to `0.48` to `0.63`) and increased `128k` state drift (`0.2424` vs `0.2141`).
3. **Contiguous-block interaction, untied `0.5 bpw` `mul1` allocation (`min_k = 2.0`), hardware `FP8` `lm_head`, and `FP16` GDN cache shape the `16 GiB` Pareto point.** Quantizing a contiguous 8-layer hybrid block (`L24..31`, `50` linear matrices) simultaneously across uniform rates `K in {1.5, 2.0, 2.5, 3.0}` showed cumulative block $\Delta\text{KL}$ is `0.416x` to `0.445x` the single-layer additive sum (`0.1925` vs `0.4322` at `K=2.5`, `0.2987` vs `0.6719` at `K=2.0`). Scaling that slope to 64 layers (`~0.51` nats/GiB around `2.25 bpw`) confirmed trunk bits return over `20x` more KL reduction per byte than `lm_head` above `3` bits (`0.021` nats/GiB). Solving an untied `0.5 bpw` `mul1` recipe at `2.5000 bpw` with `min_k = 2.0` (`sc_optimize.py -b 2.50 -ks 0.5 -mink 2.0 -all 2.2 -tie ""`) keeps all 400 trunk matrices off the `1.5 bpw` cliff (`28.5%` at `2.0 bpw`, `46.0%` at `2.5 bpw`, `23.7%` at `3.0 bpw`, with `v_proj` averaging `4.47 bpw` and `k_proj` `3.75 bpw`). At serving time, casting all 48 Gated DeltaNet recurrent states in place to `IEEE FP16` across `4,992` steps (`3.93B` state elements) up to `131,072` tokens gave `0.18735` `s3_long_ctx` KL and `0.21450` `128k` Frobenius drift versus `0.18932` KL and `0.21413` drift in `FP32` (`+0.00038` drift), and live `vLLM` at `60,859` prompt tokens produced `210 / 210` identical greedy tokens between `--mamba-ssm-cache-dtype float16` and `float32` (`0.01315` nats mean top-1 $|\Delta\log p|$) while expanding per-stream KV capacity by `26%`.
4. **Frozen-trellis `suh`/`svh` + centered RMSNorm distillation lowers `2k` code KL (`0.3086` to `0.2538`), but requires `16k+` stateful windows to preserve `128k` GDN stability.** We tested post-PTQ fine-tuning restricted to the 400 trunk `suh`/`svh` post-Hadamard scale vectors (via `FP16` straight-through estimator) and `161` centered RMSNorm weights against precomputed top-1024 `BF16` teacher logprobs over `1.57M` tokens (`3` epochs of `256 x 2,048` sequences), verifying by SHA-256 that all `864` recurrent-decay, `conv1d`, `trellis`, embedding, and `lm_head` tensors remained bit-identical. On the Wave 2 `2.50 bpw` checkpoint (`0.20811` all-6 KL), that polish reduced held-out `2k` calibration KL from `0.4252` to `0.3038` and cut `dev_oracle_v2` `s0_code_tools` KL by `17.8%` (`0.30858` to `0.25376`). Evaluating with all `161` trained centered RMSNorms and `F32` `A_log` loaded showed optimizing projection scales solely on `2,048`-token windows perturbed cumulative Gated DeltaNet state norms over `131,072` steps (`128k` drift rising from `0.21413` to `0.25588` and `s3_long_ctx` KL rising from `0.18932` to `0.25252`, moving overall 6-stratum KL to `0.25944`, versus `0.25823` without the trained norms). Our fail-closed `dev_oracle_v2` + `128k` drift gate automatically rejected that polished candidate, and our clean v2 PTQ conversion reached `0.18631` KL without post-PTQ scale tuning.

## Unedited `v0.3.4` six-check qualification summary (`SM120`)

All six checks in [`qualification_summary.json`](qualification_summary.json) ran in a single fail-closed pass on NVIDIA RTX PRO 6000 Blackwell (`SM120`, container `ghcr.io/local-inference-lab/vllm:karmic-kraken-beta-20261020`, `vLLM v0.1.dev21836+g6d66eed35`):

- **Plugin positive and negative unit gates (`Check 1`):** `PASS` (`v0.3.4` content-bound `weights_content_sha256` verification, split-brain `config.json` vs `quantization_config.json` rejection, `q4_g64_sym` `1e-6` scale-floor finite packing, full-tensor SHA-256 deduplication, and 4-state `implemented` / `qualified` / `selected` / `observed-used` transitions).
- **On-disk `F32` `A_log`, modified-input CUDA-graph replay, and 64-layer kernel null (`Check 2`):** `PASS` (`48 / 48` `*.A_log` Safetensors headers verified `F32`, `max_cg_modified_input_diff = 0.0` at `M=1` and `M=4`, `0` width-1 `pad3` vs width-4 flips across `4,096` tokens, and `mean_K_m1_pad3_vs_fp16 = 0.002261 <= 0.004843`).
- **Exact full-vocabulary `dev_oracle_v2` (`Check 3`):** `PASS` (`0.18631` all-6 mean KL, `0.18794` text-5 mean KL, `6.410%` high-margin flip rate, and `0.21166` `128k` Gated DeltaNet state drift).
- **Live `vLLM` `short4` `TOP_M=128` strict lower-bound KLD (`Check 4`):** `PASS` (`0.17964` nats with exact served `FP8` KV and `FP16` Mamba cache flags, `6.281%` high-margin flips; Check 4 uses a truncated `TOP_M=128` lower bound in `vLLM`, while Check 3 provides exact full-vocabulary KLD).
- **Speculative `MTP=k3` vs `MTP=off` greedy parity (`Check 5`):** `PASS` (`30 / 32` bit-exact greedy rollouts, `2 / 32` strict near-tie equivalents with `<= 0.5`-nat margins and identical unordered top-2 sets, `0` failures, `32 / 32` functional oracle passes in both arms, and `1,821 / 1,824` exact + `3` near-tie teacher-forced `MTP=k3` tokens with `0` unexplained divergences).
- **Simulated `16.0 GiB` consumer-card stress and teardown (`Check 6`):** `PASS` (capped on `SM120` via `gpu_memory_utilization` + `2.05 GiB` `kv_cache_memory_bytes` at `max_model_len = 32768`; `13.689 GiB` active GPU VRAM leaving `2.31 GiB` headroom below `16.0 GiB`, `4.717 s` cold `22,788`-token prefill TTFT, `112.33 tok/s` pure `4,000`-token decode throughput, `99.21 tok/s` end-to-end throughput, needle recalled, clean exit `0`, and `route_state = "observed-used"`).

## Serving in `vLLM` (`v0.3.4`)

Live qualification was executed on NVIDIA Blackwell `SM120` in `ghcr.io/local-inference-lab/vllm:karmic-kraken-beta-20261020` (`vLLM v0.1.dev21836+g6d66eed35`) up to `32,768` live context tokens in Check 6 and `60,859` tokens in the Mamba cache parity test. Install `turboderp-org/exllamav3` at pinned commit `b1adc573f4bd0a64d440de05f3122d172334e348` (auto-detecting your GPU's compute capability) and the bundled `vllm_exl3_dense-0.3.4-py3-none-any.whl` wheel:

```bash
git clone https://github.com/turboderp-org/exllamav3.git /tmp/exllamav3
git -C /tmp/exllamav3 checkout b1adc573f4bd0a64d440de05f3122d172334e348
TORCH_CUDA_ARCH_LIST="$(python3 -c 'import torch; print(";".join(sorted({f"{torch.cuda.get_device_capability(i)[0]}.{torch.cuda.get_device_capability(i)[1]}" for i in range(torch.cuda.device_count())})))')" \
  MAX_JOBS=16 pip install --no-build-isolation --no-deps -e /tmp/exllamav3

hf download geudrik/Qwen3.8-27B-EXL3-2.50bpw-fp8head --local-dir ./Qwen3.8-27B-EXL3-2.50bpw-fp8head
pip install --no-build-isolation --no-deps ./Qwen3.8-27B-EXL3-2.50bpw-fp8head/plugin/vllm_exl3_dense-0.3.4-py3-none-any.whl
```

`vllm-exl3-dense v0.3.4` fails closed by default (`VLLM_EXL3_REQUIRE_QUALIFIED=1`) and verifies `weights_content_sha256`, `quantization_config_sha256`, `weight_index_sha256`, `dtype`, `kv_cache_dtype`, `mamba_ssm_cache_dtype`, `enable_prefix_caching`, `tp_size`, and `supported_capabilities` (`["12.0"]` in the bundled [`qualified_routes.json`](qualified_routes.json)). On non-`SM120` GPUs (such as `SM89` or `SM90`), qualify your hardware capability first or pass `VLLM_EXL3_ALLOW_UNQUALIFIED=1` explicitly for an unqualified probe (which records `route_state = "implemented"` in the route receipt).

### 16 GiB GPU launch (`32k` to `40k` context with `MTP=k3`)

```bash
export VLLM_EXL3_QUALIFIED_MANIFEST=./Qwen3.8-27B-EXL3-2.50bpw-fp8head/qualified_routes.json
export VLLM_EXL3_RECEIPT_PATH=/tmp/vllm_exl3_route_receipt.json

python3 -m vllm.entrypoints.openai.api_server \
  --model ./Qwen3.8-27B-EXL3-2.50bpw-fp8head \
  --served-model-name qwen38-27b-exl3-250-fp8head \
  --quantization exl3_dense \
  --dtype float16 \
  --kv-cache-dtype fp8 \
  --mamba-ssm-cache-dtype float16 \
  --language-model-only \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.92 \
  --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":3}' \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

For `24 GiB+` or `96 GiB` workstation GPUs, raise `--max-model-len 131072` (or `262144` for long `xhigh` reasoning traces) with `--max-num-seqs 16 --max-num-batched-tokens 8192`, or run `python3 ./Qwen3.8-27B-EXL3-2.50bpw-fp8head/plugin/serve_exl3_vllm.py`. Omit `--speculative-config` (or set `USE_MTP=0`) for the qualified ordinary-decode reference route.

## Reproducing from `Qwen/Qwen3.8-27B` or a post-SFT `BF16` checkpoint

Neither our internal calibration dataset nor precomputed Hessians are published. You can reproduce both the per-tensor `2.5000 bpw` recipe and the final checkpoint end to end from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (or a post-SFT `BF16` finetune) using [`recipe_2.50bpw.yaml`](recipe_2.50bpw.yaml) and [`plugin/reproduce_from_bf16.py`](plugin/reproduce_from_bf16.py):

1. **Solve or reuse the untied `2.50 bpw` (`min_k = 2.0`) per-tensor recipe.** The solved YAML is included at [`recipe_2.50bpw.yaml`](recipe_2.50bpw.yaml). To regenerate it from scratch with `exllamav3`'s `sc_optimize.py` anchored to `turboderp/Qwen3.8-27B-exl3/noise_attrib.json` (where `levels[0]` is the `K=2` trunk floor and `K=6` `lm_head` anchor in that sensitivity table, and `--min_k 2.0` enforces the trunk minimum bitrate):

```bash
hf download turboderp/Qwen3.8-27B-exl3 noise_attrib.json --revision 3f8a2d640fbb7780b41d559a46d00f8cb85b1d5e --local-dir /tmp/qwen38_na
python3 -c '
import json
na = json.load(open("/tmp/qwen38_na/noise_attrib.json"))
ref = {"results": [{"key": r["key"], "K": (6 if r["key"] == "lm_head" else 2), "rfn": r["levels"][0]["rfn"]} for r in na["results"]]}
json.dump(ref, open("/tmp/qwen38_na/rfn_200_anchor.json", "w"))
'
python3 /tmp/exllamav3/sc_optimize.py \
  -m /tmp/qwen38_na/noise_attrib.json \
  -rr /tmp/qwen38_na/rfn_200_anchor.json \
  -b 2.50 -hb 8 -ks 0.5 -mink 2.0 -all 2.2 -tie "" \
  -o ./recipe_2.50bpw.yaml
```

2. **Prepare a tokenized calibration `.safetensors` file with explicit `lengths` and run conversion + `FP8` `lm_head` / `q4_g64_sym` / `F32` `A_log` packing.** Save both `input_ids` (`int64`, shape `[296, 16384]`) and `lengths` (`int64`, shape `[296]`, such as `288` rows with length `2048` and `8` full `16384`-token rows for `720,896` unpadded tokens total). Including `lengths` is mandatory whenever shorter rows are right-padded into `[296, 16384]`, because omitting `lengths` feeds pad tokens into `convert.py`'s activation Hessians (`plugin/reproduce_from_bf16.py` fails closed if right-padded rows lack `lengths`):

```python
import torch
from safetensors.torch import save_file

input_ids = torch.zeros((296, 16384), dtype=torch.int64)
lengths = torch.empty((296,), dtype=torch.int64)
for i, seq in enumerate(rows_2k + rows_16k):
    L = int(seq.numel())
    input_ids[i, :L] = seq
    lengths[i] = L

save_file({"input_ids": input_ids, "lengths": lengths}, "calibration_296x16384.safetensors")
```

```bash
python3 ./Qwen3.8-27B-EXL3-2.50bpw-fp8head/plugin/reproduce_from_bf16.py \
  --bf16-model Qwen/Qwen3.8-27B \
  --cal-safetensors ./calibration_296x16384.safetensors \
  --cal-rows 296 \
  --cal-cols 16384 \
  --recipe ./Qwen3.8-27B-EXL3-2.50bpw-fp8head/recipe_2.50bpw.yaml \
  --devices 0,1,2,3 \
  --vision-bits 4 \
  --out-dir ./reproduced-Qwen3.8-27B-EXL3-2.50bpw-fp8head
```

If you are quantizing a post-SFT checkpoint, extract matched teacher logprob and `128k` Gated DeltaNet state oracles from that same SFT checkpoint using [`plugin/extract_sft_teacher_oracle.py`](plugin/extract_sft_teacher_oracle.py) before running qualification so KLD and state-drift gates compare the quantized model against its own SFT teacher. For manual execution without the CLI wrapper, run `convert.py` from `turboderp-org/exllamav3@b1adc573f4bd0a64d440de05f3122d172334e348` (`-hb 4 -mb 4 -vb 4 -cb mul1`) and call `pack_fp8_head_q4_embed_and_restore_alog(Path("/tmp/raw_250"), Path("/path/to/Qwen3.8-27B"), Path("./out"))` from `plugin/reproduce_from_bf16.py`.

## License and attribution

Released under Apache-2.0. Base weights derive from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0), sensitivity curve anchors derive from [`turboderp/Qwen3.8-27B-exl3`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3) (Apache-2.0), and runtime EXL3 linear kernels wrap MIT-licensed [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (`b1adc573f4bd0a64d440de05f3122d172334e348`). See [`NOTICE`](NOTICE) and [`conversion_receipt.json`](conversion_receipt.json) for full provenance and cryptographic hashes.
