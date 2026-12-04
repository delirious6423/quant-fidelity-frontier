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
- 3-bit
- exl3_dense
---

# Qwen3.8-27B-EXL3-3.00bpw-fp8head

`Qwen3.8-27B-EXL3-3.00bpw-fp8head` converts [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`) directly from `BF16` weights to a `2.9998 bpw` EXL3 trunk (`400 / 400` trunk matrices matching [`recipe_3.00bpw.yaml`](recipe_3.00bpw.yaml)), paired with a per-row `float8_e4m3fn` `lm_head`, symmetric 4-bit group-64 (`q4_g64_sym`) token embeddings, 4-bit vision weights, and all 48 Gated DeltaNet `A_log` tensors stored on disk as exact `F32` (`10.99 GiB` total `.safetensors` on disk, `10.60 GiB` language and MTP weights in VRAM). Qualified across all six gates in `vLLM` via the bundled Apache-2.0 `vllm-exl3-dense` (`v0.3.4`) plugin, it reaches `0.12220` exact full-vocabulary mean KL across the 60,433-token 6-stratum `dev_oracle_v2` suite (`18.7%` lower than upstream `SCP_3.00bpw` at `0.15029` and `37.9%` lower than `NariQ 3.0bpw` at `0.19662`) and `0.12297` live `vLLM` `short4` strict lower-bound KL (`23.0%` lower than `SCP_3.00bpw` at `0.15961` and `18.6%` lower than 4-bit `QUASAR-NVFP4` at `0.15108`).

For dedicated `16 GiB` cards that need larger KV headroom (`13.69 GiB` active GPU memory at `26.8k` context, `0.18631` `dev_oracle_v2` KL), use the companion [`geudrik/Qwen3.8-27B-EXL3-2.50bpw-fp8head`](https://huggingface.co/geudrik/Qwen3.8-27B-EXL3-2.50bpw-fp8head) checkpoint.

## Controlled 64-layer evaluation and live `vLLM` qualification

All checkpoints below were scored against the `Qwen/Qwen3.8-27B` teacher (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, with `A_log` promoted losslessly from upstream `BF16` to `F32`) across `60,433` tokens spanning six strata (`s0_code_tools`, `s1_math_physics`, `s2_rare_facts_cjk`, `s3_long_ctx` to `128k`, `s4_multimodal`, and `s5_control_tokens`) plus `131,072`-token Gated DeltaNet recurrent state relative Frobenius drift. Every `3.00 bpw` EXL3 arm used the identical 400-tensor bitrate map in [`recipe_3.00bpw.yaml`](recipe_3.00bpw.yaml). Note that moving from `arm1` to `arm2` reflects both clean `BF16` source conversion without TF32 matmul overrides and replacing the `444k` `2,048`-token `cal_trace` set with our `720,896`-token `2k + 16k` stateful calibration mix.

| Checkpoint | Encoder and Hessian setup | Head / Embed | All-6 KL | Text-5 KL | `s0` Code/Tools | `s3` 128k Ctx | 128k GDN Drift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **This model (`3.00bpw-fp8head` v2)** | `exllamav3 v1.6.8` (`--scaled_hessian`) + `721k` stateful cal (`vb=4`, `F32` `A_log`) | **`FP8 e4m3fn` / `q4`** | **`0.12220`** | **`0.12344`** | **`0.19411`** | **`0.08895`** | **`0.1567`** |
| `arm2` (`4-bit` EXL3 head twin, Wave 1B) | `exllamav3 v1.6.8` (`--scaled_hessian`) + `721k` stateful cal | `EXL3 4b / q4` | `0.12574` | `0.12665` | `0.18739` | `0.08576` | `0.1610` |
| `arm3` (`YAQA` 1-sided diag) | `arm2` + `-hess` `-h1 --out_scales yaqa` | `EXL3 4b / q4` | `0.13471` | `0.13634` | `0.19703` | `0.10100` | `0.1763` |
| `arm1` (`cal_trace` control) | `exllamav3 v1.6.8` (`--scaled_hessian`) + `cal_trace` (`217x2048`) | `EXL3 4b / q4` | `0.14460` | `0.14563` | `0.25200` | `0.08275` | `0.1633` |
| `Upstream SCP_3.00bpw` | `exllamav3 v1.6.6/1.6.7` + `cal_trace` (`217x2048`) | `EXL3 4b / q4` | `0.15029` | `0.15186` | `0.25640` | `0.07980` | `0.1527` |
| `arm4` (`YAQA` 2-sided Kronecker) | `arm2` + `-hess --out_scales yaqa` (`ldlq_2hess`) | `EXL3 4b / q4` | `0.16289` | `0.16459` | `0.22848` | `0.12829` | `0.2082` |
| `NariQ 3.0bpw` (`GGUF`) | External 3.0 bpw trellis GGUF (`9.43 GiB` text-only) | `GGUF / GGUF` | `0.19662` | `0.20097` | `0.25639` | `0.14691` | `0.2133` |

### Why hardware `FP8` `lm_head` was chosen over 4-bit and 8-bit EXL3

On `Qwen3.8-27B`'s `[248320, 5120]` output projection, we benchmarked 4-bit EXL3, per-row `float8_e4m3fn` (`FP32` row scale), and 8-bit EXL3 on NVIDIA Blackwell `SM120`:

| `lm_head` format | Weight size | Probe $\Delta\text{KL}$ vs `BF16` | Decode latency (`M=1`, `M=4`) | Prefill chunk latency (`M=256`) | Tradeoff |
| --- | --- | --- | --- | --- | --- |
| `4-bit EXL3` (`mul1`) | `0.593 GiB` | `~0.002` nats (mean) | `0.24 ms` | `0.91 ms` | Fastest at `M=1..4` and `0.59 GiB` smaller, but applies 4-bit trellis compression across `248,320` vocabulary rows including rare tool, CJK, and identifier tokens |
| **`FP8 e4m3fn` (`vllm_cutlass_kw`)** | **`1.185 GiB`** | **`0.00077` nats** | **`0.86 ms`** | **`1.43 ms`** | **Direct per-row `FP8` TensorCore GEMM without Hadamard or trellis decode (`3.35x` faster than 8-bit EXL3 at `M=256`) and exact per-row dynamic range for tail tokens** |
| `8-bit EXL3` (`mul1`) | `1.185 GiB` | `0.00015` nats | `0.86 ms` | `4.79 ms` | Same `1.185 GiB` footprint and `M=1..4` latency as `FP8`, but `3.35x` slower on `M=256` prefill chunks |

We retain hardware `FP8` (`float8_e4m3fn`) as the `lm_head` across both releases because saving `0.59 GiB` on a `248,320`-row classifier is not worth 4-bit tail-logit distortion on structured tool calls and rare symbols, while `FP8` matches 8-bit EXL3 memory and cuts `M=256` prefill head time from `4.79 ms` to `1.43 ms`. `vllm-exl3-dense v0.3.4` also deduplicates the `1.185 GiB` `FP8` `ParallelLMHead` across the base model and `Qwen3_5MTP` (saving `1.185 GiB` of VRAM), compresses `embed_tokens` from `2.368 GiB` (`BF16`) to `0.629 GiB` (`q4_g64_sym`, saving `1.739 GiB`), and deduplicates `q4_g64_sym` across `Qwen3_5MTP` (saving an additional `0.629 GiB`).

### Unedited `v0.3.4` six-check qualification summary (`SM120`)

All six checks in [`qualification_summary.json`](qualification_summary.json) ran in a single fail-closed pass on NVIDIA RTX PRO 6000 Blackwell (`SM120`, container `ghcr.io/local-inference-lab/vllm:karmic-kraken-beta-20261020`, `vLLM v0.1.dev21836+g6d66eed35`):

- **Plugin positive and negative unit gates (`Check 1`):** `PASS` (`v0.3.4` content-bound `weights_content_sha256` verification, split-brain `config.json` vs `quantization_config.json` rejection, `q4_g64_sym` `1e-6` scale-floor finite packing, full-tensor SHA-256 deduplication, and 4-state `implemented` / `qualified` / `selected` / `observed-used` transitions).
- **On-disk `F32` `A_log`, modified-input CUDA-graph replay, and 64-layer kernel null (`Check 2`):** `PASS` (`48 / 48` `*.A_log` Safetensors headers verified `F32`, `max_cg_modified_input_diff = 0.0` at `M=1` and `M=4`, `0` width-1 `pad3` vs width-4 flips across `4,096` tokens, and `mean_K_m1_pad3_vs_fp16 = 0.003262 <= 0.003618`).
- **Exact full-vocabulary `dev_oracle_v2` (`Check 3`):** `PASS` (`0.12220` all-6 mean KL, `0.12344` text-5 mean KL, `4.015%` high-margin flip rate, and `0.15666` `128k` Gated DeltaNet state drift).
- **Live `vLLM` `short4` `TOP_M=128` strict lower-bound KLD (`Check 4`):** `PASS` (`0.12297` nats with exact served `FP8` KV and `FP16` Mamba cache flags; `0.7704x` `SCP_3.00bpw` at `0.15961` and `0.8139x` 4-bit `QUASAR-NVFP4` at `0.15108`, `4.177%` high-margin flips; Check 4 uses a truncated `TOP_M=128` lower bound in `vLLM`, while Check 3 provides exact full-vocabulary KLD).
- **Speculative `MTP=k3` vs `MTP=off` greedy parity (`Check 5`):** `PASS` (`28 / 32` bit-exact greedy rollouts, `4 / 32` strict near-tie equivalents with `<= 0.5`-nat margins and identical unordered top-2 sets, `0` failures, `32 / 32` functional oracle passes in both arms, and `1,760 / 1,764` exact + `4` near-tie teacher-forced `MTP=k3` tokens with `0` unexplained divergences).
- **Simulated `16.0 GiB` VRAM cap stress and teardown (`Check 6`):** `PASS` (capped on `SM120` via `gpu_memory_utilization` + `2.05 GiB` `kv_cache_memory_bytes` at `max_model_len = 32768`; `15.498 GiB` active GPU VRAM, `4.720 s` cold `22,788`-token prefill TTFT, `129.47 tok/s` pure `4,000`-token decode throughput, `112.34 tok/s` end-to-end throughput, needle recalled, clean exit `0`, and `route_state = "observed-used"`).

## Observations on lowering KL in the sub-3 bpw (`2.0` to `2.5 bpw`) regime

While building this `3.00 bpw` model alongside its [`2.50 bpw` companion](https://huggingface.co/geudrik/Qwen3.8-27B-EXL3-2.50bpw-fp8head) (`0.18631` `dev_oracle_v2` KL) and a text-only `7.81 GiB` `2.36 bpw` control (`0.22684` KL vs `0.32254` for `NariQ 2.5bpw` at `7.86 GiB`), four findings governed sub-3 bpw quality on `Qwen3.8-27B`'s hybrid 48-GDN + 16-attention architecture:

1. **Unpadded `16k` stateful calibration rows and clean `BF16` conversion drive the largest sub-3 bpw KL reduction.** Converting directly from `BF16` weights (with `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` unset and `A_log` widened losslessly to `F32`) using `exllamav3` `v1.6.8` (`--scaled_hessian`) on `720,896` unpadded tokens (`288 x 2,048` code, math, tool, and multilingual rows plus `8 x 16,384` long-context rows gated by an explicit `lengths` tensor) lowered `2.50 bpw` `dev_oracle_v2` KL to `0.18631`, which is `42.2%` below `NariQ 2.5bpw` (`0.32254`) and `5.2%` below `NariQ 3.0bpw` (`0.19662`). Including full `16,384`-token trajectories lets the 48 Gated DeltaNet recurrent states reach realistic long-context variance during Hessian capture instead of resetting every `2,048` tokens.
2. **Online sequential 1-sided LDLQ (`v1.6.8 --scaled_hessian`) outperformed offline `YAQA` and two-sided Kronecker `ldlq_2hess` on Gated DeltaNet.** Adding offline backward Hessians from `util/yaqa_hessians.py` raised KL at both `3.00 bpw` (`0.12574` standard Wave 1B vs `0.13471` 1-sided `-h1 --out_scales yaqa` vs `0.16289` 2-sided `ldlq_2hess`) and `2.50 bpw` (`0.20775` Wave 2 standard vs `0.25430` 1-sided `yaqa`). `convert.py`'s online forward pass captures each block's input covariance on the quantized residual stream from earlier layers rather than clean teacher activations, whereas off-diagonal backward Hessians across Gated DeltaNet projections (`in_proj_qkv` and `in_proj_z`) over-shrink output scale factors (`g_sc` dropping to `0.48` to `0.63`) and increase `128k` recurrent state drift.
3. **Sub-additive block interaction favors trunk bits over head bits below `8 GiB`, and `IEEE FP16` GDN cache adds `+26%` per-stream KV capacity with negligible `128k` drift.** Quantizing an 8-layer contiguous hybrid block (`L24..31`, `50` linear matrices) simultaneously produced `0.42x` to `0.45x` the single-layer additive $\Delta\text{KL}$ sum across `K in {1.5, 2.0, 2.5, 3.0}`. Around `2.25` to `2.50 bpw`, trunk marginal $\Delta\text{KL}/\text{GiB}$ (`~0.51` nats/GiB) is more than `20x` steeper than `lm_head` above `3` bits (`0.021` nats/GiB), while untied `0.5 bpw` `mul1` allocation (`sc_optimize.py --k_step 0.5 --min_k 2.0 --tie ""`) keeps every trunk matrix off the `1.5 bpw` error cliff. At serving time, casting all 48 Gated DeltaNet recurrent states in place to `IEEE FP16` across `4,992` steps (`3.93B` state elements) up to `131,072` tokens yielded `0.18735` `s3_long_ctx` KL and `0.21450` `128k` Frobenius drift versus `0.18932` KL and `0.21413` drift in `FP32` (`+0.00038` drift), and live `vLLM` at `60,859` prompt tokens produced `210 / 210` identical greedy tokens between `--mamba-ssm-cache-dtype float16` and `float32` (`0.01315` nats mean top-1 $|\Delta\log p|$) while expanding per-stream KV capacity by `26%`.
4. **Post-PTQ scale and norm distillation (`suh`/`svh` + centered RMSNorms) on `2,048`-token windows improves `s0` code KL (`0.3086` to `0.2538`) but degrades `128k` GDN stability unless `16k+` windows are included.** Training the 400 post-Hadamard `suh`/`svh` scale vectors (via `FP16` straight-through estimator) and `161` centered RMSNorm weights against top-1024 `BF16` teacher logprobs over `1.57M` tokens of `2,048`-length rows (`864` recurrent-decay, `conv1d`, and `trellis` tensors verified unchanged by SHA-256) cut held-out `2k` calibration KL from `0.4252` to `0.3038` and lowered `dev_oracle_v2` `s0_code_tools` KL on the Wave 2 `2.50 bpw` baseline by `17.8%` (`0.30858` to `0.25376`). Evaluating that checkpoint with all `161` trained centered RMSNorms and `F32` `A_log` loaded showed `128k` GDN state drift rose from `0.21413` to `0.25588` and `s3_long_ctx` KL rose from `0.18932` to `0.25252`, moving overall 6-stratum KL to `0.25944` (`0.25823` without the trained norms). Linear projection gain shifts accumulate across `131,072` recurrent steps when tuned only on `2k` slices, so our fail-closed gate rejected the polished checkpoint in favor of clean PTQ (`0.18631` KL).

## Serving in `vLLM` (`v0.3.4`)

Live qualification was executed on NVIDIA Blackwell `SM120` in `ghcr.io/local-inference-lab/vllm:karmic-kraken-beta-20261020` (`vLLM v0.1.dev21836+g6d66eed35`) up to `32,768` live context tokens in Check 6 and `60,859` tokens in the Mamba cache parity test. Install `turboderp-org/exllamav3` at pinned commit `b1adc573f4bd0a64d440de05f3122d172334e348` (auto-detecting your GPU's compute capability) and the bundled `vllm_exl3_dense-0.3.4-py3-none-any.whl` wheel:

```bash
git clone https://github.com/turboderp-org/exllamav3.git /tmp/exllamav3
git -C /tmp/exllamav3 checkout b1adc573f4bd0a64d440de05f3122d172334e348
TORCH_CUDA_ARCH_LIST="$(python3 -c 'import torch; print(";".join(sorted({f"{torch.cuda.get_device_capability(i)[0]}.{torch.cuda.get_device_capability(i)[1]}" for i in range(torch.cuda.device_count())})))')" \
  MAX_JOBS=16 pip install --no-build-isolation --no-deps -e /tmp/exllamav3

hf download geudrik/Qwen3.8-27B-EXL3-3.00bpw-fp8head --local-dir ./Qwen3.8-27B-EXL3-3.00bpw-fp8head
pip install --no-build-isolation --no-deps ./Qwen3.8-27B-EXL3-3.00bpw-fp8head/plugin/vllm_exl3_dense-0.3.4-py3-none-any.whl
```

`vllm-exl3-dense v0.3.4` fails closed by default (`VLLM_EXL3_REQUIRE_QUALIFIED=1`) and verifies `weights_content_sha256`, `quantization_config_sha256`, `weight_index_sha256`, `dtype`, `kv_cache_dtype`, `mamba_ssm_cache_dtype`, `enable_prefix_caching`, `tp_size`, and `supported_capabilities` (`["12.0"]` in the bundled [`qualified_routes.json`](qualified_routes.json)). On non-`SM120` GPUs (such as `SM89` or `SM90`), qualify your hardware capability first or pass `VLLM_EXL3_ALLOW_UNQUALIFIED=1` explicitly for an unqualified probe (which records `route_state = "implemented"` in the route receipt).

Launch the OpenAI-compatible `vLLM` server (or run `python3 ./Qwen3.8-27B-EXL3-3.00bpw-fp8head/plugin/serve_exl3_vllm.py`):

```bash
export VLLM_EXL3_QUALIFIED_MANIFEST=./Qwen3.8-27B-EXL3-3.00bpw-fp8head/qualified_routes.json
export VLLM_EXL3_RECEIPT_PATH=/tmp/vllm_exl3_route_receipt.json

python3 -m vllm.entrypoints.openai.api_server \
  --model ./Qwen3.8-27B-EXL3-3.00bpw-fp8head \
  --served-model-name qwen38-27b-exl3-300-fp8head \
  --quantization exl3_dense \
  --dtype float16 \
  --kv-cache-dtype fp8 \
  --mamba-ssm-cache-dtype float16 \
  --language-model-only \
  --max-model-len 131072 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":3}' \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

To run the qualified ordinary-decode reference route without speculative decoding, omit `--speculative-config` (or set `USE_MTP=0` when invoking `plugin/serve_exl3_vllm.py`). On `48 GiB` to `96 GiB` GPUs you can raise `--max-model-len` to `262144` for long `xhigh` reasoning traces; for `16 GiB` cards, use [`geudrik/Qwen3.8-27B-EXL3-2.50bpw-fp8head`](https://huggingface.co/geudrik/Qwen3.8-27B-EXL3-2.50bpw-fp8head).

## Reproducing from `Qwen/Qwen3.8-27B` or a post-SFT `BF16` checkpoint

Neither our internal calibration dataset nor precomputed Hessians are published. You can reproduce the full conversion and packing pipeline end to end from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (or your own post-SFT `BF16` finetune) using [`recipe_3.00bpw.yaml`](recipe_3.00bpw.yaml) and [`plugin/reproduce_from_bf16.py`](plugin/reproduce_from_bf16.py):

1. **Prepare a tokenized calibration `.safetensors` file with explicit `lengths`.** Save both `input_ids` (`int64`, shape `[296, 16384]`) and `lengths` (`int64`, shape `[296]`, such as `288` rows with length `2048` and `8` full `16384`-token rows for `720,896` unpadded tokens total). Including `lengths` is mandatory whenever shorter rows are right-padded into `[296, 16384]`, because omitting `lengths` feeds pad tokens into `convert.py`'s activation Hessians (`plugin/reproduce_from_bf16.py` inspects the `.safetensors` file and fails closed if right-padded rows lack `lengths`):

```python
import torch
from safetensors.torch import save_file

# rows_2k is a list of 288 int64 tensors of length 2048; rows_16k is 8 int64 tensors of length 16384
input_ids = torch.zeros((296, 16384), dtype=torch.int64)
lengths = torch.empty((296,), dtype=torch.int64)
for i, seq in enumerate(rows_2k + rows_16k):
    L = int(seq.numel())
    input_ids[i, :L] = seq
    lengths[i] = L

save_file({"input_ids": input_ids, "lengths": lengths}, "calibration_296x16384.safetensors")
```

2. **Run `exllamav3` `v1.6.8` (`b1adc573f4bd0a64d440de05f3122d172334e348`) conversion and pack `FP8` `lm_head` + `q4_g64_sym` `embed_tokens` + `F32` `A_log`.** The bundled script unsets `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`, runs `convert.py` with `v1.6.8`'s online `--scaled_hessian` activation Hessians and `mul1` codebook, packs `embed_tokens` to symmetric 4-bit group-64 (`1e-6` scale floor), packs `lm_head.weight` to per-row `float8_e4m3fn`, widens all 48 `*.A_log` tensors losslessly from `BF16` (or preserves `FP32` from SFT checkpoints) to exact `F32` on disk, and verifies shard headers and `weights_content_sha256`:

```bash
python3 ./Qwen3.8-27B-EXL3-3.00bpw-fp8head/plugin/reproduce_from_bf16.py \
  --bf16-model Qwen/Qwen3.8-27B \
  --cal-safetensors ./calibration_296x16384.safetensors \
  --cal-rows 296 \
  --cal-cols 16384 \
  --recipe ./Qwen3.8-27B-EXL3-3.00bpw-fp8head/recipe_3.00bpw.yaml \
  --devices 0,1,2,3 \
  --vision-bits 4 \
  --out-dir ./reproduced-Qwen3.8-27B-EXL3-3.00bpw-fp8head
```

If you are quantizing a post-SFT checkpoint, extract matched teacher logprob and `128k` Gated DeltaNet state oracles from that same SFT checkpoint using [`plugin/extract_sft_teacher_oracle.py`](plugin/extract_sft_teacher_oracle.py) before running qualification so KLD and state-drift gates compare the quantized model against its own SFT teacher. For manual execution without the CLI wrapper, run `convert.py` from `turboderp-org/exllamav3@b1adc573f4bd0a64d440de05f3122d172334e348` (`-hb 4 -mb 4 -vb 4 -cb mul1`) and call `pack_fp8_head_q4_embed_and_restore_alog(Path("/tmp/raw_300"), Path("/path/to/Qwen3.8-27B"), Path("./out"))` from `plugin/reproduce_from_bf16.py`.

## License and attribution

Released under Apache-2.0. Base weights derive from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0), sensitivity curve anchors derive from [`turboderp/Qwen3.8-27B-exl3`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3) (Apache-2.0), and runtime EXL3 linear kernels wrap MIT-licensed [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (`b1adc573f4bd0a64d440de05f3122d172334e348`). See [`NOTICE`](NOTICE) and [`conversion_receipt.json`](conversion_receipt.json) for full provenance and cryptographic hashes.
