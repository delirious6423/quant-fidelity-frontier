---
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
library_name: sglang
pipeline_tag: text-generation
tags:
  - quantization
  - 4-bit
  - fp4
  - e2m1
  - w4a8
  - sm120
  - blackwell
  - conversational
---

# Qwen3.8-27B — W4A8 (4.500 bit/weight)

> **This checkpoint does not run on stock SGLang, vLLM or transformers.** It needs a
> patched SGLang that contains the W4A8 quant method and the SM120 kernel:
> **[github.com/arndtdv/sglang](https://github.com/arndtdv/sglang), branch `w4a8`**
> (tag `v0.1-w4a8`). Without it the weights will not load. Details and the launch line
> are in [How to run](#how-to-run); the patch itself is described in `W4A8.md` in that
> branch.

4-bit weights × FP8 activations for **NVIDIA Blackwell (sm_120)**, run with a patched
SGLang. Quantized from the official `Qwen/Qwen3.8-27B` (bf16) with a GPTQ-based recipe (details below).

| | |
|---|---|
| weight format | e2m1 (FP4) codes, scale group of **16**, **e4m3** per-group scale + **fp32 global** |
| activation format | fp8 e4m3, per-token scale (`amax/448`), in the kernel |
| bits per weight (byte-exact, linear layers) | **5.116** |
| checkpoint | 20.92 GiB (10.46 GiB per rank at TP=2) |
| quantization | GPTQ (reference form) + actorder, `damp = 0.1·mean(diag H)`, `jstar` scale search, 256k calibration tokens |

## What is quantized

- **MLP of layers 48–63** → 8-bit (fp8 e4m3, per-row scale): these 16 layers carry 44% of
  the MLP quantization damage at 25% of its parameters.
- **Everything else linear** → W4A8 e2m1, group 16.
- **bf16**: `embed_tokens`, `lm_head`, all norms, `in_proj_a`/`in_proj_b`, the vision tower,
  `conv1d`, MTP.

The policy is measured, not guessed: at equal bits, spending them on the last quarter of
the MLP is ~3× more effective than spending them on attention.

`config.json` describes this per module — `quantization_config.module_formats` has 304
entries at `g16` and 48 at `fp8`. The top-level `weights.bits_per_weight: 4.5` describes
the g16 format alone; the byte-exact figure for this whole checkpoint is **5.116**.

## Measured quality

Teacher-forced KLD against the **bf16** base, 32 windows × 1024 tokens (wikitext-103),
same harness, same slice. Two conventions are shown because they differ:

| configuration | bits/weight | KLD (weights only, bf16 act.) | KLD (**deployed**, fp8 act.) | top-1 |
|---|---|---|---|---|
| this checkpoint | **5.116** | 0.008587 | **0.011179** ± 0.000505 | **0.9536** |
| uniform e2m1 g16 | 4.500 | 0.011767 | 0.014688 | 0.9462 |
| official fp8 (W8A8) | 8.01 | — | 0.003453 | 0.9753 |

For reference, a published NVFP4 (W4A4) quant of the same model measures **0.018730** on
this harness at **5.847** bits/weight (ratio 1.67×, same slice, same conventions).

## Measured speed

2× RTX PRO 4000 Blackwell, TP=2, SGLang, fp8 KV cache:

| | this checkpoint | official fp8 |
|---|---|---|
| decode, B=1 | 52 tok/s (122 with MTP speculative, 5-1-6) | 37.6 |
| decode, B=8 | ~310 tok/s | 92 |
| TTFT, 2048 tokens | 852–862 ms | 538 |
| weights per rank | **10.46 GiB** | 14.4 GiB |
| context | 262 144 (native), verified end-to-end | 262 144 |

Decode is 1.4–2.1× faster than fp8 (half the weight traffic per step); prefill is ~1.6×
slower (FP4 MMA takes two instructions per K-step instead of one).

## How to run

Requires the patched SGLang: `github.com/arndtdv/sglang`, branch **`w4a8`**
(frozen at upstream commit `0d5fe00b1c`; see `W4A8.md` in that branch).

```bash
git clone --depth 1 -b w4a8 https://github.com/arndtdv/sglang.git
cd sglang && pip install -e python
bash kernels/w4a8/build.sh          # needs CUDA 12.9+, gcc-14, sm_120

python -m sglang.launch_server \
  --model-path <this repo> --served-model-name qwen3.8-27b-w4a8 \
  --tp 2 --port 30000 \
  --kv-cache-dtype fp8_e4m3 \
  --max-mamba-cache-size 24 \
  --mamba-radix-cache-strategy extra_buffer_lazy --mamba-ssm-dtype bfloat16 \
  --attention-backend triton \
  --cuda-graph-backend-prefill disabled --disable-prefill-cuda-graph \
  --disable-custom-all-reduce \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --speculative-algorithm EAGLE --speculative-draft-model-path <this repo> \
  --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6
```

Operational notes:

- MTP speculative decoding needs the branch's two `mtp` fixes; without them the draft
  duplicates `embed`/`lm_head` and you lose ~132k tokens of KV pool (262k context stops
  fitting).
- The scheme identifier in configs is historically `w4a8_e2m1_g32`; the checkpoint is
  group 16. Same code, different label.
- Kernel is sm_120 only (RTX 50 / RTX PRO Blackwell). Building with plain `sm_120`
  compiles CUTLASS atoms into trap stubs — use `compute_120f/sm_120f`.

## Reproducing the checkpoint

The pipeline that produced this file is in the same branch, `kernels/w4a8/tools/`
(see `tools/README.md` for the exact commands and expected numbers):

```bash
python kernels/w4a8/tools/quantize.py  --model <bf16> --corpus <text> --out ckpt --layers 0-63 --calib-tokens 262144 --resume
python kernels/w4a8/tools/build_tail.py --src ckpt --model <bf16> --layers 48-63 --out ckpt-tail
python kernels/w4a8/tools/conv_to_hf.py --src ckpt-tail --model <bf16> --out ckpt-hf
python kernels/w4a8/tools/eval_kld.py   --ckpt ckpt-hf --teacher <bf16> --windows 32 --a8
```

Recipe: `jstar` (group-scale search by reconstruction MSE) + `h`-weighting by the
calibrated `E[x_k^2]` + GPTQ in reference form with `actorder`, `damp = 0.1·mean(diag H)`,
256k calibration tokens. At 16k the `down_proj` Hessian has a split-half self-correlation
of 0.67, i.e. half of it is noise.

## Limits

- Only SGLang (there is no W4A8 e2m1 path in vLLM for this scheme).
- Only `sm_120`; not tested on other architectures.
- Quality was measured as KLD on one slice plus smoke tests. **No standard benchmark
  suite (GSM8K / MMLU / HumanEval) was run on this checkpoint.**
- `--kv-cache-dtype fp8_e4m3` uses a flat cast: the checkpoint ships no calibrated KV
  scales.

## Attribution

Base model: `Qwen/Qwen3.8-27B`, Apache-2.0. Kernel and quantization scheme derive from
`sgl-project/sglang` (Apache-2.0), heavily modified. See `NOTICE`.
