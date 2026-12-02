---
license: gemma
base_model: google/gemma-4-26B-A4B-it
tags:
  - quantization
  - gptq
  - moe
  - intel-xpu
  - vllm
  - hf-int4-g16
  - gemma4
  - battlemage
---

# gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ

> **Note on the Hugging Face "Model size" badge:** Hugging Face counts raw safetensors element shapes. Because `hf_int4_g16` packs **8x INT4 weights into each `int32` (`q_pack`)**, the Hub badge displays a fraction of the logical parameter count (~7B physical elements). This checkpoint contains the full **26B (4B active) Gemma-4-26B-A4B-it** weights.

`HF-INT4-G16` (`hf_int4_g16/2`, `xe2_dpas_native_v1`) conversion of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`), produced with sequential closed-loop MoE Full-Hessian GPTQ (`full_h_uncentered_gptq_v1`) calibrated on a `--chat-template`-wrapped corpus (`eval_start_pos = 19`, `--min-expert-tokens auto = 2816`). All 205 dense linears and 11,520 routed expert matrices (Had128 + Had64) are quantized; embeddings, routers, norms, and `layer_scalar` stay BF16.

Measured on **one Intel Arc Pro B70 (32 GB) at 230 W**. Serves only through [`vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu) (`v0.4.1`) on stock vLLM XPU (`--tensor-parallel-size 1` only; MoE TP > 1 is refused).

## Quality against BF16 (offline, causal, chat-template wrapped)

| Arm | WT2 KL | WT2 PPL | WT2 top-1 | Code KL | Code PPL | Code top-1 | OOD Chat KL | OOD Chat PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 reference | 0.0000 | 25.49 | 100.00% | 0.0000 | 12.17 | 100.00% | 0.0000 | 1222.45 |
| RTN W4A16 | 0.1438 | 26.01 | 88.49% | 0.1863 | 12.94 | 88.79% | 1.3569 | 965.51 |
| **V2 GPTQ W4A16** | **0.0451** | 24.86 | 93.61% | **0.0555** | 12.15 | 94.07% | **0.4136** | 1109.70 |
| **V2 GPTQ AUTO (served `mode=auto`: dense W4A8 + experts W4A16)** | **0.0460** | 24.90 | 93.61% | **0.0561** | 12.16 | 94.02% | **0.4512** | 1134.73 |

Versus plain RTN, `V2_GPTQ_AUTO` reduces KL drift by **68.0% (WT2)**, **69.9% (Code)**, and **66.7% (OOD Chat)** (`V2_GPTQ_W4A16`: **68.7% / 70.2% / 69.5%**).

### Served vs offline perplexity parity (`HF_INT4_G16_MODE=auto`, `--kv-cache-dtype auto`)

- **Gate (`tol = 1.0%`):** **PASS**
- **WT2:** served `24.7174` vs offline `V2_GPTQ_AUTO` `24.9014` (`0.739%`)
- **Code:** served `12.2540` vs offline `V2_GPTQ_AUTO` `12.1614` (`0.761%`)

## Quality battery

Deterministic 26-item battery (`eval_diff_and_tools.py`, greedy, seed 4242): **20/26** (code 2/2, exact 4/5, logprob 4/4, multiturn 3/3, tool 7/12). Same-session plain RTN (`hf_int4_g16/2`) baseline scored **17/26**.

## Speed (one B70, 230 W, `--kv-cache-dtype auto`)

Important: **serve Gemma-4 with `--kv-cache-dtype auto`, not `fp8`** (on `vllm/vllm-openai-xpu:v0.31.0`, `fp8` KV cut 8K decode from 58.2 to 24.2 tok/s). Model-card sampling (`temperature 1.0`, `top_p 0.95`, `top_k 64`), 256 output tokens, `n = 3` medians, cold prefix cache:

| Prompt tokens | Decode tok/s | TTFT | TTFT-derived prefill tok/s |
|---:|---:|---:|---:|
| 71 | **86.04** | 0.069 s | 1030.6 |
| 7271 | **58.24** | 11.91 s | 610.4 |
| 28766 | **40.49** | 152.30 s | 188.9 |

## Serve

```bash
pip install --no-deps git+https://github.com/SergiioB/vllm-hf-int4-g16-xpu@v0.4.1
HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto vllm serve SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ \
  --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype auto --trust-remote-code \
  --enable-auto-tool-choice --tool-call-parser gemma4
```

## Verify the bytes

`PASS: 35923/35923 tensor payloads and 10/10 non-weight files match bit-for-bit`

```bash
python3 tools/eval-diff/verify_public_hf_checkpoint.py \
  --manifest tensor_sha256_manifest.json --checkpoint-dir /path/to/download
```

## Receipts

Full sanitized receipts: [intel-arc-pro-b70-inference-cookbook `results/gemma4-26b-a4b/hf-int4-g16-v2-20261201`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/tree/master/results/gemma4-26b-a4b/hf-int4-g16-v2-20261201).
