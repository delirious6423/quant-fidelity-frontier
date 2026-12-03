---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
- turboderp/Qwen3.8-27B-exl3
library_name: vllm
pipeline_tag: text-generation
tags:
- qwen3.5
- qwen3.8
- exl3
- vllm
- speculative-decoding
- mtp
- blackwell
- sm120
---

# Qwen3.8-27B-EXL3-3.00bpw-q4emb

`Qwen3.8-27B-EXL3-3.00bpw-q4emb` shrinks `Qwen/Qwen3.8-27B` from 54 GiB in BF16 down to **10.51 GiB on disk** and **10.27 GiB loaded in VRAM** (including its quantized 3-token Multi-Token Prediction head), while matching the official BF16 model card across frontier coding, science, instruction-following, and agentic terminal benchmarks when served at the full 262,144-token context limit.

It derives from `turboderp/Qwen3.8-27B-exl3` (`SCP_3.00bpw` revision `550c12cf3cad8d787c70ec7db38a5682fee8c886`) by pre-packing `model.language_model.embed_tokens.weight` into symmetric 4-bit group-64 format (`q4_g64_sym`, saving 1.74 GiB on disk) and pairs with the bundled Apache-2.0 `vllm-exl3-dense` (`v0.3.2`) plugin, which deduplicates both `embed_tokens` and `lm_head` between the base model and the MTP draft module (saving an additional 1.22 GiB in VRAM).

> **Methodology and scope notes (2026-12-02)**
> - **Text-only serving (`--language-model-only`).** Although the upstream `SCP_3.00bpw` shard files retain the 6-bit vision weights on disk, `vllm-exl3-dense v0.3.2` fails closed unless `--language-model-only` and `tensor_parallel_size=1` are set. Vision inputs and `TP > 1` are not enabled in `v0.3.2`.
> - **Teacher-forced KLD and GDN state audit.** On the 6-stratum Dev oracle (`dev_oracle_v2.npz`, FP32 `A_log` restored), this checkpoint cleared every pre-registered gate (`all6 KL = 0.1503 nats`, median `0.0165`, high-margin top-1 flip rate `5.26%`, 128k GDN state relative L2 drift `0.1527`). On the one-shot Stage 4A sealed oracle (`sealed_oracle_v2.npz`), it passed the relative gate against `QUASAR-NVFP4` (`17.86 GiB`, 4.5 bpw) with `KL ratio = 1.0068` (`95% CI [0.900, 1.022]`) and `1.33 percentage points` fewer high-margin top-1 flips (`8.63%` vs `9.96%`), while both `3.00 bpw` EXL3 (`0.383`) and `4.5 bpw` NVFP4 (`0.381`) missed the Dev-calibrated `0.180` absolute KL threshold due to severe composition shifts in the random sealed draw (100% Hermes JSON tool traces with forced empty `<think></think>` blocks in `s0`, 87% OpenR1 proof text in `s1` chunk 0, and 2x needle-ledger density in `s3`).
> - **Full 262,144 context is required in `xhigh` thinking mode.** Under Qwen3.8's default `xhigh` reasoning effort, hard competitive programming and physics derivations routinely consume 85,000 to 180,000 thinking tokens before emitting `</think>`. Capping `max_tokens` at 32,768 or 81,920 truncates valid proofs mid-thought (`58.86%` and `80.57%` on LiveCodeBench v6), whereas serving at the native `max_position_embeddings = 262,144` limit lets 99.4% to 100% of rollouts terminate naturally (`91.43%` on LiveCodeBench v6 and `89.27%` on GPQA Diamond).

## Benchmark comparison at 262,144 context limit

All evaluations below ran live through `vllm` (`vllm-exl3-dense v0.3.2`, `MTP=k3`, `kv_cache_dtype="fp8"`, `safe_half_k_mode="pad3"`, `max_model_len=262144`) using the official Qwen3.8 Thinking Mode sampling configuration (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`, `reasoning_effort="xhigh"`).

| Benchmark | 32k Cap | 81,920 Cap | **262,144 Model Max (Ours, 3.00 bpw)** | **Qwen3.8-27B BF16 Card (16 bpw)** | Delta vs BF16 | Cap or Timeout Hits at 262K |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LiveCodeBench v6** (`N=175`, `pass@1`) | `58.86%` | `80.57%` | **`91.43%` (`160 / 175`)** | **`90.3%`** | **`+1.13 pt`** | `1 / 175` (`0.6%`) |
| **GPQA Diamond** (`198 x avg@4`, `792` rollouts) | `77.78%` | n/a | **`89.27%` `avg@4`** (`90.91%` `maj@4`) | **`89.2%`** | **`+0.07 pt`** | `0 / 792` (`0.0%`) |
| **Terminal-Bench 2.1** (`Terminus-2`, `N=89`) | `61.80%` (`1x` timer) | n/a | **`74.16%` (`66 / 89` strict)** (`75.86%` of `87` completed) | **`73.0%`** | **`+1.16 pt`** | `9` timeouts + `2` stopped |
| **IFBench** (`N=300`, official `run_eval.py`) | `78.67%` loose | n/a | **`78.67%` loose** (`75.00%` strict) | **`79.5%`** | **`-0.83 pt`** | `0 / 300` (`0.0%`) |
| **AIME 2025** (`30 x avg@8`, `240` rollouts) | `73.33%` `avg@8` | n/a | **`97.92%` `avg@8` (`235 / 240`)**, **`100.0%` `maj@8` (`30 / 30`)** | n/a | n/a | `0 / 240` (`0.0%`) |
| **RULER 128k** (`32k / 64k / 128k`, `N=90`) | n/a | n/a | **`100.00%` (`90 / 90`)** | n/a | n/a | `0 / 90` (`0.0%`) |

### Thinking-control and token-cap ablations on LiveCodeBench v6 (`N=175`)

We tested whether `presence_penalty` or `reasoning_effort="medium"` could replace the full 262,144 token budget. Inspecting the raw text of 81,920-token completions showed coherent mathematical verification rather than degenerate repetition, which explains why `presence_penalty=0.5` lowered accuracy by discouraging the model from concluding, and why `reasoning_effort="medium"` works well as a low-latency mode on Easy and Medium tasks (`3x` fewer tokens) at the cost of Hard accuracy.

| Configuration | Easy (`43`) | Medium (`52`) | Hard (`80`) | **Overall `pass@1`** | Cap Hits | Median Output Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `xhigh`, `pp=0.0`, `max_tokens=32,768` | `100.0%` | `76.9%` | `25.0%` | `58.86%` (`103 / 175`) | `66` (`37.7%`) | n/a |
| `medium`, `pp=0.0`, `max_tokens=81,920` | `100.0%` | `92.3%` | `50.0%` | `74.86%` (`131 / 175`) | `5` (`2.9%`) | `8,823` |
| `xhigh`, `pp=0.5`, `max_tokens=81,920` (`105` items) | n/a | n/a | n/a | `73.33%` (`77 / 105` vs `82 / 105` base) | `20 / 105` | `24,177` |
| `xhigh`, `pp=0.0`, `max_tokens=81,920` | `100.0%` | `94.2%` | `61.3%` | `80.57%` (`141 / 175`) | `24` (`13.7%`) | n/a |
| `xhigh 81k` with `medium + pp=0.5` fallback on capped | `100.0%` | `96.2%` | `72.5%` | `86.29%` (`151 / 175`) | `1` (`0.6%`) | n/a |
| **`xhigh`, `pp=0.0`, `max_tokens=262,144` (Model Max)** | **`100.0%`** | **`96.2%`** | **`83.8%`** | **`91.43%` (`160 / 175`)** | **`1` (`0.6%`)** | `106,374` (on tail 24) |

## Architecture, kernel path, and VRAM footprint

| Property | Value |
| :--- | :--- |
| Base architecture | `Qwen3_5ForConditionalGeneration` (64 layers with 48 GatedDeltaNet + 16 Full Attention, `H=5120`, `I=17408`, `V=248320`) |
| Linear weights | `EXL3` (`MUL1` procedural 0-SMEM-LUT trellis tiles, 2 to 4 bpw variable allocation, ~3.00 bpw average) |
| Token embeddings | Pre-packed symmetric 4-bit group-64 (`q4_g64_sym`, `0.629 GiB` vs `2.368 GiB` BF16), deduplicated across base and MTP |
| Speculative head (`MTP=k3`) | Quantized 4-bit/2-bit MTP layer from `SCP_3.00bpw` with `lm_head` deduplicated onto base `ParallelLMHead` (`-0.593 GiB` saved) |
| Total safetensors on disk | **`10.51 GiB`** (`12.25 GiB` upstream minus `1.74 GiB` from pre-packed `q4_g64_sym` embeddings) |
| Loaded weight memory in `vllm` | **`10.27 GiB`** (`--language-model-only`, `MTP=k3` enabled) |
| 16 GiB workstation envelope | Boots in **`16.30 GiB`** `nvidia-smi` RSS with `2.56 GiB` FP8 KV cache (`~40,960` KV tokens, `118.1 tok/s` single-stream) |
| 96 GiB RTX PRO 6000 envelope | `11.3 GiB` weights/runtime + `1.54 GiB` peak activation + **`74.1 GiB` FP8 KV/GDN cache (`~1.90M` KV tokens, `>7x` full 262K concurrency)** |
| Decode kernel (`M` small) | Fused `exllamav3` `exl3_mgemm` Tensor Core kernel (3-bit trellis tiles decoded in registers without FP16 weight materialization; `pad3` static scratch for `M in {1, 2}`) |
| Prefill kernel (`M` large) | Layer-by-layer `reconstruct` into temporary FP16 workspace + cuBLAS `HGEMM` |
| Speculative parity (`Check 5`) | `32 / 32` bit-exact greedy trajectories and `1,863 / 1,863` exact teacher-forced top-1 matches between `MTP=k3` and `MTP=off` |
| Conversion and route receipts | [`conversion_receipt.json`](conversion_receipt.json), [`qualified_routes.json`](qualified_routes.json) |

### Live SM120 `vllm` serving load curve (1x RTX PRO 6000 Blackwell, 96 GiB)

Measured across 885 consecutive 10-second `Engine 000:` intervals during multi-turn `Terminus-2` agentic terminal serving (`MTP=k3`, `fp8` KV cache, prefix caching enabled; `max Waiting = 0` across all 885 intervals):

| Active `Running` Reqs | 10s Intervals | Mean Aggregate Decode (`tok/s`) | Mean Per-Stream Decode (`tok/s/req`) | Mean Interleaved Prefill (`tok/s`) | Mean KV Cache Used | Prefix Cache Hit Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 204 | `132.1` | **`132.1`** | `91.3` | `2.0%` | `84.4%` |
| **2** | 57 | `217.6` | **`108.8`** | `274.3` | `4.2%` | `84.2%` |
| **3** | 74 | `366.9` | **`122.3`** | `508.7` | `6.8%` | `81.0%` |
| **4** | 147 | `404.1` | **`101.0`** | `465.5` | `9.5%` | `81.3%` |
| **5** | 217 | `415.3` | `83.1` | `528.2` | `11.6%` | `82.5%` |
| **6** | 142 | `446.4` | `74.4` | `596.1` | `13.3%` | `81.9%` |
| **7** | 43 | `452.4` | `64.6` | `777.4` | `15.6%` | `81.4%` |

Offline batched throughput (zero HTTP idle gaps, `max_num_seqs=24..96`) reaches **650 to 948 output tok/s** on a single RTX PRO 6000 across IFBench (`935.7 tok/s`), GPQA Diamond (`903.9 tok/s`), AIME 2025 (`885.8 tok/s`), and LiveCodeBench v6 (`782.3 tok/s`).

## Serving with `vllm`

Install `exllamav3` at pinned commit `b1adc573f4bd0a64d440de05f3122d172334e348` and the bundled `vllm_exl3_dense-0.3.2-py3-none-any.whl` wheel:

```bash
git clone https://github.com/turboderp-org/exllamav3.git /tmp/exllamav3
git -C /tmp/exllamav3 checkout b1adc573f4bd0a64d440de05f3122d172334e348
TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=16 pip install --no-build-isolation --no-deps -e /tmp/exllamav3

# Download this checkpoint (includes the vllm-exl3-dense v0.3.2 wheel under plugin/)
hf download geudrik/Qwen3.8-27B-EXL3-3.00bpw-q4emb --local-dir ./Qwen3.8-27B-EXL3-3.00bpw-q4emb
pip install --no-build-isolation --no-deps ./Qwen3.8-27B-EXL3-3.00bpw-q4emb/plugin/vllm_exl3_dense-0.3.2-py3-none-any.whl
```

Launch the OpenAI-compatible `vllm` server at the full 262,144 context window with `MTP=k3`:

```bash
export VLLM_EXL3_ALLOW_EMBED_Q4=1
export VLLM_EXL3_QUALIFIED_MANIFEST=./Qwen3.8-27B-EXL3-3.00bpw-q4emb/qualified_routes.json
export VLLM_EXL3_RECEIPT_PATH=/tmp/vllm_exl3_route_receipt.json

python3 -m vllm.entrypoints.openai.api_server \
  --model ./Qwen3.8-27B-EXL3-3.00bpw-q4emb \
  --served-model-name qwen38-27b-exl3 \
  --quantization exl3_dense \
  --dtype float16 \
  --kv-cache-dtype fp8 \
  --language-model-only \
  --max-model-len 262144 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":3}' \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

For a 16 GiB workstation card, lower `--max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048`.

## License and attribution

Released under Apache-2.0. Base model weights derive from `Qwen/Qwen3.8-27B` (Apache-2.0) via `turboderp/Qwen3.8-27B-exl3` (Apache-2.0), and runtime linear ops wrap MIT-licensed `turboderp-org/exllamav3` (`b1adc573f4bd0a64d440de05f3122d172334e348`). See [`NOTICE`](NOTICE) for full license texts.
