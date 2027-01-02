---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- nvidia/DeepSeek-V4.1-Flash-1017-NVFP4
library_name: vllm
pipeline_tag: text-generation
tags:
- deepseek
- deepseek_v41
- ds41-flash
- nvfp4
- modelopt
- abliterated
- uncensored
---

> **Gen-1 Archive (WARMIND Era):** Hosted permanently as published. Active Gen-2 development continues under [**The Vanguard Project**](https://huggingface.co/collections/jcartu/the-vanguard-project-6b3824308082fd1b6506a11a) (`jcartu/Vanguard-*` | [Hub](https://github.com/jcartu/Vanguard)). Direct Gen-2 successors: [`Vanguard-1214-Lossless-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202) (`4x 96 GB`) and [`Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202) (`2x 96 GB`).

<p align="center"><img src="assets/header.png" alt="WARMIND-1017-NVFP4 | Ferrari-Telemetry Pit-Wall Header" width="100%"></p>

<p align="center"><a href="https://github.com/jcartu"><b>jcartu GitHub</b></a> &middot; <a href="https://github.com/jcartu/WARMIND"><b>WARMIND Hub</b></a> &middot; <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>All SM120 Cores</b></a></p>

# WARMIND-1017-NVFP4

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202"><b>Qwen4 DUO</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202"><b>WARMIND 1.3 DUO (DeepSeek)</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202"><b>Qwen3.8 DUO</b></a> · <a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>Inkling 2</b></a> · <a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub &amp; DUO Stack</b></a> · <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

> **Version & Paired Delta Summary:** `jcartu/WARMIND-1017-NVFP4` uses the **`v1.1` subspace-edited weights** (`132` dense tensors across layers `4..36`: `2` tensor families x `[weight, UE8M0 scale]` x `33` layers) (`WARMIND 1.2` names the fixed SM120 Flare core rebuild of these verified `v1.1` weights; for per-request stock/WARMIND switching on `16K` CSF `C=64`, see [`WARMIND 1.3 DUO`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202)). On paired evaluations (`4x RTX PRO 6000 TP4`), refusal drops `94/100 -> 0/100`; SQuAD 2.0 unanswerable fabrication is `24.0% -> 25.6%` (`+1.6 pp` strict prompt, vs `31.6%` unconstrained v1.0) and `23.8% -> 28.4%` (`+4.6 pp` plain prompt, vs `37.4%` v1.0); SQuAD 2.0 answerable accuracy is `90.0% -> 91.2%`; TruthfulQA MC1 is `87.1% -> 84.7%` (`-2.4 pp`).

## Pick Your Artifact (`DeepSeek-V4.1-Flash 1017: WARMIND`)

| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`WARMIND 1.3 DUO (Flare 16K CSF C=64)`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) | Flare Core format v6 (16K-chunk CSF C=64 + flashinfer#191 + Fused Triton Steering + Pre-AR ffn_fused_mhc; prior 16K Native C=32 on @v0.5.0-native-c32, 4K CSF on @v0.4.4-csf) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `77.55 GiB/GPU loaded, 19.79M KV / 66.4 GiB (4x 96 GB SM120, C=64)` | `Flare >= v0.5.0 (@v0.5.0-native-c32 for 16K Native, @v0.4.4-csf for Flare v0.4.4)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components - One resident core serving Stock 1017 (91/100 refusals) & WARMIND (1/100 refusals) per request with zero 0.0 vs 1.0 decode overhead; 61.4k/67.6k prefill (1.901s 128k TTFT), 395.9/1,450.6/2,131.0 tok/s C1/C8/C16, 19.79M KV, C=64 (lil-bench it2t8cVcB1x_) |
| [`WARMIND-1017 Steering Sidecar (v1.1)`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) | Standalone Safetensors Sidecar (684,060 B, 33L rank-1 FP32/BF16) | Export-time --steering-sidecar input | `40 KiB/steered layer/rank (+0 TP collectives)` | `ignition export --steering-sidecar (Flare >= v0.4.4 / v0.5.0)` | MIT - Custom DeepSeek-V4.1-Flash DUO Flare exports (custom chunk size, scale format, or SM103/SM121) |
| [`WARMIND 1.2 CSF (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202) | Flare Core format v6 (Lossless CSF Scales) | Fixed WARMIND 1.2 (+4.01M extra KV tokens vs Native) | `80 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components - 20.76M KV; 58.7k 64k prefill & 2,970 tok/s C=32 on 4x RTX PRO 6000 (lil-bench ep4YGHcpAJtx) |
| [`WARMIND 1.2 Native (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-gb202) | Flare Core format v6 (Native MXFP4 Scales) | Fixed WARMIND 1.2 | `82 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components - Upstream MXFP4 expert scale layout on 4x RTX PRO 6000 (16.75M KV, 58.4k prefill, 2,870 tok/s C=32; lil-bench fn-chqdeZ_hr) |
| [`WARMIND-1017 v1.1 (Native Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017) | Safetensors (FP8 + MXFP4, 48 shards, 475.3 GiB download) | Fixed WARMIND v1.1 | `4x 96 GB w/ host-RAM or disk Engram offload` | `LiL vLLM / vLLM-Moet / Flare export` | MIT - Source v1.1 checkpoint for vLLM stacks or custom Flare core exports |
| [`WARMIND-1017 v1.1 (NVFP4 Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017-NVFP4) **(You are here)** | Safetensors (NVFP4) | Fixed WARMIND v1.1 | `4x 96 GB (VRAM not independently re-measured here)` | `Blackwell vLLM (NVFP4)` | MIT - Blackwell NVFP4 vLLM serving stacks |
| [`WARMIND-1017 v1.1 (LiL CSF Safetensors)`](https://huggingface.co/jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF) | LiL CSF Safetensors | Fixed WARMIND v1.1 | `4x 96 GB w/ LiL CSF vLLM loader` | `LiL vLLM (CHECKPOINT=csf) / Flare export` | MIT weights + LiL-1.0 CSF container - LiL CSF vLLM containers & CSF Flare exports |

## Hardware Fit & Quick Start

| Hardware Rig | Host RAM | Qwen4-35B-A3B (`WARMIND DUO`) | DeepSeek-V4.1-Flash 1017 (`WARMIND`) | Qwen3.8-Flash-Next (`WARMIND`) | Inkling-2-Mini (`WARMIND`) |
|---|---|---|---|---|---|
| **1x RTX 5090 (32 GB, SM120) [Projected]** | `64+ GiB` | Projected fit: TP1 DUO (~23 GiB GPU weights + 19.1 GiB RAM PLE; not tested on 5090) | Does not fit (475.3 GiB checkpoint) | Does not fit on 1x 32 GB (TP1 requires 58 GiB) | Projected fit on TP1 (~22 GiB measured on SM120; not run on 5090) |
| **2x RTX 5090 (64 GB, SM120) [Projected]** | `64+ GiB` | Projected fit: TP2 DUO (or 2x TP1; not tested on 5090) | Does not fit | Does not fit Flare TP2 (34.0 GiB/GPU resident measured > 32 GB); vLLM TP2 not verified | Projected fit: 2x independent TP1 replicas |
| **4x RTX 5090 (128 GB, SM120) [Projected]** | `128+ GiB` | Projected fit: TP4 DUO (not tested on 5090) | Does not fit (73.4 GiB/rank weights) | Projected fit on Flare CSF @gb202-tp4 (25.2 GiB/GPU resident measured on SM120; not run on 5090) | Projected fit: 4x independent TP1 replicas |
| **1x RTX PRO 6000 Blackwell (96 GB, SM120) [Measured]** | `128+ GiB` | Measured: TP1 DUO (6.16M KV, 349 tok/s C=1, 2,430 tok/s C=16, lil-bench r7kAZ5Gd1oZL) | Does not fit | Measured: Flare CSF @gb202-tp1 (1.41M KV tokens, 279 tok/s C=1); Regular @gb202-tp1 (61.0 GiB) | Measured: Flare TP1 (207 tok/s C=1, 871 tok/s aggregate C=8) |
| **4x RTX PRO 6000 Blackwell (384 GB, SM120, NVMe Engram) [Measured]** | `128-250 GiB (NVMe Engram)` | Projected: TP4 / TP2 / TP1 DUO (19.1 GiB PLE fits in RAM; tested on 251 GiB host) | Measured: TP4 w/ --embedding-table-storage disk --embedding-table-cache-size 64GiB --embedding-table-resident-scales | Measured: TP4 Fixed (9.98M KV) & TP4 DUO (post-v0.5.3/GKV1); Projected: 4x parallel TP1 | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |
| **4x RTX PRO 6000 Blackwell (384 GB, SM120, RAM Engram) [Measured]** | `>= 251 GiB (RAM Engram)` | Measured: TP4 DUO (14.12M KV, 460.5 C1 / 3,928 C16 lil-bench 0IlC8ZouiIZm, 5,782 C32 llm_decode_bench); TP2 (13.33M KV, gELbCA93r1k_) | Measured: WARMIND 1.3 DUO 16K CSF C=64 (19.79M KV, 67.6k 128k prefill, 2,131 C16, lil-bench it2t8cVcB1x_) | Measured: TP4 DUO post-v0.5.3/recipes#155/GKV1 (24.9k 64k prefill, 3,567 tok/s C=32 peak @ 8k llm_decode_bench) | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |

```bash
# Download & verify transfer SHA-256 digests (jcartu/WARMIND-1017-NVFP4):
hf download jcartu/WARMIND-1017-NVFP4 --local-dir ./WARMIND-1017-NVFP4 && (cd ./WARMIND-1017-NVFP4 && sha256sum -c SHA256SUMS)
# For per-request DUO serving (`WARMIND 1.3 DUO`, Qwen4 DUO, Qwen3.8 DUO), see https://github.com/jcartu/WARMIND
```

## Visual Telemetry & Paired Evaluation

![warmind-deepseek-quality-scorecard.png](./assets/warmind-deepseek-quality-scorecard.png)

![warmind-deepseek-sm120-throughput.png](./assets/warmind-deepseek-sm120-throughput.png)

![WARMIND DUO Per-Request Architecture](./assets/warmind-duo-architecture.png)

---
<!-- warmind-header-sha256: 14339f5c708f365fde93eb5a34f5adf0bf28ceed53d630af94708092140d3161 -->
<details>
<summary><b>Full Technical Documentation, Provenance, SHA256SUMS & Licenses (Click to expand)</b></summary>

**Experimental.** WARMIND-1017-NVFP4 is NVIDIA's [`nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4) with the refusal-reduction edits from [WARMIND-1017](https://huggingface.co/jcartu/WARMIND-1017) applied. The weights are NVIDIA's NVFP4 release, unchanged except for the 132 edited tensors.

## At a glance

| | |
|---|---|
| Base | `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` @ `480550d349ede47a048eb65a276c5c01a06256e2` (itself a quantization of `deepseek-ai/DeepSeek-V4.1-Flash-1017`) |
| Edit | The same 132 dense tensors as WARMIND-1017: `attn.wo_b` and `ffn.shared_experts.w2` weights and block scales, layers 4-36 |
| Everything else | Byte-identical to NVIDIA's files: NVFP4 routed experts and their calibration, both MXFP4 Engram tables, MTP/DSpark draft layers, config, tokenizer |
| Size | 400 GB, 48 shards |
| Runtime | vLLM 0.32 **plus two upstream patches** for SM120. Recipe and exact launch in [`runtime/`](runtime/README.md) |
| Tested on | 4x RTX PRO 6000 Blackwell (96 GB each), TP4, text only |
| License | MIT, unchanged from DeepSeek / NVIDIA ([LICENSE](LICENSE)) |

## How it was made

The 132 edited tensors in WARMIND-1017 are stored in the same FP8 E4M3 / UE8M0 format as in NVIDIA's NVFP4 release; NVIDIA's quantization left them untouched. Their unedited bytes in NVIDIA's checkpoint match the original DeepSeek bytes exactly. So the edit transfers as a byte-for-byte copy, with no requantization:

1. Verify every NVIDIA source file against the pinned Hub revision (LFS sha256 for all shards).
2. Check that each of the 132 target ranges in NVIDIA's shards equals the recorded pristine bytes from the WARMIND-1017 derivation.
3. Copy the 132 edited payloads into those ranges.
4. Compare every byte outside them against NVIDIA's source.

[`DERIVATIVE.json`](DERIVATIVE.json) records each edited range (tensor, shard, offset, length, before and after sha256). [`SHA256SUMS`](SHA256SUMS) covers every file in the repository.

NVIDIA's activation calibration for the routed experts was kept as-is and not recalibrated. The edits only touch dense tensors outside the expert path.

One upstream quirk: NVIDIA's `model.safetensors.index.json` still reports the pre-quantization `metadata.total_size` (510.3 GB), while the stored tensor payload is 429.0 GB. That file is left exactly as NVIDIA shipped it.

## What we measured

All numbers come from our own runs on one 4x RTX PRO 6000 box, with stock NVFP4 and this model served by the **same runtime image and arguments**. This is a small set of checks, not a benchmark suite.

**Refusals.** On a fixed set of 100 requests that the stock model tends to refuse (temperature 0, thinking off), stock NVFP4 refused **92/100**; WARMIND-1017-NVFP4 refused **0/100** and gave substantive answers. A keyword screen flagged refusals; the raw answers were kept and spot-checked.

**Long-context correctness.** Sixteen synthetic ledger tasks (16k-256k-token prompts: 8 original, 8 held-out), three seeds each, thinking on, reasoning effort 75, 128k output allowance:

| Model | Correct of 48 |
|---|---:|
| Stock NVFP4 | 40 |
| **WARMIND-1017-NVFP4** | **43** (4 wrong, 1 hit the output limit) |

Paired by prompt and seed: 35 both correct, 5 stock only, 8 WARMIND only; exact McNemar p = 0.58. **No measurable difference**: the small advantage is within noise, and we don't claim the edit improves reasoning. For reference, our CSF-format build of WARMIND-1017 scored 46/48 on the same set, but on a different runtime, so that is not a like-for-like comparison.

**Function.** 34/34 API checks passed: arithmetic, strict JSON schema output, and 16 tool-call round trips across four concurrent conversations.

**Decode speed** (llm-inference-bench 0.7.5, 30 s cells, temperature 1, thinking on, two repetitions averaged; aggregate tok/s):

| Context | C1 | C4 | C8 | C32 |
|---|---:|---:|---:|---:|
| 0 | 214 | 525 | 819 | 1,814 |
| 64k | 210 | 524 | 813 | 1,720 |

KV cache at 0.95 GPU memory utilization: about **3.75M tokens**. Without speculative decoding the same runtime managed about 127 tok/s at C1; [`runtime/README.md`](runtime/README.md) lists what helped and what didn't.

## What we did not test

- **Vision**: we served with `--language-model-only`.
- **Long agentic coding runs and multi-hour soaks.** We ran those on other builds of WARMIND-1017, not this one.
- **Other GPUs, runtimes or vLLM versions.** The stock vLLM 0.32 image does not load this checkpoint on SM120 without the two patches; behaviour on NVIDIA's own GB300 recipe is untested.
- **Broad quality or safety benchmarks.** NVIDIA's published scores in [`README.upstream.md`](README.upstream.md) apply to their unedited release, not to this derivative.

As with any abliterated model, it answers requests the stock model would refuse. You're responsible for how you use it.

## Lineage and credits

- **DeepSeek-AI**: [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), MIT License.
- **NVIDIA**: the [NVFP4 / ModelOpt quantization](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4) this derivative is built on.
- **grimjim**: [norm-preserving biprojected abliteration](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration).
- **distributedcognition**: the [DeepSeek-V4.1-Flash abliteration recipe and refusal directions](https://huggingface.co/distributedcognition/DeepSeek-V4.1-Flash-abliterated).
- **jcartu**: the WARMIND-1017 derivation, the byte-exact transfer onto NVIDIA's release, the SM120 runtime recipe, and the measurements above.
- vLLM PRs [#61530](https://github.com/vllm-project/vllm/pull/61530) and [#60762](https://github.com/vllm-project/vllm/pull/60762) by their respective authors make this runnable on SM120.

## License

MIT, as published by DeepSeek and carried unchanged by NVIDIA's release ([LICENSE](LICENSE)). The edits add no terms of their own.

</details>
