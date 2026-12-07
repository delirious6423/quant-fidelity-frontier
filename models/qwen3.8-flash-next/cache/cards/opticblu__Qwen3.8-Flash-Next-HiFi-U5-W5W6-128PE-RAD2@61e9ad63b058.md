---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: radiance
pipeline_tag: image-text-to-text
tags:
  - radiance
  - rocm
  - amd
  - rdna4
  - gfx1201
  - moe
  - iqr
  - u5-trellis
  - w5nl
  - w6nl
  - gptq
  - speculative-decoding
  - mtp
  - vision
  - qwen3.8
---

# Qwen3.8 Flash Next · HiFi

**U5 / W5NL + W6NL · 128 Protected BF16 Experts · RAD2**

High-fidelity local AI on AMD workstation GPUs.

A compressed version of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) designed to preserve the original model’s capabilities while substantially reducing its memory requirements. Built for the [Radiance](https://codeberg.org/StillDeadcode/radiance) inference engine, it supports three 32 GiB GPUs, or two with additional system RAM.

- **97.01%** assistant next-token agreement with BF16
- **+0.34%** assistant perplexity increase
- **135 tok/s** technical prose
- **189 tok/s** Python code
- **86.15 GiB** non-PLE model weights

*Decode speeds are measured median warm decoding with speculative decoding on three Radeon AI PRO R9700 GPUs.*

---

## Quick Start

1. **Obtain Radiance:** Get [Radiance](https://codeberg.org/StillDeadcode/radiance). *Compatibility note:* Tested live on `v2.5.0`- and `v2.6.0`-based Radiance builds carrying local deployment patches, including a workload-specific `RADIANCE_MTP_DISABLE_Q2` full-draft-head override on the benchmark host. Upstream `v2.5.0` and `v2.6.0` sources include all required container formats, kernels (`U5` trellis, `W5NL`, `W6NL`, `W4NL`, `U4`, `FP8`, `U2`), `kMaxProtected = 8`, uneven TP pools, and the BF16-trunk IQR bridge, though unmodified stock upstream release binaries (and the stock `u2` MTP draft-head serving path) were not separately live-tested.

2. **Download and verify the model:**

```sh
hf download opticblu/Qwen3.8-Flash-Next-HiFi-U5-W5W6-128PE-RAD2 \
  qwen3.8-flash-next-hifi-u5-w5w6-128pe.rad \
  qwen3.8-flash-next-hifi-u5-w5w6-128pe.rad.sha256 \
  --local-dir .
sha256sum -c qwen3.8-flash-next-hifi-u5-w5w6-128pe.rad.sha256
```

3. **Serve:** Save this as `radiance.yaml` (example for `3× 32 GiB` GPUs) and start the server with `radiance --config radiance.yaml`:

```yaml
server:
  host: 0.0.0.0
  port: 8000

models:
  qwen-flash:
    model: qwen3.8-flash-next-hifi-u5-w5w6-128pe.rad
    tp: 3
    tp-wire: exact
    max-num-seqs: 4
    max-model-len: 262144
    placement: expert_tiered
    host-pool-mib: 24576
    ngram-placement: disk
    vision-tower-placement: ram
    kv-cache-dtype: i8
    prefix-cache-mib: 10240
    checkpoint-slots: 80
    prefix-resume: nearest
    num-speculative-tokens: 3
    draft-hybrid: 'on'
    max-num-batched-tokens: 2048
```

- **Storage:** Keep the `.rad` file on fast NVMe (`95.37 GiB` is the disk-backed BF16 N-gram PLE table `blk.2.ple_ngram.weight` read via `ngram-placement: disk`).
- **2× 32 GiB GPUs (`TP=2`):** Set `tp: 2` and bump `host-pool-mib` (e.g. `32768`), since `86.15 GiB` of non-PLE weights plus KV cache and activations exceed `64 GiB` of VRAM.

---

## Specs & Eval Summary

| Item | Value |
|---|---|
| **Artifact** | `qwen3.8-flash-next-hifi-u5-w5w6-128pe.rad` (`RAD2`, `51,489` tensors, `4096 B` aligned) |
| **Total Size / SHA-256** | `181.52 GiB` (`194,909,851,648` bytes) / `bd9a0f6f5ab7662e726924e1e816873931d078e56564d0a4b02c5785212aef7a` |
| **Weight Split** | `86.15 GiB` non-PLE weights (incl. `1.44 GiB` MTP `blk.48` and `~0.8 GiB` vision tower) + `95.37 GiB` disk-backed BF16 PLE |
| **Quant Recipe** | `U5` trellis gate/up · `W5NL` (`L00–L35`) / `W6NL` (`L36–L47`) down · `128` BF16 protected experts (`31` layers) · BF16 trunk/vision/PLE · `W4NL`/`U4` MTP (`blk.48`) |
| **Modalities / Context** | Text + Vision (`language_model_only: 0`) + MTP depth-3 (`blk.48`) / `262,144` native context |
| **Assistant Slice (`55,757` pos)** | Mean KL `0.01529` · Median `0.00143` · Top-1 `97.01%` · PPL `40.98` vs. `40.84` BF16 (`1.0034×`, `+0.34%`) |
| **All Positions (`141,738` pos)** | Mean KL `0.03686` · Median `0.00221` · Top-1 `95.41%` · PPL `31.39` vs. `31.35` BF16 (`1.0010×`, `+0.10%`) |
| **Observed Decode (`3× R9700`, `TP=3`)** | `135.0 tok/s` prose (`45.4%` hybrid draft accept) / `189.0 tok/s` code (`77.1%` hybrid draft accept), `i8` KV, MTP `3` |

### Overall Fidelity vs. BF16 (`109` docs, `8` domains)

| Slice | Positions | Mean KL | Median KL | P95 KL | P99 KL | P99.9 KL | Max KL | Top-1 Agree | PPL vs. BF16 (Ratio) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Model-Written (Assistant)** | `55,757` | **`0.01529`** | **`0.00143`** | `0.0605` | `0.2408` | `1.0048` | `5.2525` | **`97.01%`** | `40.98` vs. `40.84` (`1.0034×`) |
| **All Positions** | `141,738` | `0.03686` | `0.00221` | `0.1012` | `0.6030` | `4.3231` | `16.7630` | `95.41%` | `31.39` vs. `31.35` (`1.0010×`) |

![Perplexity Retention and KL Quantiles](evaluation/bf16-perplexity-and-quantiles.png)

### Per-Domain Breakdown vs. BF16

**Assistant positions (`n = 55,757`, 7 chat domains):**

| Domain | Positions | Mean KL | Median KL | P99 KL | Top-1 Agree |
|---|---:|---:|---:|---:|---:|
| `agentic_tool` | `3,223` | `0.00665` | `0.00142` | `0.0964` | `98.11%` |
| `external_challenge` | `2,387` | `0.01074` | `0.00301` | `0.1028` | `97.40%` |
| `creative_writing` | `13,468` | `0.01118` | `0.00098` | `0.1735` | `97.68%` |
| `code_technical` | `9,777` | `0.01156` | `0.00053` | `0.2466` | `98.13%` |
| `math_reasoning` (`finance_instruct`) | `11,741` | `0.01312` | `0.00195` | `0.1721` | `96.85%` |
| `long_context` | `2,494` | `0.01855` | `0.00231` | `0.3192` | `97.83%` |
| `conversational` | `12,667` | `0.02699` | `0.00298` | `0.4071` | `95.08%` |

**8th domain — raw text (All Positions, no assistant turns):**

| Domain | Positions | Mean KL | Median KL | P99 KL | Top-1 Agree | PPL vs. BF16 (Ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `multilingual` (DE/JA/ZH Wikipedia) | `13,872` | `0.01533` | `0.00399` | `0.1669` | `95.22%` | `5.56` vs. `5.57` (`0.9983×`) |

![Per-Domain Fidelity vs. BF16](evaluation/bf16-fidelity-by-domain.png)

![Observed Single-Stream Warm Decode](evaluation/observed-decode-speed.png)

---

<details>
<summary>Evaluation methodology & technical notes</summary>

### Quantization & Calibration Details

High-precision mixed-precision **RAD2** build of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`qwen4exp`) for [Radiance](https://codeberg.org/StillDeadcode/radiance). It keeps the entire non-routed trunk, vision tower, N-gram PLE table, and **128** Hessian-selected routed experts in **BF16**, quantizing the remaining routed experts to `U5` trellis (gate/up) and `W5NL`/`W6NL` (down) with a freshly calibrated **MTP (`blk.48`)** head.

Full recipe: [`qwen3.8-flash-next-hifi-u5-w5w6-128pe.recipe`](./qwen3.8-flash-next-hifi-u5-w5w6-128pe.recipe)

- **Routed Experts — Gate & Up (`L00–L47`, non-protected):** `U5` 5-bit MAD trellis GPTQ (`codes=u5 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128 damp=0.01 tcq_gain=1.16 tcq_order=1`).
- **Routed Experts — Down (`L00–L35`, non-protected):** `W5NL64A8H` 5-bit non-linear codebook GPTQ (`table=w5nl group=64 scale=fp8_e4m3 scale2=f32 block2=*x* scale2_value=0.0001220703125 transform=fwht128 rule=search cd=3`).
- **Routed Experts — Down (`L36–L47`, non-protected):** `W6NL64A8H` 6-bit non-linear codebook GPTQ (`table=w6nl`, same parameters, `cd=3`).
- **Protected BF16 Routed Experts (`128` experts across `31` layers):** Both `gate_up` and `down` kept in `BF16` (`2–8` experts per protected layer).
- **Trunk, Attention/QSA, DeltaNet, Shared Experts, HyperConnections, `lm_head`, Vision, N-gram PLE:** Kept in `BF16`.
- **MTP Speculative Layer (`blk.48`):** `W4NL64A8H` (`cd=3`) routed experts, `U4` MAD trellis attention/shared `gate_up`, `fp8_e4m3` (`group=128`) projections, and `u2` RTN (`zero=u8 group=128 scale=f16`) draft head.
- **Calibration:** Layers `L00–L35` (except `L04`) and `L47` were calibrated on `5.15M` multi-domain BF16 Hessians (`4.64M` balanced chat/creative/agentic/code/reasoning/long-context/multilingual + `513K` StackExchange). Layers `L04` and `L36–L46` (plus the `128`-expert Hessian selection) used an extended `7.06M` corpus adding `1.91M` STEM/math/code/reasoning tokens. The MTP layer (`blk.48`) was calibrated separately on `~961K` captured rows/rank (`961,862` attention / `961,265` expert-history rows per rank) from a `1.00M`-token (`1,000,117` tokens) live BF16 speculative-serving corpus.

### KL / Perplexity Scoring Setup

- **Held-out corpus & independence:** `109` documents across `8` domains (`141,847` total tokens), yielding `141,738` scored next-token positions (`141,847 - 109`, as each document's final token has no target next token). Exact document-level disjointness against all calibration splits (`train`, StackExchange, STEM, and MTP) was verified (`0 / 109` shared documents); passage-level / n-gram overlap and shared upstream web sources were not audited.
- **Grouped forward KL (`top-512 + tail`):** Teacher-forced per-position grouped forward KL `KL(P_BF16 || Q_quant)` in nats over the BF16 reference's exact top-512 tokens (`fp32` log-probabilities) plus one lumped tail bucket holding all remaining probability mass outside top-512 (summed in `fp64` over the `248,320`-token vocabulary). By the data-processing inequality, this grouped metric is a lower bound on full-vocabulary KL divergence. Recorded on BF16 (`tp: 2`) and scored on the quantized container (`tp: 3`) over the identical token stream (`tp-wire: exact`, `kv-cache-dtype: bf16`, `deterministic: true`, `num-speculative-tokens: 0`).
- **Top-1 & Perplexity:** Exact argmax match rate vs. BF16; perplexity computed as `exp(mean NLL)` over ground-truth corpus next tokens (`PPL ratio = quant / BF16`).
- **Slice definitions:** `Model-Written (Assistant)` (`55,757` positions across `7` chat domains) masks to assistant tokens starting after the `<|im_start|>assistant\n` header through each turn's closing `<|im_end|>` stop token (`147` stop-token target positions included), excluding `<tool_response>...</tool_response>` spans. Excluding those `147` `<|im_end|>` stop targets yields `55,610` positions (`0.01533` mean KL, `41.37` vs. `41.23` BF16 PPL). The 8th domain (`multilingual`, `5` raw Wikipedia documents in DE/JA/ZH, `13,872` positions) has no chat assistant turns and is included in `All Positions`. `math_reasoning` consists of `35` `finance_instruct` quantitative reasoning transcripts.

### Engine Compatibility & Decode Benchmark Caveats

- **Radiance builds:** Tested live on `v2.5.0`- and `v2.6.0`-based Radiance builds carrying local deployment patches, including a workload-specific `RADIANCE_MTP_DISABLE_Q2` full-draft-head override on the benchmark host. Upstream `v2.5.0` and `v2.6.0` sources include all required container formats, kernels (`U5` trellis, `W5NL`, `W6NL`, `W4NL`, `U4`, `FP8`, `U2`), `kMaxProtected = 8`, uneven TP pools, and the BF16-trunk IQR bridge; unmodified stock upstream release binaries (and the stock `u2` MTP draft-head serving path) were not separately live-tested.
- **Memory footprint:** `86.15 GiB` covers non-PLE weights only; live serving also requires VRAM for KV cache, activations, and scratch buffers.
- **Decode benchmark setup:** Measured on `3× AMD Radeon AI PRO R9700` (`TP=3`, `tp-wire: exact`, `kv-cache-dtype: i8`, `num-speculative-tokens: 3`, `draft-hybrid: on`, `v2.6.0`-based build running the local `RADIANCE_MTP_DISABLE_Q2` full-draft-head override rather than the stock `u2` draft-head serving path, with a co-resident embedding model on card 0) across `5` warm runs following `1` warmup (`max_tokens=256`, `temperature=0`, `seed=41`, `reasoning_effort=none`, bit-identical outputs across repeats). The BF16 N-gram PLE table was backed by Intel Optane DC NVMe storage during inference benchmarks. Because `draft-hybrid: on` combines MTP and prompt-lookup proposals, acceptance figures reflect aggregated hybrid draft acceptance:
  - **Technical prose (`256` tokens):** `135.0 tok/s` median (`134.8–135.1 tok/s`), `45.4%` hybrid draft acceptance (`147 / 324`), median TTFT `39.2 ms`.
  - **Python code (`256` tokens):** `189.0 tok/s` median (`188.7–189.2 tok/s`), `77.1%` hybrid draft acceptance (`178 / 231`), median TTFT `39.4 ms`.

</details>

---

## Files & License

| File | Description |
|---|---|
| `qwen3.8-flash-next-hifi-u5-w5w6-128pe.rad` | Quantized `RAD2` container (`181.52 GiB`) |
| [`qwen3.8-flash-next-hifi-u5-w5w6-128pe.rad.sha256`](./qwen3.8-flash-next-hifi-u5-w5w6-128pe.rad.sha256) | SHA-256 checksum for the `.rad` container |
| [`qwen3.8-flash-next-hifi-u5-w5w6-128pe.recipe`](./qwen3.8-flash-next-hifi-u5-w5w6-128pe.recipe) | `rad-convert` quantization recipe (`162` rules) |
| [`evaluation/kld-vs-bf16.json`](./evaluation/kld-vs-bf16.json) | Raw per-document KLD output vs. BF16 reference |
| [`evaluation/kld-eval-manifest.json`](./evaluation/kld-eval-manifest.json) | Evaluation corpus bucket breakdown (`109` docs, `141,847` tokens) |
| [`evaluation/rad-info.txt`](./evaluation/rad-info.txt) | `rad-info` container layout, encodings, and metadata dump |
| [`evaluation/bf16-fidelity-by-domain.png`](./evaluation/bf16-fidelity-by-domain.png) | Per-domain top-1 agreement and KL divergence chart |
| [`evaluation/bf16-perplexity-and-quantiles.png`](./evaluation/bf16-perplexity-and-quantiles.png) | Perplexity retention and KL quantile chart |
| [`evaluation/observed-decode-speed.png`](./evaluation/observed-decode-speed.png) | Observed warm decode speed chart |
| [`LICENSE`](./LICENSE) | Qwen Community License 1.0 (from `Qwen/Qwen3.8-Flash-Next`) |
| [`LICENSE-RADIANCE`](./LICENSE-RADIANCE) / [`NOTICE-RADIANCE`](./NOTICE-RADIANCE) | Apache-2.0 license and notices for Radiance tooling |

- **Model Weights:** Derived from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) under the **Qwen Community License 1.0** ([`LICENSE`](./LICENSE)). Review its commercial Model-as-a-Service and AI Work Assistant provisions before commercial deployment.
- **Radiance Tooling & Notices:** Apache-2.0 ([`LICENSE-RADIANCE`](./LICENSE-RADIANCE), [`NOTICE-RADIANCE`](./NOTICE-RADIANCE)).
