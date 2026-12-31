---
license: mit
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash-1017
  - Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - hyperflare
  - flare
  - gb10
  - dgx-spark
  - sm121
  - exl3
  - deepseek
  - moe
  - multimodal
---

# DeepSeek-V4.1-Flash (EXL3 EAQ v1 · 2.90 bpw) — Native Hyperflare Core for 2× NVIDIA DGX Spark (GB10, SM121, TP=2)

A prepared, signed [Hyperflare (`flare`)](https://github.com/NVIDIA/hyperflare-inference) tensor-parallel (`TP=2`) runtime core for **2× NVIDIA DGX Spark (GB10, `sm_121`, 121.6 GiB unified memory per host)** built from [Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) combined with the original unquantized Engram embedding tables from [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`1bae0e10`).

Serving requires only the native `flare` binary (no Python runtime, no model recipe, and no recompilation on the serving hosts).

> **Important expectations up front:**
> 1. **This is a 2.90 bpw EXL3 quantization, not lossless native FP8/MXFP4.** Expect a measurable quality reduction relative to the unquantized checkpoint, especially on harder reasoning and knowledge tasks. See [Quality & Numerical Fidelity](#quality--numerical-fidelity) below.
> 2. **Put this core on internal NVMe on BOTH DGX Sparks, not on an external USB SSD.** Each Spark stores `~198 GiB` (`103 GiB` weights + `95 GiB` disk-backed Engram shard) and issues tens of thousands of random 4 KiB Engram disk reads per decode batch. See [Storage: Internal NVMe vs External USB SSD](#storage-internal-nvme-vs-external-usb-ssd).

---

## Core Summary

| Property | Value |
|---|---|
| Target hardware | **2× NVIDIA DGX Spark (GB10, `sm_121`)**, TP=2 over ConnectX-7 RoCEv2 |
| Base model | `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`1bae0e10`) |
| Quantized weight source | `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` (EXL3 `mul1`, `out_scales=always`) |
| Context length | `1,048,576` tokens |
| Max concurrency | `8` concurrent requests (`prefill_chunk = 2,048`) |
| Modalities | Text + Vision (`image_concurrency = 1`, native vision tower) |
| Speculative decoding | **DSpark (`draft_tokens = 7`, adaptive verification)** + **`--mtp-draft-tokens 0`** graphs included |
| Fixed device allocation | **`103.37 GiB` per Spark** (`108.25 GiB` loaded at runtime including graphs/state) |
| Live KV cache capacity (2× 121.6 GiB Spark) | **`5,082,624` KV tokens** (`4.2 GiB`, `39,708` pages, `1,202` shared prefix snapshot slots, `4 GiB` OS reserve) |
| Repository total size | **`395 GiB`** (`102.6 GiB` rank 0 + `102.6 GiB` rank 1 + `188.8 GiB` rank-sharded Engram) |
| Per-Spark disk footprint | **`~198 GiB` per Spark** (`~103 GiB` rank weights + `~95 GiB` rank Engram shard) |
| Captured CUDA graphs | `137` graphs (`8,513` kernels, autotuned with `--autotune-effort default` on SM121) |
| Publisher namespace | `aliasocracy` |
| Signing key SHA-256 fingerprint | `4a67923aeb2ea39f682502b8e462eed9fc3b23545bf830c8879661708c7101d3` |
| License | MIT |

---

## Measured Performance (2× DGX Spark GB10, Internal NVMe, 2-Rail CX7 RoCEv2)

All numbers below were measured on two stock NVIDIA DGX Sparks connected directly via dual-rail ConnectX-7 200GbE RoCEv2 (`rocep1s0f0`, `roceP2p1s0f0`), with **both ranks serving 100% from internal NVMe** (`/dev/nvme0n1p2`), `4 GiB` memory reserve, default `1,024 MiB` Engram row cache with lookahead prefetch, and unique non-cached prompts (`256` output tokens per request for decode; `16` output tokens for cold prefill).

### Cold Prefill Throughput (Unique Non-Cached Prompts)

| Prompt Length | DSpark (`draft_tokens=7`) | No-MTP (`--mtp-draft-tokens 0`) |
|---:|---:|---:|
| ~5,000 tokens (`4,915–5,062`) | **`3,089 tok/s`** (`1.64 s` TTFT) | `3,050 tok/s` (`1.61 s` TTFT) |
| ~20,000 tokens (`19,511–20,097`) | **`3,733 tok/s`** (`5.38 s` TTFT) | `3,755 tok/s` (`5.20 s` TTFT) |
| ~80,000 tokens (`77,865–80,206`) | **`3,880 tok/s`** (`20.67 s` TTFT) | `3,850 tok/s` (`20.22 s` TTFT) |

### Sustained Decode Throughput (Unique Prompts, 256 Output Tokens/Request)

| Concurrency | DSpark Per-Req | DSpark Aggregate | DSpark Acceptance | No-MTP Per-Req | No-MTP Aggregate |
|---:|---:|---:|---|---:|---:|
| **`C = 1`** | **`49.0 tok/s`** | **`49.1 tok/s`** | `2.74 tok/round` (`76.3%` depth-1) | `29.8 tok/s` | `29.9 tok/s` |
| **`C = 4`** | **`21.9 tok/s`** | **`78.9 tok/s`** | `2.33 tok/round` (`70.4%` depth-1) | `18.9 tok/s` | `75.7 tok/s` |
| **`C = 8`** | **`14.8 tok/s`** | **`110.6 tok/s`** | `2.26 tok/round` (`67.7%` depth-1) | `13.2 tok/s` | `106.1 tok/s` |

### Startup & Memory Profile

- **Warm startup (core staged on both Sparks' internal NVMe):** **`18.0 s`** total (`102.6 GiB` weights loaded at `~4.4 GiB/s`).
- **First-time multi-host distribution over CX7:** `~5.4 min` (`~198 GiB` rank-1 closure streamed and verified to rank 1's NVMe cache).
- **Live memory per Spark:** `108.25 GiB` loaded (`103.4 GiB` weights + state + `4.2 GiB` KV cache for `5,082,624` KV tokens), leaving `~3.8–4.1 GiB` `MemAvailable` OS headroom.

---

## Quality & Numerical Fidelity

Be transparent with yourself about what 2.90 bpw buys and what it costs:

1. **Bit-width allocation in the source EXL3 checkpoint (`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`):**
   - Routed MoE experts: **3-bit (`K=3`)** on 35 layers (`layers.0–17`, `layers.23–39`), **2-bit (`K=2`)** on 5 layers (`layers.18–22`).
   - DSpark / MTP layers (`mtp.0–2`): **4-bit (`K=4`)** routed experts and dense layers.
   - Attention projections: **5-bit**; shared experts: **4–5-bit**; DSA indexer `wk`: **8-bit**; LM head: **6-bit**; vision tower: **native**; Engram embedding tables: **unquantized original base shards** (`188.8 GiB`).
2. **Upstream quantization fidelity (`Mia-AiLab` EAQ v1 report vs original `1bae0e10` weights):**
   - Teacher-forced next-token fidelity across 100 short-context conversations (`89,880` scored assistant tokens, full 129,280 vocab): **KL = `0.0137` nats `[0.0115, 0.0165]`**, **Top-1 agreement = `96.6%` `[96.2%, 96.9%]`**.
   - As `Mia-AiLab` notes, 2.90 bpw EXL3 is **not** a drop-in equivalent to full FP8/MXFP4—particularly on the five 2-bit routed layers (`layers.18–22`), subtle reasoning and hard knowledge benchmarks (such as GPQA Diamond) will score lower than native precision.
3. **Hyperflare conversion fidelity (verified during export development on GB10):**
   - **Routed MoE experts (all 40 main + 3 MTP layers):** Executed natively in `b12x` W4A16 Trellis `mul1` without requantization (`cos = 0.9999986` against the independent PyTorch EXL3 `mul1` reference).
   - **Dense EXL3 projections:** Dequantized from EXL3 `mul1` into MXFP8/BF16 during export (`cos >= 0.9997` against the FP32 dequantized EXL3 weights).
4. **Live serving smoke checks on this exact exported core (2× GB10 NVMe, `temperature=0.0`):**
   - **Multi-step math reasoning** (relative-velocity train problem): **PASS** (`11:13`)
   - **Coding** (Dijkstra shortest path with path reconstruction, extracted and executed against unit assertions): **PASS**
   - **OpenAI Tool Calling** (`get_weather` structured JSON schema): **PASS** (`{"city": "Tokyo", "unit": "celsius"}`)
   - **Long-context Needle-in-a-Haystack** (`60,615` prompt tokens): **PASS** (`VORTEX-749281` verbatim)
   - **Multimodal Vision** (`64×64` PNG input): **PASS** (correctly identified solid red image)
   - *Limitation:* These five checks verify end-to-end serving coherence, tool-calling syntax, long-context recall, and vision wiring; full downstream academic benchmarks (GPQA Diamond, AIME, LiveCodeBench, SWE-bench) have **not** been run on this core yet.

---

## Storage: Internal NVMe vs External USB SSD

DeepSeek-V4.1-Flash uses `188.8 GiB` of disk-backed Engram embedding tables. In this `TP=2` core, Engram is **sharded 50/50 across the two hosts**:
- **Rank 0** requires `~198 GiB` (`102.6 GiB` weights + `95 GiB` `engram-{0,1}-shard-0`).
- **Rank 1** requires `~198 GiB` (`102.6 GiB` weights + `95 GiB` `engram-{0,1}-shard-1`).

During live qualification on internal NVMe (`1,024 MiB` row cache + lookahead prefetch), Prometheus counters recorded:

| Concurrency (256 output tok/req) | Async Engram Disk Reads | Disk Bytes Read | Background Disk Wait | **Exposed GPU Readiness Wait** |
|---:|---:|---:|---:|---:|
| `C = 1` | `17,024` reads | `69.7 MB` | `167.6 ms` | **`1.74 ms` (`0.03%` of decode)** |
| `C = 4` | `57,897` reads | `237.2 MB` | `489.9 ms` | **`3.76 ms` (`0.025%` of decode)** |
| `C = 8` | `111,715` reads | `457.7 MB` | `872.8 ms` | **`13.05 ms` (`0.06%` of decode)** |

- **On internal NVMe:** Async I/O completely hides Engram reads (`<= 0.06%` exposed GPU wait even at `C = 8`).
- **On an external USB SSD:** Random 4 KiB read latency and queue-depth IOPS are an order of magnitude worse than internal PCIe NVMe. Because Engram issues `17K–112K` small random reads per batch, serving from an external USB SSD (or NFS/SMB) will stall GPU replay and significantly lower decode tok/s and increase tail latency. **Always store your Flare `--core-cache` on internal NVMe on both DGX Sparks.** (Using an external USB SSD only for cold archival or source checkpoints is fine.)

---

## Quick Start

Requires a current [Hyperflare (`flare`)](https://github.com/NVIDIA/hyperflare-inference) build supporting payload format v2 and `sm_121`. Ensure both DGX Sparks have at least **`210 GiB` free on internal NVMe** (`--core-cache`).

### Option 1: Direct 2-Host `flare run` (Manual Rendezvous over CX7)

On **Spark 0 (Rank 0)** — replace `192.168.100.10` with Rank 0's CX7 IP:
```sh
flare run aliasocracy/DeepSeek-V4.1-Flash-EXL3-2.9bpw-Flare-GB10-TP2 \
  --rendezvous 192.168.100.10:29700 --rank 0 --gpus 0 \
  --host 0.0.0.0 --port 8000
```

On **Spark 1 (Rank 1)**:
```sh
flare run \
  --rendezvous 192.168.100.10:29700 --rank 1 --gpus 0
```

On first use, `flare` fetches `publisher.json` from this repository, verifies the Ed25519 signature (`4a67923aeb2ea39f682502b8e462eed9fc3b23545bf830c8879661708c7101d3`), and prompts you to type `aliasocracy` to import the public profile and accept execution. Rank 0 then streams only Rank 1's `~198 GiB` closure over CX7 to Rank 1's cache.

### Option 2: Pre-Download Per Rank (Saves Disk Space on Spark 0)

If you want each Spark to download only its own `~198 GiB` rank closure directly from Hugging Face:
```sh
# On Spark 0:
flare download aliasocracy/DeepSeek-V4.1-Flash-EXL3-2.9bpw-Flare-GB10-TP2 --tensor-parallel 2 --rank 0
# On Spark 1:
flare download aliasocracy/DeepSeek-V4.1-Flash-EXL3-2.9bpw-Flare-GB10-TP2 --tensor-parallel 2 --rank 1
```
Then pass `--prestaged` to `flare run` on both hosts.

### Option 3: Disable Speculative Decoding (`--mtp-draft-tokens 0`)

No-MTP graphs are included in this core; pass `--mtp-draft-tokens 0` on both ranks if you prefer non-speculative decoding.

---

## Credits

- **Base model:** [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT)
- **EXL3 EAQ v1 2.9 bpw quantization:** [Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw)
- **Runtime & preparation stack:** [Hyperflare (`NVIDIA/hyperflare-inference`)](https://github.com/NVIDIA/hyperflare-inference), [hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes), and [b12x / flashinfer](https://github.com/local-inference-lab/flashinfer)
