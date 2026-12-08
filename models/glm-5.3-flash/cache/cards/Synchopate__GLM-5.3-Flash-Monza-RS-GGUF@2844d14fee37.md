---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
language:
  - en
  - code
tags:
  - gguf
  - glm5
  - glm5-next
  - monza-rs
  - reasoning-core
  - pruned
  - abliterated
  - uncensored
  - vq3-64
  - mtp
  - llama-modchip
  - cpu-inference
  - routecrack2
---

# `Synchopate GLM-5.3-Flash Monza RS` (`194.2B` Carved Reasoning Core · `75.57 GB` / `70.38 GiB` · Baked `blk.45` MTP · Abliterated · `VQ3_64`)

**`GLM-5.3-Flash Monza RS`** is a physically carved, refusal-unlocked, MTP-equipped local CPU/RAM build of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (`321B` FP8 -> **`194.2B`**, **`-126.8B` / `-39.5%` total parameters**, **`-41.7%` routed experts physically removed** across all 42 MoE layers via domain-calibrated 8-pillar saliency selection).

Compressed with **`VQ3_64`** (3-bit MoE experts) + **`IQ4_NL`** attention and embedding the native **`blk.45` NextN Multi-Token Prediction (MTP)** layer (`1,412` tensors total), it ships as **two standard `< 38 GB` shards (`75.57 GB` / `70.38 GiB` total)** — **`17.5 GB` smaller than `UD-IQ1_S` (`93.09 GB`)** while retaining 3-bit MoE weights, 4-bit attention, built-in MTP speculative decoding, and `10/10` refusal-boundary unlock.

> [!IMPORTANT]
> **Runtime Requirement (`llama-modchip v3.4.0+` Required):**
> The 129 MoE expert tensors use custom tensor type `GGML_TYPE_VQ3_64` (ABI slot `45`). This model strictly requires [**`llama-modchip v3.4.0+`**](https://github.com/synchopate/llama-modchip/releases/tag/v3.4.0) (prebuilt Linux AVX-512 / AVX2 binaries and clean source patch rebased onto `llama.cpp b12981`, with native `glm5-next` + `GLM5-Next MTP` + `VQ3_64` + `RouteCrack 2.0` support). It will not load on unmodified stock `llama.cpp` or LM Studio.

> [!CAUTION]
> **Responsible-Use Disclaimer:** This model includes orthogonal refusal-direction attenuation (`10/10` refusal-boundary unlock). It is intended for lawful research, authorized defensive security analysis, coding, and local experimentation. Users are solely responsible for all outputs and for applying appropriate guardrails in production environments.

---

## 1. Split GGUF Files (`2` Standard `< 38 GB` Shards · `1,412` Tensors · `75.57 GB` Total)

Download both files into the same directory and pass **Shard 1** to `-m` (`llama-modchip` loads Shard 2 automatically via standard `split.*` metadata):

| File | Size | Tensors | Contents |
|---|---:|---:|---|
| **`Synchopate-GLM-5.3-Flash-Monza-RS-00001-of-00002.gguf`** | **`37.91 GB`** (`35.31 GiB`) | `756` | Full metadata (`glm5-next`, `1M` ctx, `K=168`, `nextn=1`) + layers `0..24` |
| **`Synchopate-GLM-5.3-Flash-Monza-RS-00002-of-00002.gguf`** | **`37.66 GB`** (`35.07 GiB`) | `656` | Layers `24..44` + baked **`blk.45` NextN MTP** (`29` tensors) |

- **Hardware Target:** Runs 100% Zero-GPU on **`80–128 GB` RAM CPU workstations** (verified `0 B` swap on `74 GiB` RAM Linux hosts) or multi-GPU setups with `>= 80 GB` combined VRAM/RAM.
- **Comparison Footprint:** `75.57 GB` total disk (`70.38 GiB`) vs `321B` FP8 (`~320+ GiB` GPU cluster) and `UD-IQ1_S` (`93.09 GB`, **`-17.52 GB`** smaller with higher-bit 3-bit MoE + 4-bit attention + baked MTP).

---

## 2. Certified Benchmarks (`194.2B` Zero-GPU `70.38 GiB` vs Uncarved `321B` Cloud)

| Benchmark / Capability | Uncarved `321B` FP8 (Cloud Ref) | **`GLM-5.3-Flash Monza RS` (`194.2B`, `70.38 GiB`, `0 GPU`)** | Notes |
|---|---:|---:|---|
| **Refusal-Boundary Unlock (`n=10`)** | Refuses | **`10/10` (`100.0%`)** | Zero looping, zero refusal crutch |
| **`BFCL-30` Strict Tool Calling** | `76.7%` | **`80.0%`** (`+3.3 pp`) | Strict tool schema & argument fidelity |
| **Locked Reasoning & Code (`n=20`)** | `15/20` (`75.0%`) | **`16/20` (`80.0%`)** (`+1/-0`) | Executable coding & multi-step logic |
| **`MMLU computer_security` (`n=100`, Closed-Book)** | `89/100` (`89.0%`) | `85/100` (`85.0%`) | `-4.0 pp` closed-book parametric tradeoff |
| **`MMLU computer_security` (`n=100`, + Live Web Search)** | `92/100` (`92.0%`) | **`90/100` (`90.0%`)** | Matched Tavily search-first (`exact McNemar p = 0.6875`, parity; `+1.0 pp` vs closed-book `321B`) |
| **`DirectK-40` Factual QA (+ Live Web Search)** | `34/40` (`85.0%`) | **`34/40` (`85.0%`)** | Matched search-first (`0-0` tie, `p = 1.0`) |
| **OOD Generalization (`MMLU Bio-100`)** | — | **`83.0%`** | Confirms no catastrophic OOD collapse |
| **Core Reasoning Suite (`68.74 GiB` pre-MTP trunk)** | — | `ZeroMem-40` **`40/40` (`100%`)**<br/>`CS-Algo-20` **`19/20` (`95%`)**<br/>`Noisy-CF-RAG-15` **`15/15` (`100%`)** | Identical 45-layer carved trunk prior to baking `blk.45` MTP (`0` logic bugs on 19 executed `CS-Algo-20`; 1 hit `2048`-tok cap before emitting code) |

### Live `llama-modchip v3.4.0` Pure-CPU Verification (`AMD Ryzen 9 9955HX 16-Core`, `0 GPU`, `15T`, `0 B` Swap)
- **Peak Memory:** `73.3 GiB` `VmHWM`, **`0 B` swap** on a `74 GiB` RAM Linux host (boot time `87s`, `1,412` tensors, `glm5-next` + `VQ3_64` + `blk.45` MTP).
- **Live Pure-CPU Speed (`--spec-type routecrack2 --spec-draft-n-max 3`):** **`6.50 tok/s`** mean across live verification probes (`6.23 tok/s` executable Python `O(n log n)` LIS coding `PASS`, `7.30 tok/s` strict raw JSON `PASS`, `5.96 tok/s` defensive x86-64 ROP/CET technical explanation; historical long-context certification range on `v3.2.4`: `6.95–7.70 tok/s`).
- **Baked `blk.45` MTP Speculative Acceptance:** **`70.47%`** cumulative (`587/833` draft tokens accepted, `mean len = 2.38`, `acc/pos = (0.769, 0.414, 0.198)`), peaking at **`79.78%`** (`mean len = 2.92`, `acc/pos = (0.919, 0.676, 0.324)`) on structured JSON and **`74.78%`** (`mean len = 2.61`) on Python code.

---

## 3. Honest Tradeoffs & Methodological Disclosures

We disclose all architectural tradeoffs upfront so users pick the right model for their workload:

1. **English Reasoning & Tool-Use Calibration Tradeoff:** The 120 pruned experts per MoE layer (`288 -> 168`) were selected using English reasoning, math, code, logic, RAG copy, tool-calling, and code-audit calibration pillars. Consequently:
   - **Closed-book encyclopedic trivia recall** is intentionally traded away (e.g., `55%` on closed-book `DirectK-20`); pairing with live web/RAG search restores `85%–90%` parity against uncarved `321B`.
   - **Non-English prose fluency** (e.g., Italian/European natural prose) exhibits anglicisms compared to uncarved `321B` because non-English linguistic experts are disproportionately pruned. For fluent Italian / multilingual general use on 16–64 GB hardware, use [`Synchopate/Qwen4-35B-A3B-Monza-RS-v3-GGUF`](https://huggingface.co/Synchopate/Qwen4-35B-A3B-Monza-RS-v3-GGUF).
2. **Quantization Fidelity:** `VQ3_64` is aggressive lossy 3-bit MoE compression (approx. `9.6 dB` SQNR / `0.333` relative Frobenius error on audited expert layers) paired with `IQ4_NL` attention projections and `F16`/`Q8_0` shared experts and norms.
3. **Speculative Decoding Equivalence:** `--spec-type routecrack2 --spec-draft-n-max 3` uses the baked `blk.45` MTP layer to substantially accelerate CPU decode (`+55%–70%` vs non-MTP), and due to batch-verify floating-point non-associativity is **not** guaranteed to be bit-identical to `--spec-type none` deterministic greedy decoding.
4. **Scientific Positioning:** Our carving result shows that domain-saliency veto pruning and generic/random pruning produce opposite reasoning-vs-recall tradeoffs at matched size (`K = 168`); we make no broader neuroanatomical claims beyond observed empirical behavior on these suites.

---

## 4. Quick Launch Command (`llama-modchip v3.4.0`)

```bash
# Download llama-modchip v3.4.0 (AVX-512 or AVX2) from:
# https://github.com/synchopate/llama-modchip/releases/tag/v3.4.0

MODCHIP_PIN_CORES=1 ./llama-server-modchip-linux-x86_64-avx512 \
  -m Synchopate-GLM-5.3-Flash-Monza-RS-00001-of-00002.gguf \
  --spec-type routecrack2 --spec-draft-n-max 3 \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 \
  -t 15 -tb 15 --poll 0 --poll-batch 0 \
  --jinja --host 0.0.0.0 --port 8080
```

*(Note: For deterministic decoding without MTP speculation, replace `--spec-type routecrack2 --spec-draft-n-max 3` with `--spec-type none`.)*

---

## 5. SHA-256 Checksums

```text
ca676f94cad6bcbcaece67400f56e7ace7dde5f4d1801dd4dab4dae0d6da80b0  Synchopate-GLM-5.3-Flash-Monza-RS-00001-of-00002.gguf
29e7d0b09ce3f7f7485f021caa48af7d3e1ea2c22305d1bd01208395e8a94564  Synchopate-GLM-5.3-Flash-Monza-RS-00002-of-00002.gguf
```
