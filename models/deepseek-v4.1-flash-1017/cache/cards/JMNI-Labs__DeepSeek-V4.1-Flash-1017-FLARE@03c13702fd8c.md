---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
license: mit
pipeline_tag: image-text-to-text
tags:
- flare
- hyperflare
- deepseek
- mxfp4
- gb10
- dgx-spark
- tensor-parallel
---

# DeepSeek-V4.1-Flash-1017 on DGX Sparks — FLARE TP4 (with TP3 and TP6 options)

Ready-to-run [hyperflare](https://github.com/NVIDIA/hyperflare-inference) packages of the
official `deepseek-ai/DeepSeek-V4.1-Flash-1017` for GB10 (DGX Spark / ASUS GX10, SM121,
RoCE), exported with **row-sharded prefill and row-sharded prefill attention**:

| Branch | Hosts | Package | Size | Prefill chunk | Image conc. | Exported |
|---|---:|---|---:|---:|---:|---|
| [`gb10-tp4`](../../tree/gb10-tp4) **(recommended)** | 4 | `gb10-tp4-202612010555` | 483 GiB | 8,192 | 4 | 2026-12-01 |
| [`gb10-tp3`](../../tree/gb10-tp3) *(3-node option)* | 3 | `gb10-tp3-202611301245` | 478 GiB | 6,144 | 4 | 2026-11-30 |
| [`gb10-tp6`](../../tree/gb10-tp6) *(6-node option)* | 6 | `gb10-tp6-202611142318` | 491 GB | 12,288 | — | 2026-11-14 |

**TP4 (`gb10-tp4`) is the primary, recommended target.** Exported on 2026-12-01 with
**`--mtp-only --speculative-token-capacity 192 --speculative-graph-budget 80`** (`151`
graphs, `74.74–74.76 GiB` fixed GPU/rank), RoCE `--row-shard-prefill --row-shard-attention`,
`--draft-head-quantization nvfp4`, and `--vocabulary-parallel-sampling`. Served at
`--mtp-adaptive-verification-alpha 1.0` over local 200G fabric at the 2350 MHz GPU cap, it
reaches **`547.3 tok/s` at `8K × C32`**, **`356.9 / 355.7 tok/s` at `64K / 128K × C16`**
(`349.0` 6-ctx mean, zero 128K drop-off), **`252.4` peak (`245.7` mean) at C8**, **`182.5`
peak (`177.5` mean) at C4**, **`124.8` peak (`120.8` mean) at C2**, **`78.6` (`128K`) /
`75.4` mean at C1**, **`tetris_bench` `128.17` avg / `134.49` high / `127.17` median**
(`239.3` Wave 4 aggregate), **Coding Peak `118.6` med / `119.9` mean / `126.1` max** at
`α=1.0` (`124.5` med / `126.2` max at `α=0.75`), prefill up to **`11,385 tok/s` at 128K**
and **`9,996 tok/s` (`0.82 s`) at 8K**, **`2.833 s` cold 32K needle PASS**, **`24/24`
`0.0000` KL determinism**, and teacher-forced NLL **−1.4525** vs **−1.4557** reference.

> **2026-12-07 runtime update (`hyperflare v0.6.2+`):** The `2026-12-01` signed core runs
> drop-in on `hyperflare` `v0.6.2+` (`main` `4a1a5cc` or later; no re-export required).
> In matched same-day A/B testing on four GB10s (`MTP-5`, `α=1.0`, `2350 MHz`), upgrading
> the runtime alone improves **`C32` (`+2.8%`)**, **`5× Coding Peak` (`+2.8%`)**, and
> **`0 × C16` (`+3.0%`)**, expands shared prefix-cache snapshot capacity **`2.47×`**
> (`7,444` vs `3,013` slots at `--memory-limit=-8GiB`; `36.21M` KV tokens at
> `--memory-limit=-4GiB`), and brings `#685` streaming DSML tool-call integrity, `#814`
> string stops with structured outputs/tool grammars, and (with `#576`) GB10 Cortex-X925
> P-core pinning. A full re-export on current `v0.6.2+` regressed ~4–6% on `b=1..32`
> decode, so pairing this `2026-12-01` core with the `v0.6.2+` runtime remains the
> recommended configuration.

**TP3 (`gb10-tp3`) is a full-feature three-node option** for clusters with 3× GB10 hosts,
built on the same 2026-11-30 SM121 stack plus SM121 RoCE TP3 support
(`NVIDIA/hyperflare-inference#635`, `NVIDIA/hyperflare-inference#641`, and
`local-inference-lab/hyperflare-recipes#103`) with **6,144-token prefill chunks**,
**`--row-shard-prefill --row-shard-attention`**, **`--vocabulary-parallel-sampling`**, and
**`--image-concurrency 4`**. It reaches **8,999 tok/s (14.28 s) at 128K prefill** and
**8,983 tok/s (7.17 s) at 64K** (`81.8%` of 4-node TP4 prefill on `75%` of the hardware),
**3.495 s (8,747 tok/s) cold 32K needle PASS**, **263.1 tok/s avg (268.0 peak) at C16**
and **55.1 tok/s at C1** (`42.53 ms/rd`), and **86.7 median / 91.1 max tok/s Coding Peak**.
KV cache is sized dynamically at load time via `--memory-limit` (~1.18M KV tokens per GiB):
**3.87M KV tokens** (`3.3 GiB`) measured with `--memory-limit=-8GiB`, scaling up to
**~8.6M–9.8M KV tokens** at `--memory-limit=-4GiB` / `-3GiB` on dedicated headless GB10
hosts (no re-export required).

**TP6 (`gb10-tp6`)** remains available as an optional six-node package (12,288-token prefill
chunk, Engram in RAM). `main` holds this card, the license, and the recipe (`recipe/`). The
abliterated variant (jcartu's WARMIND-1017 v1.1) is a separate, gated repository:
[`JMNI-Labs/DeepSeek-V4.1-Flash-1017-abliterated-FLARE`](https://huggingface.co/JMNI-Labs/DeepSeek-V4.1-Flash-1017-abliterated-FLARE).

## Credits

This repository packages upstream work for GB10 clusters:

- **DeepSeek-AI** for `DeepSeek-V4.1-Flash-1017` (MIT).
- **NVIDIA and the Hyperflare / FlashInfer contributors** for
  [hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference),
  [hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes), and
  [FlashInfer `b12x`](https://github.com/local-inference-lab/flashinfer).
- **Local Inference Lab** for CSF expert-scale compression, NVFP4 draft head quantization,
  and the reference
  [`DeepSeek-V4.1-Flash-1017-FLARE@gb10`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/tree/gb10)
  packaging that these builds follow.

## Results (GB10, one 200G link per host through a switch, RoCE, 2350 MHz GPU ceiling)

LIL Bench `0.8.0` (`v0.9.1` tag for 2026-11-25/27/30 and 2026-12-01 TP4 & TP3; `0.7.7` for earlier
2026-11-14 runs), temperature 1, 2,048-token outputs, 20 s cells, MTP up to five drafts with
adaptive verification (`alpha 1.0` for 2026-12-01 on `#644`; `alpha 0.75` for earlier runs). Aggregate decode tok/s. Each cell is one stochastic 20 s
run; differences of 5–10% between neighbouring cells are within run-to-run noise.

### TP4 — 2026-12-01 package (`gb10-tp4-202612010555`, primary)

Full 30-cell LIL Bench `0.8.0` grid (`0, 8K, 16K, 32K, 64K, 128K` × `C1, C2, C4, C8, C16`)
plus `C32`, standalone prefill, `5× Coding Peak`, `abbench.py`, and `tetris_bench.py`
measured post-reboot on four GB10s (`Sparks-4`, `--memory-limit=-8GiB`,
`--mtp-adaptive-verification-alpha 1.0`, `--embedding-table-workers 4`,
`--scheduler-checkpoint-extra-work-fraction 0`, `hyperflare-inference` `571a447` + `WFET` +
`de6ccbd2`) from a local 200G-fabric client (`<0.2 ms` RTT): **0 errors, 0 exact-loop
detections, and 0 GPU throttles across `1,624` 4-node telemetry samples**.

| TP4 (`gb10-tp4-202612010555`, full LIL `0.8.0` grid, `α=1.0`, 200G fabric) | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 72.4 | **124.2** | 169.4 | 242.6 | 342.3 | **532.6** |
| 8K | 74.3 | 118.9 | 175.2 | 249.7 | 337.1 | **547.3** |
| 16K | 77.5 | 119.2 | 178.2 | 250.8 | 345.5 | — |
| 32K | 75.8 | **124.8** | 182.2 | **252.4** | **356.6** | — |
| 64K | 73.7 | 117.3 | **182.5** | 240.7 | **356.9** | — |
| 128K | **78.6** | 120.1 | 177.6 | 237.7 | **355.7** | — |
| **6-Ctx Mean** *(vs 2026-11-30)* | **75.4** *(+2.3%)* | **120.8** *(+4.0%)* | **177.5** *(+3.4%)* | **245.7** *(+1.1%)* | **349.0** *(+0.9%)* | **547.3** *(+14.9%)* |

| Prefill tok/s (200G fabric, 2350 MHz cap — TP4, TP3, and TP6) | 8K | 16K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| **TP4 2026-12-01 (`gb10-tp4-202612010555`, scout / standalone)** | **9,996 / 9,530** (0.82 s) | **10,538 / 10,439** (1.54 s) | **10,931 / 11,032** (2.92 s) | **11,270 / 11,340** (5.68 s) | **11,385 / 11,214** (11.29 s) |
| Previous TP4 2026-11-30 (`gb10-tp4-202611300518`, scout / standalone) | 8,988 / 9,065 | 9,547 / 10,446 | 10,777 / 10,818 | 11,236 / 11,037 | 11,004 / 10,977 |
| **TP3 2026-11-30 (`gb10-tp3-202611301245`, grid / standalone, `6,144` chunk + RSA)** | **6,164 / 6,833** (1.20 s) | **7,505 / 7,423** (2.18 s) | **8,389 / 8,358** (3.86 s) | **8,977 / 8,983** (7.17 s) | **8,999 / 8,999** (14.28 s) |
| Previous TP4 2026-11-27 (`gb10-tp4-202611270029`, grid / standalone) | 8,633 / 9,172 | 9,923 / 9,919 | 10,449 / 10,522 | 10,955 / 10,937 | 10,726 / 10,868 |
| Previous TP4 2026-11-25 (`gb10-tp4-202611251808`, grid / standalone) | 8,202 / 8,374 | 8,690 / 8,664 | 9,168 / 9,223 | 9,544 / 9,859 | 9,555 / 9,748 |
| TP6 12,288 chunk (`gb10-tp6`, grid / focused) | 5,257 / 5,248 | 6,208 | 6,491 / 6,418 | 6,171 / 6,415 | 6,773 / 6,374 |
| Previous TP4 2026-11-14 (`gb10-tp4-202611132233`) | 5,423 | 5,375 | 5,556 | 5,641 | 5,679 |
| Official gb10 TP4 `ef5c848b` (FLARE `0009b89d`) | 4,484 | 4,671 | 4,927 | 4,977 | 4,872 |

- **Real coding & fixed-prompt benchmarks vs 2026-11-30 (`gb10-tp4-202611300518`):**
  - **`tetris_bench.py`** (`3× C1` + `Wave 4`, `16,384` max tokens, thinking ON): C1 **Avg `128.17 tok/s`** (`+6.7%` vs `120.07`), **High `134.49 tok/s`** (`+9.1%` vs `123.24`), **Median `127.17 tok/s`** (`+3.3%`, min `122.86`); **Wave 4 Aggregate `239.3 tok/s`** (`+7.6%` vs `222.5`), per-request Avg/High/Med **`61.99 / 64.43 / 61.56 tok/s`** (`+8.5–9.1%`).
  - **`abbench.py`** (`8` prompts × `2` reps, fixed prompts): **`C1: 104.0`** (`+3.9%` vs `100.1`; `json: 134.5`, `math: 130.4`, `sql: 121.2`), **`C4: 150.8`** (`+2.0%`), **`C16: 280.2`** (**`+10.8%`** vs `253.0`).
  - **`5× Coding Peak`** (`0` CJK): **`118.6` median / `119.9` mean / `126.1` max** at `α=1.0` (`124.5` med / `119.7` mean / `126.2` max at `α=0.75`).
- **Runtime `--mtp-adaptive-verification-alpha` A/B (`1.0` vs `0.75` on `gb10-tp4-202612010555`):**
  - Because `#644` removed the artificial depth tax on served decoders, **`α=1.0`** is the recommended default: `+22.4 tok/s` (`+6.9%`, up to `+35.7` at `64K`) across `C16`, **`+41.2 tok/s` (`+8.1%`, `547.3` vs `506.1`)** at `8K × C32` (keeping Engram disk wait `5.9×` lower at `2.15 ms/gather`), and tied `Coding Peak` mean/max (`119.9 / 126.1` vs `119.7 / 126.2`). Pure single-user `C1` setups can still pass `α=0.75` at runtime for `+2–5 tok/s` on short `C1` (`79.3` at `8K × C1`, `124.5` Coding Peak med).
- **KV cache capacity (load-time configurable via `--memory-limit`):** **`31.85M` KV tokens** (`3,013` shared snapshot slots, `6.9–7.3 GiB` OS RAM free) measured at `--memory-limit=-8GiB` under `bf7562ae`'s accurate GB10 page-cache sizing; headless GB10 hosts using `--memory-limit=-4GiB` gain ~`+4.7M` KV tokens (**`~36.5M` KV tokens** with ~`3.5–4 GiB` OS headroom).
- **GPU clocks & thermals under load (all 4 ranks, `1,624` samples):** `2,321–2,333 MHz` active avg (`2,340 MHz` max), `27.7–29.0 W` avg (`60.1 W` max), `69–75 °C` max, `0` thermal or power-cap throttles.

#### Correctness and quality (`gb10-tp4-202612010555`)

- Determinism self-check (`recipe/first_token_probe.py`, repeated passes): **`24/24` top-1**, mean KL **`0.0000` nats**.
- First-token distributions on 24 fixed prompts: `22/24` top-1, mean KL **`0.0339` nats** vs `2026-11-30` TP4 (`0.0634` vs `hf-tp4`).
- Teacher-forced next-word log-likelihood over 6 passages (`218` words): **`−1.4525`** vs **`−1.4557`** reference (`Δ = +0.0032` nats).
- Cold 32K needle (`RING-6305-COBALT`, `cached_tokens=0`): **PASS** (`2.833 s` / `10,531 tok/s` local 200G fabric).
- `recipe/concurrency_probe.py`: clean at 1, 4, 8, 16, and 32 concurrent requests (**`61/61`** total, `32/32` at C32).
- Vision concurrency (`--image-concurrency 4`): **`4/4` concurrent image requests PASS**.
- Functional suite: `6/7` PASS (same known intermittent forced-named-tool quirk as prior official builds); arithmetic smoke `600*531` PASS (`318600`).

*(All comparisons with earlier packages are combined-stack: engine version, row-shard stack, FlashInfer b12x kernels, speculative graph budget/capacity, and export settings differ.)*

---

### TP3 — 2026-11-30 package (`gb10-tp3-202611301245`, 3-node option)

Full 30-cell LIL Bench `0.8.0` grid (`0, 8K, 16K, 32K, 64K, 128K` × `C1, C2, C4, C8, C16`)
measured post-reboot on three GB10s (`--memory-limit=-8GiB`, `--max-concurrency 16`,
`--embedding-table-workers 4`, `--scheduler-checkpoint-extra-work-fraction 0`, `28 s` warm
boot) from a local 200G-fabric client (`<0.2 ms` RTT): **0 errors, 0 exact-loop detections,
and 0 OOMs across all 30 cells, 5+5 prefill sweeps, and 5 Coding Peak runs**.

| TP3 (`gb10-tp3-202611301245`, full LIL `0.8.0` grid, 200G fabric) | C1 | C2 | C4 | C8 | C16 |
|---|---:|---:|---:|---:|---:|
| 0 | 53.2 | 87.0 | 127.5 | 179.3 | 268.0 |
| 8K | 57.8 | 84.4 | 128.9 | 179.9 | 259.7 |
| 16K | 54.2 | 85.9 | 125.9 | 184.2 | 261.3 |
| 32K | 55.7 | 85.6 | 127.2 | 186.9 | 264.6 |
| 64K | 55.4 | 83.6 | 126.5 | 187.2 | 261.6 |
| 128K | 54.2 | 81.3 | 129.2 | 185.1 | 263.1 |

- **KV cache capacity (load-time configurable via `--memory-limit`, no re-export needed):**
  measured at **3,873,792 tokens** per GPU (`3.3 GiB`, `30,264` KV pages, `366` shared
  snapshot slots — `3.69×` full 1M context) with `--memory-limit=-8GiB` (`7.7–8.0 GiB` OS
  RAM free). Because compressed MLA KV takes ~890 B/token (`~1.18M` tokens/GiB), dedicated
  headless GB10 hosts can lower `--memory-limit` to `-3GiB` (shown in Serve below) for
  **~9.8M KV tokens** (`~8.3 GiB` KV, ~2.8–3.0 GiB OS RAM free) or `-4GiB` for **~8.6M KV
  tokens** (~3.8–4.0 GiB OS RAM free); note that `-8GiB` is the setting verified across the
  full 128K × C16 benchmark above.
- **Prefill (`6,144` chunk + `--row-shard-prefill --row-shard-attention`):** standalone
  cold prefill reaches **6,833 tok/s (1.20 s) at 8K**, **7,423 tok/s (2.18 s) at 16K**,
  **8,358 tok/s (3.86 s) at 32K**, **8,983 tok/s (7.17 s) at 64K**, and **8,999 tok/s
  (14.28 s) at 128K** (`+41.4%` faster at 128K than a 3,072-chunk TP3 export without
  `--row-shard-attention`).
- **Cold 32K needle** (30,573 tokens, `cached_tokens=0`, unique nonce): **3.495 s TTFT**
  (`8,747 tok/s`, PASS).
- **Coding peak** (single request, 5/5 runs, 0 CJK): **86.7 median / 87.1 mean / 91.1 max**
  (`81.5` min).
- **Per-round GPU decode latency (`w=6`):** `b=1` **`42.53 ms/rd`** (`b=1 w=1: 27.79 ms/rd`),
  `b=2` **`50.96 ms/rd`**, `b=4` **`67.38 ms/rd`**, `b=8` **`89.02 ms/rd`**, `b=12`
  **`105.66 ms/rd`**, `b=16` **`121.03 ms/rd`** (`b=16 w=1: 52.65 ms/rd`).
- **Compact 6-head Engram cache:** **74.3% hit rate** (`1.99M` hits / `690K` misses,
  `1.585 ms/gather`, `2.83 GB` disk read across the full 30-cell benchmark).
- **MTP acceptance:** `d1=72.5%`, `d2=54.0%`, `d3=40.5%`, `d4=41.3%`, `d5=31.9%`.

#### Correctness and quality (`gb10-tp3-202611301245`)

- Determinism self-check (`recipe/first_token_probe.py`, repeated passes): **24/24 top-1**,
  mean KL **0.0000 nats**.
- First-token distributions on 24 fixed prompts against the official gb10 TP4 reference:
  **23/24 top-1**, mean KL **0.0424 nats**.
- Teacher-forced next-word log-likelihood over 6 passages (`218` words): **−1.4593** vs
  **−1.4557** reference (`Δ = −0.0036` nats).
- Cold 32K needle (`RING-6305-COBALT`, `cached_tokens=0`): PASS (`3.495 s` local 200G fabric).
- `recipe/concurrency_probe.py`: clean at 1, 4, 8, 16 and 32 concurrent requests (`61/61`
  total, `16/16` live + `32/32` queued backpressure).
- Vision concurrency (`--image-concurrency 4`): **4/4 concurrent image requests PASS**
  (`169` image tokens each concurrently).
- Functional suite: 6/7 PASS (same intermittent forced-named-tool failure with thinking off
  as TP4); arithmetic smoke `600*531` PASS (`318600`).

---

### TP6 — 2026-11-14 package (`gb10-tp6-202611142318`, 6-node option)

Six GB10 hosts, 12,288-token prefill chunk, Engram tables in RAM (31.6 GiB per host),
served with `--scheduler-policy throughput` (LIL `0.7.7`, 2026-11-14):

| TP6 12,288 chunk, `--scheduler-policy throughput` | C1 | C2 | C4 | C8 | C16 |
|---|---:|---:|---:|---:|---:|
| 8K | 78.9 | 117.5 | 181.2 | 247.3 | 359.2 |
| 16K | 79.6 | 117.5 | 180.1 | 272.8 | 350.1 |
| 32K | 75.5 | 118.2 | 182.3 | 269.8 | 360.1 |
| 64K | 71.9 | 113.9 | 176.6 | 262.1 | 398.0 |
| 128K | 77.7 | 119.9 | 174.4 | 266.9 | 364.3 |

Focused screen on the same TP6 server: 8K C1/C8/C16 `78.7 / 278.8 / 372.1`, 32K
`79.7 / 242.0 / 374.8`.

- **Solo time to first token** (median of 3): 10.4K tokens 1.75 s, 20.8K 3.13 s, 41.5K
  6.23 s, 103.6K 15.23 s (6,800 tok/s). A cold 245,585-token prompt reached its first token
  in 40.0 s.
- **Coding peak** (single request, median): 115.9 (grid) / 119.5 (focused).
- **Real work** (`recipe/realwork.py`, thinking on, one stream): a single-file
  falling-block game builds at 125–129 tok/s over 25–37K-token answers; a short coding task
  124 tok/s at one request, 254 tok/s aggregate at four.
- **KV capacity per GPU** (custom 1.2 GiB host reserve, Engram in RAM,
  `--memory-limit=117G`): 26,039,552 tokens (23,257,984 with a 3.5 GiB reserve; stock
  6.1 GiB reserve holds ~20M estimated).
- **Correctness and quality (TP6):** `recipe/concurrency_probe.py` clean at 1, 4, 8, 16,
  32; cold 245K needle found; first-token probe `24/24` top-1, mean KL `0.018` nats;
  teacher-forced NLL `−1.4550` (reference `−1.4557`).

#### Many sessions (TP6, 12,288 chunk)

16 sessions stream long answers (thinking off) while a new, unique long prompt arrives
every 10 s for 90 s (`recipe/loadtest.py`). New prompts arrive faster than prefill can
absorb them, so times to first token include queueing; compare columns, not absolute
values.

| | 12,288 default (`balanced`) | **12,288 `throughput`** |
|---|---:|---:|
| 28K prompts: time to first token, median | 59.4 s | **12.7 s** |
| 55K prompts: time to first token, median | 136.7 s | **34.9 s** |
| Streaming sessions, p99 gap between tokens | 0.62–0.68 s | 1.78–1.91 s |
| Streaming sessions, longest gap | 0.8 s | 2.0–5.1 s |
| No injections: p99 gap | 123 ms | 135 ms |

With the default `balanced` policy the scheduler keeps smooth output cadence;
`--scheduler-policy throughput` lets it take larger prefill steps so new prompts start
4–5× sooner while streaming sessions pause ~2 s during long-prompt prefill.

## Requirements

- **TP4 (`gb10-tp4`, 2026-12-01, primary):** four GB10 hosts with paired hyperflare agents
  and RoCE between them; requires a hyperflare runtime from `571a447` or later —
  **`hyperflare v0.6.2+` (`main` `4a1a5cc` or later) recommended** for `+2.8%` C32/Coding
  Peak throughput, `2.47×` more shared prefix-cache snapshot slots, streaming DSML tool-call
  integrity (`#685`), and GB10 P-core pinning (`#576`, plus aarch64 WFET RoCE proxy). Reads
  compact 6-head Engram tables from disk. Use `--memory-limit=-4GiB` on dedicated headless
  GB10 hosts (`36.21M` KV tokens, `~2.8 GiB` OS headroom) or `--memory-limit=-8GiB` (the
  benchmarked conservative setting, `31.47–31.85M` KV tokens, `7,444` snapshot slots, `~7 GiB`
  OS headroom).
- **TP3 (`gb10-tp3`, 2026-11-30, 3-node option):** three GB10 hosts with paired hyperflare
  agents and RoCE between them; requires a hyperflare runtime from main `c146d7be` or later.
  Reads compact 6-head Engram tables from disk. Use `--memory-limit=-3GiB` on dedicated
  headless GB10 hosts for ~9.8M KV tokens (`~8.3 GiB` KV, ~3 GiB OS headroom), or
  `--memory-limit=-8GiB` (the benchmarked conservative setting, 3.87M KV tokens with ~8 GiB
  OS headroom) if running desktop/extra host services.
- **TP6 (`gb10-tp6`, 2026-11-14, optional):** six GB10 hosts with paired hyperflare agents
  and RoCE; requires a hyperflare runtime from main `a5b3b2b0` or later. Holds Engram
  tables in RAM (31.6 GiB per host).

## Serve

**Pass `--scheduler-checkpoint-extra-work-fraction 0`** to avoid burst prefill overhead
(and to prevent the #292 stall on runtimes before #309).

### TP4 (recommended)

Use `--mtp-adaptive-verification-alpha 1.0` on `#644`+ runtimes for best multi-user
throughput (`547.3` at `C32`, `356.9` at `64K × C16`; pure single-user `C1` setups may pass
`0.75`), and `--memory-limit=-4GiB` on dedicated headless GB10 hosts (`-8GiB` for conservative
`~7 GiB` OS headroom):

```sh
flare orbit run JMNI-Labs/DeepSeek-V4.1-Flash-1017-FLARE --revision gb10-tp4 \
  --cluster sparks --name ds41 --persistent --detach \
  --max-concurrency 32 --mtp-draft-tokens 5 --mtp-adaptive-verification \
  --mtp-adaptive-verification-alpha 1.0 \
  --embedding-table-storage disk --embedding-table-resident-scales \
  --embedding-table-cache-size 1GiB --embedding-table-workers 4 \
  --scheduler-checkpoint-extra-work-fraction 0 \
  --memory-limit=-4GiB \
  --host 0.0.0.0 --port 8000
```

### TP3 (3-node option)

Use `--memory-limit=-3GiB` on dedicated headless GB10 hosts (~9.8M KV tokens, ~3 GiB OS
headroom; raise to `-4GiB` for ~8.6M KV or `-8GiB` for the benchmarked conservative 3.87M
KV / ~8 GiB OS headroom):

```sh
flare orbit run JMNI-Labs/DeepSeek-V4.1-Flash-1017-FLARE --revision gb10-tp3 \
  --cluster three-sparks --name ds41-tp3 --persistent --detach \
  --max-concurrency 16 --mtp-draft-tokens 5 --mtp-adaptive-verification \
  --mtp-adaptive-verification-alpha 0.75 \
  --embedding-table-storage disk --embedding-table-resident-scales \
  --embedding-table-cache-size 1GiB --embedding-table-workers 4 \
  --scheduler-checkpoint-extra-work-fraction 0 \
  --memory-limit=-3GiB \
  --host 0.0.0.0 --port 8000
```

### TP6 (6-node option)

Rank order is the export's topology order; omit `--scheduler-policy throughput` for the
default `balanced` streaming cadence:

```sh
flare orbit run JMNI-Labs/DeepSeek-V4.1-Flash-1017-FLARE --revision gb10-tp6 \
  --cluster six-sparks --name ds41-tp6 --persistent --detach \
  --max-concurrency 32 --mtp-draft-tokens 5 --mtp-adaptive-verification \
  --mtp-adaptive-verification-alpha 0.75 \
  --embedding-table-storage ram \
  --scheduler-checkpoint-extra-work-fraction 0 \
  --scheduler-policy throughput \
  --memory-limit=117G \
  --host 0.0.0.0 --port 8000
```

Restart the group once after the first launch (which copies each peer's share) before
measuring anything, then run `recipe/concurrency_probe.py`. Clients use
`http://FIRST_SPARK:PORT/v1`; thinking is on by default
(`"chat_template_kwargs": {"enable_thinking": false}` turns it off). The packages fix
temperature 1 and top-p 1.

**Signing.** Both `gb10-tp4` and `gb10-tp3` are signed with the production `JMNI-Labs`
publisher key (`db3c7645da6e0e04b4ca6dcc031286f476827d15d58b461d6db522f966f2d44d`); its
public profile is published as `publisher.json` on `main`, `gb10-tp4`, and `gb10-tp3`
(fetched automatically by `flare run` for provenance verification, or pass it with
`--publisher-keys`). The earlier 2026-11-14 `gb10-tp6` package remains signed with the
`local-development` key `8dc69b91…` (`publisher.json` on `gb10-tp6`).

## Build it (recipe)

### TP4 (`gb10-tp4-202612010555`)

Exported via `ignition export DeepSeek-V4.1-Flash-1017` with `B12X_MHC_PDL=1`
(`B12X_SM120_CONSUMER_PDL` unset so `#193`'s SM121 `W4A8CompactMicro` PDL & DSMEM split-K
defaults activate) on `hyperflare-inference` `571a447` (+ `WFET` + `de6ccbd2`), `flashinfer`
`e34540cc` (+ `#184`), and `hyperflare-recipes` `339ca58`:

```text
ignition export DeepSeek-V4.1-Flash-1017 \
  --ranks 4 --gpus 0 --max-concurrency 32 --mtp-draft-tokens 5 --mtp-only \
  --speculative-token-capacity 192 --speculative-graph-budget 80 \
  --prefill-chunk-size 8192 --image-concurrency 4 \
  --expert-scale-compression csf --draft-head-quantization nvfp4 \
  --markov-head-quantization fp8 --vocabulary-parallel-sampling \
  --row-shard-prefill --row-shard-attention
```

### TP3 (`gb10-tp3-202611301245`)

Exported on the same 2026-11-30 SM121 kernel stack plus `NVIDIA/hyperflare-inference#635`,
`NVIDIA/hyperflare-inference#641`, and `local-inference-lab/hyperflare-recipes#103`:

```text
ignition export DeepSeek-V4.1-Flash-1017 \
  --ranks 3 --gpus 0 --max-concurrency 16 --mtp-draft-tokens 5 \
  --prefill-chunk-size 6144 --image-concurrency 4 \
  --expert-scale-compression csf \
  --draft-head-quantization nvfp4 --markov-head-quantization fp8 \
  --vocabulary-parallel-sampling --row-shard-prefill --row-shard-attention
```

### TP6 (`gb10-tp6-202611142318`)

`recipe/` holds the scripts used (`Dockerfile`, `export-rank.sh`, `launch.sh`, probes, and
`loadtest.py`). Drop page caches on every host before export, start ranks 1–N first and
rank 0 last (`--ranks 6 --prefill-chunk-size 12288`).

## Known issues

- On runtimes prior to #309, the default `--scheduler-checkpoint-extra-work-fraction`
  stalls new prompts (#292); pass `0`.
- On recent hyperflare runtimes where `--memory-limit` is literal on unified-memory hosts,
  `--memory-limit=-2GiB` leaves insufficient OS RAM under heavy 128K × C16 load; use
  `--memory-limit=-8GiB` on TP4 (or `-3GiB` to `-8GiB` on TP3 depending on whether the
  hosts are dedicated headless vs running desktop/extra services).
- With `--scheduler-policy throughput` (TP6), streaming sessions pause for about 2 s
  (rarely 5 s) while another user's long prompt is read in.
- Upstream: occasional stray tokens in short replies when the reasoning-effort prefix is
  present, and a forced named `tool_choice` with thinking off can fail with HTTP 500, as
  with the official package.

## Provenance

- Base: `deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170` (MIT).
- **TP4 package `gb10-tp4-202612010555`** (deployment `85912060d2054558b0ad17c03479a9c9`,
  151 graphs, 74.74–74.76 GiB device / 478.4 MiB mapped host per rank, 483 GiB total):
  exported with `--mtp-only --speculative-token-capacity 192 --speculative-graph-budget 80`
  on `hyperflare-inference` `571a447` (+ `WFET` + `de6ccbd2`), `flashinfer` `e34540cc`
  (+ `#184`), `hyperflare-recipes` `339ca58`.
- Previous TP4 package `gb10-tp4-202611300518` (deployment `ab3391f9fc604328b86c8684aeacf66e`,
  201 graphs, 74.71 GiB device / 478.4 MiB mapped host per rank, 483 GiB total): exported on
  `hyperflare-inference` `c146d7be` (+ `bd4a8245` + `de6ccbd2`), `flashinfer` `210003b77`
  (+ `#184` + `#185`), `hyperflare-recipes` `1bd120f`.
- **TP3 package `gb10-tp3-202611301245`** (deployment `d3ccc1c256ce4a0484df3c9f4f23ded7`,
  193 graphs, 97.66 GiB device / 308.0 MiB mapped host per rank, 478 GiB total): exported on
  the same 2026-11-30 SM121 stack + `hyperflare-inference#635/#641` +
  `hyperflare-recipes#103`.
- **TP6 package `gb10-tp6-202611142318`** (12,288 chunk, 153 graphs, peers' shares
  82–83 GiB): hyperflare main `a5b3b2b0` + #282–#284 (`749e75a0`) + #267
  (`topic/engramcache` `c2606aae`) + six-rank row-shard fix (`dfc9d6e6`), CUDA 13.3,
  CPython 3.12.14.

## License

MIT (`LICENSE`): the DeepSeek-V4.1-Flash-1017 weights are MIT. The recipe adds no
restrictions. hyperflare is Apache-2.0.
