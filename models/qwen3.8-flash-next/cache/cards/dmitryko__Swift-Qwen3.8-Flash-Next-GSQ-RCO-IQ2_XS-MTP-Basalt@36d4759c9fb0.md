---
base_model:
- ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF
- Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
license: other
license_name: swift-open-license-1.0
license_link: https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/main/LICENSE
library_name: basalt
pipeline_tag: image-text-to-text
tags:
- basalt
- qwen3.8
- moe
- iq2_xs
- mtp
- speculative-decoding
- ada
- rtx4070
---

# Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-MTP.basalt

A self-contained Basalt pack of **Swift 1.5 Qwen3.8-Flash-Next (GSQ-RCO, IQ2_XS)** with the **official
MTP drafter** and the Swift vision projector, built and measured on a **single RTX 4070 12 GB**
(Ada, `sm_89`) in a **PCIe Gen3 x16** slot, with 64 GiB **DDR4-2666** on an Intel i7-10700KF
(Gigabyte Z490 AORUS ELITE). No Blackwell, no second GPU, no peer mode. The card is Gen4-capable and
the slot is Gen3 — see *Platform* below.

| | |
|---|---|
| Pack | `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-MTP.basalt` |
| Size | 72,179,515,418 bytes = **67.222 GiB**, 18 sections |
| SHA-256 | `0898ff96bc0d7aea6cce68caf47b987496680ff56d5fe0cda010c79f9c7be333` |
| Published | `dmitryko/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-MTP-Basalt` (model repo, LFS); the Hub LFS record carries SHA-256 `0898ff96bc0d7aea6cce68caf47b987496680ff56d5fe0cda010c79f9c7be333` and size 72,179,515,418 B — verified against the local file |
| Engine | Basalt **v0.3.20** (`basalt-rtx40-v0.3.20-windows-x64`), CUDA 13 |
| Model name | `Qwen3.8-Flash-Next GSQ-RCO-IQ2_XS` |
| Weights loaded at start | **38.4 GiB in 33 s** (8.1 GiB on the card, the rest in host RAM + PLE) |
| Measured under | **Balanced** (CPU Turbo disabled, 3.80 GHz base) and **Ultimate Performance** (~4.71 GHz all-core) — both suites are in *Benchmarks*, and decode differs by 8–22% between them |

## Why IQ2_XS and why this card

Swift GSQ-RCO IQ2_XS is the smallest published Swift tier; the pack keeps the whole 125B MoE in
RAM and streams routed experts to the card. It is a **low-bit, high-throughput** build: 50–84 tok/s
on a 12 GB Ada card, with 196,608-token context.

Official Basalt packs are built for Blackwell (`sm_120`). On Ada the engine runs with documented
fallbacks, all confirmed in the engine log: CPU experts default to **AVX2** (AVX-512 VNNI + VBMI
unavailable), dense projections fall back to `native_mmvq` for IQ3_S tensors, `glue off` for layers
8 / 13 / 37. Every routed-expert layer reports `decode device-planned tail + grouped kernels`
(formats IQ2_S / IQ2_XXS / IQ1_M + Q2_0 down), so the fast MoE path is active on all 48 layers.

## Contents (18 sections)

| Section | Size |
|---|---:|
| `dense` (bf16/f32 pool) | 1.432 GiB, 777 tensors |
| `experts` | 33.020 GiB, 144 tensors |
| `gguf` (IQ4_NL PLE 26.853 GiB, IQ4_XS 1.785, IQ3_S 0.152, BF16 1.306, Q6_K 0.088, Q8_0 0.011, Q2_0 0.002, F16 0.000) | 30.442 GiB |
| `mtp/dense` | 116,099,072 B |
| `mtp/dense.index` | 1,851 B |
| `mtp/experts` (Q2_0, one blob per expert) | 707,788,800 B |
| `mtp/draft_vocab` (106,299 int32 ids, max 248319 < vocab 248320) | 425,196 B |
| `hc8` | 0.664 GiB |
| `vision/mmproj` | 0.845 GiB |
| `vision/text_vocab` | 0.010 GiB |
| `meta` | 0.008 GiB |
| tokenizer (`tokenizer.json`, `vocab.json`, `merges.txt`, `token_type.json`, `chat_template.jinja`) | 0.009 GiB |

## Provenance (reproducible)

Source weights: **`ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF`**, tier `IQ2_XS`
(`…-00001-of-00002.gguf` 39,788,473,344 B, `…-00002-of-00002.gguf` 28,363,693,824 B) and
`mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf` (907,543,520 B).

Drafter: the **official MTP draft layer**, taken as 31 raw BF16/F32 tensors fetched by
`tools/convert/mtp_fetch.py` from `Qwen/Qwen3.8-Flash-Next` at the pinned revision
`de4b8e4d43b917e7706784d8bb445c9af86a3540`. All 31 SHA-256 in the local manifest match the pinned
table; all 31 `.bin` files were re-hashed byte-for-byte before the build (31/31 OK).
Geometry: `gate_up [512,1280,2560]`, `down [512,2560,640]` → ne=512, ff=640, h=2560.
`mtp/experts` is quantized to **Q2_0 per expert** (707,788,800 B) and `mtp/dense` to the engine
layout — byte sizes match the official runtime files exactly.

Build command:

```powershell
tools/convert/convert.py `
  --gguf Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf `
  --mmproj mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf `
  --mtp-source DIR `
  --draft-vocab draft_vocab.bin `
  --out Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-MTP.basalt
```

Build took **920.6 s**; `convert.py --verify` reports
`source: 1224 tensors, 63.461 GiB; located 1224; verify: OK in 209 s` — no section mismatches.

The converter warns that self-converted packs are slower than official `.basalt` files; the
official IQ2_XS donor (`Qwen3.8-FN-UD-IQ2_XS.basalt`, 79.86 GB) was **not** used — the MTP
sections were assembled locally.

## Running config (the measured one)

```json
{
  "version": 2,
  "models": [{
    "model": "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-MTP.basalt",
    "gpu": "0",
    "max-context": 196608,
    "kv": "k8v4",
    "kv-resident": 32768,
    "ple-io": "direct",
    "vision": "dynamic",
    "drafter": "mtp",
    "spec": 6,
    "mtp-window": 32768
  }],
  "engine": { "resident-experts": true, "vram-reserve-mib": 512 },
  "server": { "host": "127.0.0.1", "port": 8082 }
}
```

`basalt.exe config check` exits 0. `spec 6` = one accepted token + up to 5 MTP drafts; the window
is trimmed by the drafts' joint chance of acceptance. `basalt.exe serve --config .\basalt_config_swift_iq2xs_mtp.json`

## Size accounting (why 67.222 GiB)

Source GGUFs total 68.15 GB (63.472 GiB, of which 63.461 GiB are tensors). The pack adds MTP
(0.768 GiB), the vision projector + its text vocab (0.855 GiB), the `hc8` hyper-connection cache
(0.664 GiB), tokenizer and meta (0.017 GiB) and section alignment padding (0.024 GiB):
`72,179,515,418 − 68,152,167,168 = **+4.03 GB** over the source GGUFs`.

Against published packs of the same family (sizes from the Hub, byte counts):

| Pack | Size | This pack vs it |
|---|---:|---:|
| `jesdga/Qwen3.8-FN-UD-IQ2_XS.basalt` (base Qwen3.8-Flash-Next, official) | 79.86 GB | **7.68 GB smaller** |
| `nathaninline/Qwen3.8-Flash-Next-UD-IQ2_XS-L4fix.basalt` | 79.75 GB | 7.57 GB smaller |
| `geoffsym/…-GSQ-RCO-IQ3_S.basalt` | 87.77 GB | 15.59 GB smaller |
| `A3Pz0/…-GSQ-RCO-IQ3_S_G8-MTP.basalt` | 88.44 GB | 16.26 GB smaller |

The gap to the published IQ2_XS packs is the source quantization (UD vs GSQ-RCO tiers) and their
own vision/tokenizer sections; the internal section layout of those packs is not published, so the
delta is not attributed to any single section. `loaded 38.4 GiB` in the engine log is the sum of
weights placed in VRAM + host RAM + PLE, **not** the pack size.

## Platform: these numbers are a floor, not a ceiling

The measured rig is the **weakest bus a 4070 build can have**:

| Component | This rig |
|---|---|
| GPU | RTX 4070 12 GB, Ada `sm_89`, Gen4-capable silicon |
| Slot | **PCIe Gen3 x16** (i7-10700KF + Z490 — the GPU slot is Gen3 on this platform) |
| RAM | 4× 16 GiB **DDR4-2666**, ≈42.6 GB/s peak |
| CPU | i7-10700KF, **Turbo boost disabled** — measured 99.97–100.01% of base frequency under load, so all-core pinned at the 3.80 GHz base instead of 4.7–5.1 GHz boost; no AVX-512 VNNI/VBMI → CPU-expert kernels fall back to **AVX2** |
| Card power limit | 200 W reported by `basalt-bench` |

Decode on this pack is **stream-bound**, not compute-bound, and the engine plans around the link
(log lines at every start):

```
basalt generate: PCIe probe: 12.1 GB/s host->device (best of 12.1 12.1 … ) -> pcie_frac 0.33 (default 0.55)
basalt generate: adaptive tier: at most 23 swaps a round (12.1 GB/s link)
basalt generate: prompt chunks stream every expert from 9216 tokens on (12.1 GB/s link)
```

Routed experts stream from host RAM to the card, the 26.85 GiB PLE table (`per_layer_token_embd`,
IQ4_NL) is read over the same link with `ple-io: direct`, and KV offload uses the same direction.
A Gen3 x16 link carries ~8 GB/s payload unidirectional, so the engine's 12.1 GB/s probe reflects
the full-duplex link and staging, not a Gen4 rate.

What a faster platform buys:

- **PCIe Gen4 x16** (the rate this card is built for): ~2× the available host→device bandwidth, i.e.
  more expert swaps per round, higher deep-prefill pp, higher decode tg.
- **DDR5** (5200–6400 MT/s, 2 channels ≈ 83–102 GB/s, ~2× DDR4-2666): faster staging for the expert
  tier and PLE reads, so a larger share of the 4033 expert slots can be kept resident and the expert
  cache hit rate rises (68–71% measured here).
- **AVX-512 VNNI + VBMI** (Zen 4/5, Rocket Lake and later) unlocks the AVX-512 CPU-expert kernels that
  this CPU cannot use.
- **Turbo boost enabled**: the CPU tier does real work here — the engine log reports `prefill MMQ,
  CPU tier dot` for every expert layer, plus PLE staging, tokenization and the DMA feed. With boost
  disabled this rig stays at the 3.80 GHz base; boost (4.7 GHz all-core, 5.1 GHz single) raises the
  CPU-side throughput the decode loop waits on, most visibly on prefill.

So the tables below are a **lower bound** for this model on Basalt: the same pack in a Gen4 slot with
DDR5, AVX-512 and Turbo enabled has more headroom than it is using here.

## Benchmarks

### `basalt-bench` (single stream, 200 W power limit, engine build `3f264bd2ce`)

```
.\bin\basalt-bench.exe --config .\basalt_config_swift_iq2xs_mtp.json
basalt-bench: engine ready in 33 s
  run 1 conv    50.4 tok/s, 1047 tokens
  run 1 struct  84.3 tok/s, 7230 tokens
  run 1 prose   52.1 tok/s, 1129 tokens
  run 1 pp16384 16676 tokens, 1500 t/s engine, 1491 t/s wall
basalt-bench  build 3f264bd2ce  power limit 200 W

| test      |  t/s | accept % | draft len |
| --------- | ---: | -------: | --------: |
| pp16384   | 1500 |        - |         - |
| tg conv   |   50 |     70.8 |      2.16 |
| tg struct |   84 |     96.8 |      5.24 |
| tg prose  |   52 |     63.9 |      1.74 |
```

Engine warnings at start (expected on Ada): AVX-512 expert support unavailable → CPU experts AVX2;
`dense_tc` projection on `native_mmvq`; `glue off` for the layer's experts.

**The same bench under Ultimate Performance** (scheme `e9a42b02-d5df-448d-aa00-03f14749eb61`, CPU boost
~4.71 GHz all-core, same config, same build `3f264bd2ce`, 200 W limit, weights 38.4 GiB in 33 s, engine
ready 33 s, same Ada fallback warnings):

```
  run 1 conv    53.7 tok/s, 942 tokens
  run 1 struct  92.0 tok/s, 7230 tokens
  run 1 prose   53.2 tok/s, 1200 tokens
  run 1 pp16384 16676 tokens, 1519 t/s engine, 1514 t/s wall

| test      |  t/s | accept % | draft len |
| --------- | ---: | -------: | --------: |
| pp16384   | 1519 |        - |         - |
| tg conv   |   54 |     66.6 |      2.19 |
| tg struct |   92 |     95.6 |      5.18 |
| tg prose  |   53 |     57.9 |      1.74 |
```

Bench under **Balanced** vs **Ultimate Performance** (same config, n=1 each):

| test | Balanced | Ultimate Performance | Δ |
|---|---:|---:|---:|
| pp16384 | 1500 / 1491 wall | **1519 / 1514 wall** | **+1.3%** |
| tg conv | 50.4 | 53.7 | +6.5% |
| tg struct | 84.3 | 92.0 | +9.1% |
| tg prose | 52.1 | 53.2 | +2.1% |
| accept conv / struct / prose | 70.8 / 96.8 / 63.9% | 66.6 / 95.6 / 57.9% | −4.2 / −1.2 / −6.0 п.п. |

Bench is n=1 per test, so the decode deltas sit inside the ±15–20% single-run band; the prefill number
(+1.3%) confirms the frozen-suite result that the power scheme moves decode, not prefill. Bench `pp16384`
is a single cold run inside the bench harness — do not compare it with the suite's n=3 pp for the 16k
prompt (1856 t/s under the same scheme).


### Frozen-prompt suite (same pack, `spec 6`, energy profile **Balanced**, n=3, one engine on port 8082)

Sampling: temp 1.0, top_p 0.95, top_k 20, min_p 0, seed 1, `max_tokens` 512 (short/4k/16k) and 400
(deep). tg = Σgenerated / Σdecode_ms over the measured windows; pp = Σprompt / Σprompt_ms.
Numbers are taken from `engine.log`, isolated per run (no foreign windows inside the measured interval).

| Case | tg (tok/s) | accept % | prefill (tok/s) |
|---|---:|---:|---:|
| short (77 tok prompt) | **44.2** (40.2 / 44.3 / 47.4) | 68.8% | 108.9 |
| prompt-4k | **46.8** (45.4 / 45.5 / 48.0) | 70.5% | 1416.3 |
| prompt-16k | **50.3** (47.9 / 48.9 / 50.8) | 73.3% | 1834.9 |
| deep 163,411 tok, cold | 42.0 | 68.5% | **2488.7** |
| deep 163,411 tok, warm (avg of 2) | **47.9** (45.9 / 49.8) | 69.2% | KV reused |

Decode expert cache hit rate: 54.6% → 69.6% over the cold 163K prompt, 68.0–70.6% on warm.

### The same suite under Ultimate Performance (CPU boost enabled)

Same pack, same `spec 6` config, no restart; power scheme **Ultimate Performance**
(`e9a42b02-d5df-448d-aa00-03f14749eb61`), measured 124–125% of base frequency under load
(all-core ~4.71 GHz vs 3.80 GHz base with boost disabled). Same isolation method: the run is one
blocking call, the log interval is checked afterwards — shallow 23:26:44–23:28:44 and deep
23:29:40–23:31:09 contain only the windows above; foreign windows (85369 @ 23:26:42, 87456 @ 23:29:38,
89078/90132 @ 23:32:07) fall outside.

| Case | tg (tok/s) | accept % | prefill (tok/s) | vs Balanced |
|---|---:|---:|---:|---:|
| short | **49.1** (45.1 / 48.0 / 50.9) | 66.7% | 110.1 | **+11.1%** |
| prompt-4k | **51.2** (49.7 / 51.5 / 52.5) | 68.5% | 1421.2 | **+9.4%** |
| prompt-16k | **54.2** (51.6 / 52.7 / 52.7) | 71.1% | 1856.1 | **+7.8%** |
| deep cold | **51.2** | 70.7% | **2492.7** | **+22%** (cold = one point per restart) |
| deep warm (avg of 2) | **53.6** (52.3 / 55.0) | 71.4% (all 3) | KV reused | **+11.9%** |

Expert cache hit over the deep windows: 70.1 / 67.3 / 69.9 / 67.3%.

**What the power scheme moves.** Decode rises +8…22% consistently across five points; prefill barely
moves (pp 4k +0.3%, pp 16k +1.2%, deep pp +0.2%) — boost helps the CPU-side staging and the decode
loop, not the GPU-bound prefill. So power scheme + Turbo state is part of the measurement conditions,
not a free lever: numbers from different schemes are not comparable with each other.

**Symmetric comparison with Strata (both under Ultimate Performance).** Strata (`spec 5` +
`--spec-min-p 0.75`, same pack weights, same prompts, same sampling, n=3, one engine on the same port)
measured **tg 54.4 / 52.2 / 53.5 / 49.3 (cold) / 52.6 (warm avg)** against this pack's
**49.1 / 51.2 / 54.2 / 51.2 / 53.6** — i.e. **parity on 4k, 16k and deep** (Δ −1.9% / +1.3% / +1.9%),
Strata ahead on short (−9.7%); **prefill**: this pack **+24.5%** on the 163K cold prompt
(2492.7 vs 2002.1) and +13.0% on 4k, −10.9% on 16k. Basalt keeps parity on tg with accept 8–14 points
lower (66.7–71.4% vs 82.5–84.7%) and expert hit ~5 points lower (67–70% vs 73.6–77.8%), i.e. it wins on
longer windows, not on acceptance. The older Balanced-profile numbers (Strata 51.2 / 48.7 / 50.7 / 48.3 /
47.6, this pack 44.2 / 46.8 / 50.3 / 42.0 / 47.9) are a different condition set and are not comparable
with this block.

### `spec` sweep on the same pack (n=3, same prompts, one restart per arm)

| Arm | tg short / 4k / 16k / deep cold / deep warm | accept |
|---|---|---|
| `spec 8` | 41.6 / 44.9 / 44.1 / 38.7 / 42.3 | 66.9 / 69.8 / 67.8 / 67.6 / 67.5% |
| `spec 4` | 43.4 / 44.9 / 46.9 / 41.1 / 47.0 | 70.3 / 74.0 / 75.5 / 73.0 / 74.5% |
| **`spec 6`** | **44.2 / 46.8 / 50.3 / 42.0 / 47.9** | 68.8 / 70.5 / 73.3 / 68.5 / 69.2% |

`spec 6` is the best of the three. The curve is not monotonic: 8 < 4 < 6. The pack's DFlash2
variant (block drafter) measured 40.6 / 43.4 / 43.8 / 39.6 / 47.0 with accept 52.4–62.5% —
MTP is the better drafter on every point.

## Notes and caveats

- **n=3, single machine, single engine at a time.** Spread across repetitions ≤6–11%; the n=1 band
  is ±15–20%, so differences below ~15% on a single point are inside noise.
- tg is request-level wall clock, so decode numbers are conservative by construction.
- Acceptance is content-dependent: structured output reaches 96.8% (draft len 5.24), prose 63.9%
  (draft len 1.74). Report tg with the content type and accept rate.
- The 12 GB card holds ~8.1 GiB of weights; routed experts are streamed over a **PCIe Gen3 x16** slot
  (engine probe 12.1 GB/s host→device), PLE (`per_layer_token_embd`, IQ4_NL, 27.2 GB) is read over the
  same link with `ple-io: direct`. Long prompts are prefilled at 1.5–2.5K tok/s; 163K-token prefill
  takes ~65 s cold.
- **The rig is the bottleneck, not the model**: Gen3 slot + DDR4-2666 + no AVX-512. The same pack in a
  Gen4 slot with DDR5 and an AVX-512 CPU has more bandwidth than it uses here, so decode tg and
  prefill pp measured below are a floor (see *Platform*).
- Energy profile: the **Balanced** suite and the **Ultimate Performance** suite (CPU boost enabled) are
  recorded separately above; `basalt-bench` runs report a 200 W card power limit. A power scheme change
  moves decode by 8–22% (measured on this pack), prefill by ≤1.2%, so numbers from different schemes
  are not comparable with each other.
- CPU **Turbo boost is disabled** on this rig (measured 99.97–100.01% of base frequency under load,
  all-core 3.80 GHz). The CPU tier is on the hot path (`prefill MMQ, CPU tier dot` in the engine log),
  so enabling boost moves prefill pp.
- `spec` above 6 lowers acceptance; `route-tail-skip`, `route-prior` and `relaxed-drafting` are
  lossy (they change output) and were not used for any number above.
- Packs converted locally are **slower** than official `.basalt` files (converter warning).
  A/B against an official IQ2_XS donor was not run.

## License

Swift Open License 1.0 (upstream NOTICE retained) for the Swift weights; the base
`Qwen/Qwen3.8-Flash-Next` remains under the Qwen Community License 1.0. Keep both license files
next to the pack when redistributing.
