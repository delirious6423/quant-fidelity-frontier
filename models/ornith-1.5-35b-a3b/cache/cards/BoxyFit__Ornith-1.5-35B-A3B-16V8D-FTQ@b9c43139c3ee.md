---
base_model: ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
library_name: gguf
license: mit
license_link: https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/blob/main/LICENSE
pipeline_tag: text-generation
tags:
- gguf
- quantization
- ftq
- strata
---
<img src="assets/boxyfit-logo.png" width="200" alt="boxy.fit">

# Ornith-1.5-35B-A3B, tuned for the 16 GB GPU: needs only 8 GB RAM

**The best AI possible needs a perfect fit.**

Every model we ship is tuned to be the smartest, fastest, highest-quality model that
runs on the most popular systems.

16V8D = 16 GB VRAM, 8 GB RAM. The card holds this entire model, so your system RAM
is not the speed limit here.

## Strata — the fast config on an 8 GiB RAM machine

Measured on RTX 5070 Ti (16 GB VRAM) with the engine under a hard 8 GiB RAM cgroup
cap, swap off.

Context(ctx) legend = **decode t/s / prefill t/s / prefill time**

| model | 11K ctx | 47K ctx | 94K ctx | 261K ctx | VRAM(GiB) | RAM(GiB) | dl(GiB) | perplexity |
|---|---|---|---|---|---|---|---|---|
| **16V8D-FTQ** | 155.1/1712/6.2s | 86.7/1369/34s | 55.0/850/1.8m | 21.4/159/27m | 14.8 | 8 | 10.4 | 8.90 |

note: the last context column is this pack's measured ceiling on this card —
260,874 prompt tokens generated from, engine max 262,144. At that height prefill
slows to 159 t/s; the 261K row is the maximum context that completes.

note: the RAM cap ladder found no cliff. Hard engine budgets of 16, 12, 8, 6 and
4 GiB (swap off) decoded at the same speed, within 0.3 t/s at every context point.
The engine's own working set is ~2 GiB; the 10.4 GiB file streams once at launch
and its cache is evictable.

note: chat-length prompts decode at ~202 t/s in this frame (212.6 t/s uncapped).
With `--mtp 2` (the pack carries the model's own draft head) chat bursts reach
298.5 t/s median (1.40x, measured uncapped), but MTP costs you at long context:
75.8 vs 89.0 t/s at 47K, 44.8 vs 55.9 at 94K, 26.5 vs 36.8 at 161K.
Use `--mtp 2` to chat, `--mtp 0` to read.

note: this pack is Strata-only. Its adaptive trellis types (TQ2_T gate/up, TQP5 down)
do not load in llama.cpp, so there is no LM Studio / Ollama table here. Want one?
Ask us for the FIQ twin.

How it fits 16 GB of GPU: the card holds the **entire routed-expert pool** — the
engine log says "every routed expert in VRAM (8.82 GiB)" — so system RAM never
carries the model. That is the difference from 8 GB-card packs, where the expert
pool spills into RAM and RAM becomes the speed limit. Here it isn't: that is why
full speed survives even a 4 GiB engine budget.

**FTQ is an efficient adaptive Trellis quant.** Gate/up projections ride TQ2_T, down
projections TQP5, attention stays high-precision: the 35B model lands at 10.4 GiB
on disk. Perplexity: wikitext-2, ik llama-perplexity -c 512 --chunks 11 (fleet
protocol, file-level): 8.90 +/- 0.45.

How to run (Strata >= 0.1.75):

```
strata --serve --native Ornith-1.5-35B-A3B-16V8D-FTQ-Q2_0.gguf \
  --max-context 262144 --kv q4_0 --prefill auto
```

sha256: `7e25928c59d4b940c54cf49f608367bc46ca15eae925003328c67a8959a7a103`

- All sizes in GiB. Full model name: Ornith-1.5-35B-A3B-16V8D-FTQ.
- **RAM column** = the machine this tier is tuned for, verified the hard way: the
  engine ran the full timed ladder inside MemoryMax cgroup caps of 16, 12, 8, 6
  and 4 GiB with swap off, and decoded identically at every context point.
  A stock 16 GB Windows desktop keeps ~12 GiB free after the OS; this pack needs
  a fraction of that.
- **Protocol.** Greedy (temperature 0); warm + timed rounds under the stated cap
  at every context point; 5 reps for bursts; spread <= 0.5 t/s. Engine strata
  0.1.75 build-q4lite-86 with the flags above, mtp 0; UUID-pinned card; frozen
  session logs and raw jsonl banked with the release kit.
- The quant tag in the filename (Q2_0) is HF's standard-format label so the Hub
  can parse and list this file in quantization search. The actual recipe is as
  described on this card (TQ2_T gate/up + TQP5 down trellis); the tag matches the
  dominant expert rate at the same bits-per-weight.
- Naming: public names state the card tier and family only. The internal
  quant-ladder names live in our engineering records.
