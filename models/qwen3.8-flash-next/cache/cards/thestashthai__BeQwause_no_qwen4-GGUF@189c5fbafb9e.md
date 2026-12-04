---
base_model: Qwen/Qwen3.8-Flash-Next
tags:
  - gguf
  - qwen4exp
  - moe
  - looped-lm
  - dynamic-quantization
  - adamant
  - basalt
license: other
license_name: qwen-community-1.0
license_link: LICENSE
---

# BeQwause_no_qwen4-125B-LoopUD-IQ2_XL (GGUF)

🌱 **A [Canopy Seed](https://canopyseeds.com) project** · [Full write-up](https://canopyseeds.com/knowledge/broot-65b-looped-quant/) · [LoopREAP paper](https://canopyseeds.com/knowledge/loopreap-looped-moe-pruning/) · [BoB on GitHub](https://github.com/tyoung515-svg/bob) · [The Broot family](https://huggingface.co/collections/thestashthai/the-broot-looped-moe-family-6b103189e5212571902dbb5b)

*Named in loving impatience while waiting for Qwen 4.*

**BeQwause_no_qwen4** is a **64 GB-RAM-safe, Loop-Aware Dynamic Quant (`LoopUD-IQ2_XL`, `70.71 GiB`, `3.43 BPW`)** of `Qwen3.8-Flash-Next` (`125B-A6B`, `512` experts, `48` layers), engineered specifically for **T=2 Recurrent-Depth Looping** in [Adamant](https://github.com/nixcat-dev/adamant) / [Basalt](https://github.com/jesdga95/basalt) on consumer GPUs (tested on a single RTX 4070 Ti SUPER 16 GB + 64 GB DDR5).

- **Companion 65B Lineup (256 experts):** [thestashthai/Broot-65B-A6B-GGUF](https://huggingface.co/thestashthai/Broot-65B-A6B-GGUF)
- **Full Technical Write-Up & Media:** [Canopy Seed: Broot-65B Loop-Aware Dynamic Quantization](https://canopyseeds.com/knowledge/broot-65b-looped-quant/)
- **Inference Engine:** [Adamant](https://github.com/nixcat-dev/adamant) by nixcat-dev, an Ada Lovelace / Ampere fork of [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo, which is itself a fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221 (all MIT). Our `T=2` loop-adapter support is a separate local patch set on top of Adamant.

---

## Quantization Recipe (`LoopUD-IQ2_XL`)

Calibrated from `unsloth/Qwen3.8-Flash-Next-GGUF` `Q8_0` (`175.3 GiB`) using `imatrix_unsloth.gguf_file` (`926/926` entries):

| Component | Quantization | Purpose |
| :--- | :--- | :--- |
| **Loop Core (`L16–L31`) + Final Layer (`L47`)** | `IQ3_XXS` (`gate`/`up`) + `IQ4_NL` (`down`) | Protects the 16-layer recurrent core traversed twice under `T=2` looping |
| **Non-Loop Layers (`L00–L15`, `L32–L46`)** | `IQ2_S` (`gate`/`up`) + `Q2_0` (`down`) | Keeps total MoE expert footprint at **`38.79 GiB`** (64 GB RAM safe) |
| **Dense Backbone / Attention / Shared Experts / Output** | `Q8_0` / `BF16` / `F32` | Preserves routing, hyper-connections, and attention stability |
| **PLE (`per_layer_token_embd`)** | `IQ4_NL` (`~27 GiB`) | Streamed from RAM/disk on lookup; zero VRAM cost |

Exact tensor-type recipe included in [`recipes/qfn_loop_ud_iq2_xl.txt`](recipes/qfn_loop_ud_iq2_xl.txt).

---

## Verified Benchmarks (`T=2` Looped, RTX 4070 Ti SUPER 16 GB + 64 GB RAM)

Evaluated on our 26-task programmatic suite (10 Olympiad Math + 8 Unit-Tested Python Coding + 8 BoB/Hermes Tool-Calling Harness) and 5,100-token WikiText-2 perplexity (`ppl_gate.py`):

| Model (`T=2` Looped) | Experts Size | Total Score | Math | Code | Harness | Decode tok/s | MTP Accept | WikiText-2 PPL (`T=1` / `T=2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BeQwause_no_qwen4` (`LoopUD-IQ2_XL`)** | `38.79 GiB` | **`24/26`** | 9/10 | **8/8 (100%)** | 7/8 | **`70.9`** | **`74.8%`** | `3.907` / `4.242` |
| `Broot-65B LoopUD-IQ4_XS` (`256` exp) | `29.00 GiB` | **`25/26`** | 10/10 | **8/8 (100%)** | 7/8 | `58.4` | `71.3%` | `7.226` / `7.637` |
| `Qwen3.8-FN UD-IQ2_XS` (Unsloth ref) | `38.79 GiB` | **`26/26`** | 10/10 | **8/8 (100%)** | 8/8 | `74.3` | — | `2.530` / `2.742` |

### Honest Engineering Takeaway
- **Strengths:** Hits **8/8 (100%)** on unit-tested algorithmic Python coding and **`74.8%` MTP acceptance** at **`70.9 tok/s`** inside 64 GB RAM.
- **Trade-off Discovered:** On 512 experts constrained to a `38.79 GiB` expert budget, spending `IQ4_NL` (`4.5 bpw`) across all 16 loop-core `ffn_down_exps` forced early feature layers (`L00–L04`) and late layers (`L32–L46`) down to non-imatrix `Q2_0`, raising WikiText-2 PPL (`3.907` vs. `2.530` for Unsloth `UD-IQ2_XS`, which protects early/late layers with imatrix-weighted `IQ2_XS`). Future `v2` 512-expert LoopUD recipes will keep `L00–L04` and `L40–L47` at `IQ3/IQ4` alongside the `L16–L31` loop core.

---

## Files in This Repo

- `BeQwause_no_qwen4-125B-LoopUD-IQ2_XL.gguf` (`70.71 GiB`) — Full 512-expert `LoopUD-IQ2_XL` GGUF
- `recipes/qfn_loop_ud_iq2_xl.txt` — Exact `llama-quantize --tensor-type-file` recipe

---

## 📜 License

| Part | License |
|---|---|
| `*.gguf` model file | **Qwen Community License 1.0.** It is a derivative work of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), quantized from Unsloth's GGUF of it. Full text in [`LICENSE`](LICENSE); keep it with any copy you share. |
| `recipes/` | **Apache-2.0**, our own work. Text in [`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0). |

The Qwen Community License has conditions for Model-as-a-Service and AI Work Assistant businesses, and for very large commercial products. Read it before commercial use. *This is a pointer, not legal advice.*
