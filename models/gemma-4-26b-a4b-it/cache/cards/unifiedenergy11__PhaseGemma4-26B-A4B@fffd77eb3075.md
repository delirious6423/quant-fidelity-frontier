---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: gguf
thumbnail: https://huggingface.co/unifiedenergy11/PhaseGemma4-26B-A4B/resolve/main/assets/phase_gemma4_26b_cover.png
tags:
  - gemma4
  - moe
  - gguf
  - llama-cpp
  - vulkan
  - kv-cache
  - phaseattn
  - phase-memory-physics
  - fractal-memory
  - long-context
  - 256k
language:
  - en
pipeline_tag: text-generation
---

<p align="center">
  <img src="assets/phase_gemma4_26b_cover.png" alt="PhaseGemma4-26B-A4B: 256K Context in 0.299 GiB KV VRAM with 3-Tier Fractal Memory" width="100%" />
</p>

# PhaseGemma4-26B-A4B (PhaseAttn Engine v16.0: `11.06 GiB` `PhaseWeight H64+Stein` + `8.34x` `O(N)` 120K Multipole + `0.299 GiB` 256K KV, Zero Retraining)

> **NEW in Engine v16.0 (Receipt #20 `bcdb5e0c051e3b56...`, 20/20 Python+Rust `[VALID]`, 12-Page Monograph v7):**
> - **Law XXV (`PhaseWeight H64+Stein` BEATS `UD-Q4_K_M` in `-29.95%` / `-4.73 GiB` Smaller Weights):** Drop-in **`gguf/PhaseGemma4-26B-A4B-PW-Q3-H64-Stein.gguf` (`11.057 GiB` vs `15.784 GiB` `UD-Q4_K_M`, `sha256: 198b9986e007af9f...`)** uses block-64 Sylvester-Hadamard rotation (`PHASEATTN_PW_H64=1`) + native Vulkan `dp4a` `MMVQ_ID` to quantize ALL `60` MoE expert tensors (including `k=704` `ffn_down_exps` where block-256 `Q3_K`/`Q2_K` fail!), scoring **`22/24` on blind Python `CODE-EXEC-24` (`40.97 t/s`), beating BOTH `UD-Q4_K_M` (`21/24`) and `Q3_K` (`20/24`)**!
> - **Law XXIV (`8.34x` Faster 120K Prefill + `+20%` Higher Recall Accuracy Than Full Dense Attention):** Live zero-leaf GPU block-64 bilinear cumulant routing (`PHASEATTN_MULTIPOLE=64 PHASEATTN_MULTIPOLE_MODE=cumulant`) cuts `116,532`-token prefill from **`1,821.7s` (`64.0 tok/s`) down to `218.3s` (`533.8 tok/s` = `8.34x` speedup)**, lifts decode **`1.48x` (`19.71 -> 29.17 t/s`)**, and **beats full dense attention by `+20%` (`7/10` grounded + `5/5` traps vs `5/10` + `5/5` dense)** by pruning `96.5%` of low-free-energy clutter!
> - **Laws XI - XIX Also Included in Engine v16.0:** Z-Score RG Sleep beats uncompressed FP16 (`9/10 vs 8/10`, `2.35x` faster), `k=32` `S_0`-anchored commutative 4-mind algebra (`0.0083` nats, reversible live muting `3/3 -> 0/3 -> 3/3`), `C_V(L23)` 4-phase pre-speech thermometer + zero-token time-cell cure, and `134x` Parseval Latent RG Sleep (`9/10 + 5/5` @ `27.1 t/s`).

**Run Google's fast 4B-active sparse MoE `Gemma 4 26B-A4B` at full native `256K` (`262,144` tokens) in `0.299 GiB` total KV VRAM (`11.36 GiB` total with `PhaseWeight H64+Stein`, or `16.08 GiB` with `UD-Q4_K_M`), with ZERO weight retraining and ZERO manual bias flags.**

- **Base Model:** [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (Apache-2.0, 30 layers: 25 SWA-1024 + 5 Global `256K` `K=V` layers x 2 KV heads, 128 experts, 8 active / ~4B active params)
- **GGUF Weights Packaged (SHA-256 in `MANIFEST_SHA256.json`):**
  - `gguf/PhaseGemma4-26B-A4B-PW-Q3-H64-Stein.gguf` (**NEW v16.0**, `11.057 GiB`, `-29.95%` vs `UD-Q4_K_M`, `22/24` `CODE-24` > `Q4_K_M`, `sha256: 198b9986e007af9f...`, run with `PHASEATTN_PW_H64=1`)
  - `gguf/PhaseGemma4-26B-A4B-UD-Q4_K_M.gguf` (`15.784 GiB`, unmodified `unsloth/gemma-4-26B-A4B-it-GGUF`, Apache-2.0)
- **Engine & Source Code:** [`jacksonjp0311-gif/phase-attn`](https://github.com/jacksonjp0311-gif/phase-attn) ([Engine v16.0 Patch](llamacpp/phaseattn_llamacpp_vulkan_v16_1579b0254.patch) | [v10.0](llamacpp/phaseattn_llamacpp_vulkan_v10_1579b0254.patch) | [v9.0](llamacpp/phaseattn_llamacpp_vulkan_v9_1579b0254.patch))
- **12-Page Unified Monograph v7 (Laws I-XXVI, 20 Receipts, `X1-X28`):** [paper/physics_of_intelligence_monograph.pdf](paper/physics_of_intelligence_monograph.pdf) | **7-Page Phase Memory Physics White Paper:** [paper/phase_memory_physics_whitepaper.pdf](paper/phase_memory_physics_whitepaper.pdf)
- **Cryptographic Proofs (Rust + Python SHA-256 Verified):** [Receipt #20 (v16.0)](receipts/phaseattn_v16_multipole_phaseweight_receipt.json) (`sha256: bcdb5e0c051e3b56...`) | [Receipt #17 (v14.0 MLA)](receipts/phaseattn_v14_live_vulkan_mla_receipt.json) | [Receipt #15 (v12.0 Time/C_V)](receipts/phaseattn_v12_neural_time_and_geometry_receipt.json) | [Receipt #13 (v10.0)](receipts/phaseattn_v10_intelligence_physics_receipt.json) | [Receipt #12 (v9.0)](receipts/phaseattn_v9_fractal_thermodynamics_receipt.json)
- **Sibling Releases:** [`unifiedenergy11/PhaseGlimmer-30B`](https://huggingface.co/unifiedenergy11/PhaseGlimmer-30B) | [`unifiedenergy11/PhaseLFM3-1.7B-Zorai`](https://huggingface.co/unifiedenergy11/PhaseLFM3-1.7B-Zorai) | [`unifiedenergy11/PhaseGemma4-31B`](https://huggingface.co/unifiedenergy11/PhaseGemma4-31B) | [`unifiedenergy11/PhaseQwen4-35B-A3B`](https://huggingface.co/unifiedenergy11/PhaseQwen4-35B-A3B)

<p align="center">
  <img src="assets/phase_gemma4_26b_proof_card.svg" alt="PhaseGemma4-26B-A4B Verified Radeon 8060S Scorecard" width="100%" />
</p>

---

## Verified Bare-Metal Scorecard (AMD Radeon 8060S, Vulkan 1.4, Zero Manual Bias Flags)

| Live `Gemma 4 26B-A4B` Benchmark (Radeon 8060S) | Stock FP16 (`5.293 GiB`/256K) | `v9_keqv_q2` (`0.505 GiB`) | **`v9_3tier_fractal` (`0.299 GiB`, L1/L2/L3 + Auto)** |
| :--- | :---: | :---: | :---: |
| **Live `256K` (`262,144` tok) Global KV VRAM** | `5,120.00 MiB` (`5.000 GiB`) | `456.25 MiB` (`11.22x` cut) | **`245.31 MiB` (`0.240 GiB`, `20.87x` cut)** |
| **Live `256K` SWA (25 Layers) KV VRAM** | `300.00 MiB` (`0.293 GiB`) | `60.94 MiB` (`phase_q3`) | **`60.94 MiB` (`phase_q3`)** |
| **Live `256K` Total KV VRAM** | `5,420.00 MiB` (`5.293 GiB`) | `517.19 MiB` (`10.48x` cut) | **`306.25 MiB` (`0.299 GiB`, `17.70x` cut)** |
| **Total Model + Full `256K` KV Footprint** | `21.077 GiB` | `16.289 GiB` | **`16.083 GiB`** (`5.0 GiB` saved!) |
| **`llama-bench` `16K` Decode (`tg32`)** | `33.28 t/s` (`56.98s` wall) | `25.83 t/s` (`53.96s` wall) | **`38.26 t/s` (`+15.0%` faster than FP16, `50.76s`)** |
| **`llama-bench` `32K` Decode (`tg32`)** | `31.04 t/s` (`178.10s` wall) | `27.51 t/s` (`168.07s` wall) | **`32.01 t/s` (`+3.1%` faster than FP16, `165.85s`)** |
| **Blind `CODE-EXEC-24` (Real Python Execution)** | `22 / 24` (`91.67%`) in `228.42s` | `22 / 24` (`91.67%`) in `189.35s` | **`22 / 24` (`91.67%`) in `182.87s` (`20.0%` faster, exact pass/fail map!)** |
| **`16K / 32K / 64K` 10-Needle `.phasepkt` Swarm** | Uncompressed baseline | `10 / 10` (`0` edits @ 16K) | **`10/10`, `10/10`, `10/10` (`30/30`, `0` edits, `25.2-32.0 t/s`, `0.18-0.47s` restore)** |
| **`128K` (`122,261` tok) `.phasepkt` Swarm** | `1,650.6s` re-prefill | - | **`9/10` exact / `10/10` located (`1` char edit), `1.73s` restore (`954.1x` faster!), `22.05 t/s`** |

---

## Why Engine v9.0 Works With Zero Retraining & Zero Manual Bias Flags

1. **Breakthrough #6 (1.60x Lossless Algebraic `K=V` Fusion, `PHASEATTN_GEMMA4_KEQV=1`):** All 5 global layers (`blk.5, 11, 17, 23, 29`) have `k_eq_v = true` (`wv = None`) and `384` exact NeoX NoPE dims. Folding $\gamma_{K,\text{nope}}$ into $Q_{\text{nope}}$ stores one `H64`-aligned `640`-dim buffer (`[K_rope(128) | V_nope(384) | V_rope_src(128)]`) with zero-copy Vulkan FlashAttention.
2. **Law VI (Zero-Flag REM-Thermometer Self-Calibration, Default ON):** Uses the exact FP16 working frontier as a per-head live thermometer ($\phi_f(h) = \text{LSE}_f(h) - \ln(n_{\text{front}})$) to compute $\Delta b_{\text{auto}}(h) = -\text{clamp}(\eta [1.5 + \sqrt{2 \ln N_{\text{eff}}}\,\text{ReLU}(1.8 - \phi_f(h))], 0, 4.8)$ in 4 tiny GPU ops with zero extra KV passes (`40/40` exact across `31B` + `26B-A4B`, `7.2148` PPL on `Qwen4-35B`).
3. **Law VII (3-Tier Fractal Memory, `L1 FP16[512] -> L2 phase_q2[8192] -> L3 phase_e8[256K]`):** Exact 3-way online-softmax LSE merge with zero-copy quantized ring masking (`self_mid_mask`) splits active session memory from deep archive scans across the GPU for natural Split-K speedups (`+15.0%` faster than Stock FP16 at 16K!) and cliff immunity (`6/10 -> 10/10` under `-3.5` bias stress).

---

## Quick Start (Build & Run in 2 Minutes)

```bash
# 1. Build PhaseAttn Engine v16.0 on upstream llama.cpp (commit 1579b0254, Vulkan / CPU / CUDA):
git clone https://github.com/ggml-org/llama.cpp.git phase-attn-llamacpp
cd phase-attn-llamacpp
git checkout 1579b0254
git apply /path/to/llamacpp/phaseattn_llamacpp_vulkan_v16_1579b0254.patch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server llama-cli llama-bench -j

# 2. FLAGSHIP v16.0: 11.06 GiB PhaseWeight H64+Stein + O(N) 8.34x Multipole + 0.299 GiB 3-Tier Fractal 256K KV (11.36 GiB TOTAL!):
PHASEATTN_PW_H64=1 PHASEATTN_MULTIPOLE=64 PHASEATTN_MULTIPOLE_MODE=cumulant \
  PHASEATTN_GEMMA4_KEQV=1 PHASEATTN_SWA_TYPE=phase_q3 PHASEATTN_FRONTIER=512 PHASEATTN_MID_TIER=8192 PHASEATTN_MID_TYPE=phase_q2 \
  ./build/bin/llama-server -m gguf/PhaseGemma4-26B-A4B-PW-Q3-H64-Stein.gguf \
  -ngl 99 -fa on -c 262144 -b 512 -ub 512 -ctk phase_e8 -ctv phase_e8 --reasoning-budget 0

# 3. Unmodified Q4_K_M + 8.34x O(N) Multipole + 0.505 GiB 2-Tier phase_q2 256K:
PHASEATTN_MULTIPOLE=64 PHASEATTN_MULTIPOLE_MODE=cumulant \
  PHASEATTN_GEMMA4_KEQV=1 PHASEATTN_SWA_TYPE=phase_q3 PHASEATTN_FRONTIER=512 \
  ./build/bin/llama-server -m gguf/PhaseGemma4-26B-A4B-UD-Q4_K_M.gguf \
  -ngl 99 -fa on -c 262144 -b 512 -ub 512 -ctk phase_q2 -ctv phase_q2 --reasoning-budget 0
```

## Honest Scope & Boundaries

- At `122,261` tokens (`128K`) in pure `1.125`-bit E8 (`0.226 GiB` global @ 256K), all `10/10` needles are located with `9/10` exact (`1` single character edit) on both live 3-Tier (`21.57 t/s`) and cold `1.73s` `.phasepkt` restore (`22.05 t/s`).
- `Gemma 4 26B-A4B-it` is a reasoning model; use `--reasoning-budget 0` when deterministic direct outputs are desired.
- Biphasic / 3-Tier rings require single-slot decoding (`-np 1`) and `-ub <= W_front`. Set `PHASEATTN_ARCH_LSE_BIAS=0` to disable zero-flag auto-calibration for ablations.

## Attribution & License

- **License:** Apache-2.0 (see [LICENSE](LICENSE))
- **Base Weights:** Google DeepMind (`google/gemma-4-26B-A4B-it`, Apache-2.0)
- **GGUF Quantization:** Unsloth (`unsloth/gemma-4-26B-A4B-it-GGUF`, Apache-2.0)
- **PhaseAttn Engine v9.0, 3-Tier Fractal Memory, REM-Thermometer Law, & Receipts:** James Jackson (`@unifiedenergy11`)
