---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: safetensors
tags:
  - qwen3
  - multimodal
  - vision
  - fp6
  - volta
  - sm70
  - sm75
  - sm80
  - sm86
  - v100
  - a100
  - voltasm
model-index:
  - name: Qwen3.8-27B-V100-FP6-Diamond
    results:
      - task:
          type: text-generation
          name: Multi-Domain Reasoning (T=1 Base + DFlash2, R0)
        dataset:
          name: strat60 4-Domain Blind Test (N=60, seed=2026)
          type: MidhatN/Qwen3.8-27B-V100-FP6-Diamond
          split: test
        metrics:
          - name: 4-Domain Macro Accuracy (R0)
            type: accuracy
            value: 48.89
          - name: Coding Accuracy (R0, n=15)
            type: accuracy
            value: 60.0
          - name: Natural Science Accuracy (R0, n=15)
            type: accuracy
            value: 26.67
          - name: Mathematics Accuracy (R0, n=15)
            type: accuracy
            value: 68.89
          - name: Hard Reasoning Accuracy (R0, n=15)
            type: accuracy
            value: 40.0
        source:
          name: eval_results/eval_summary.json
          url: https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond/blob/main/eval_results/eval_summary.json
      - task:
          type: text-generation
          name: Multi-Domain Reasoning (T=1 + ACE/GEPA RSI, R3_base_rsi)
        dataset:
          name: strat60 4-Domain Blind Test (N=60, seed=2026)
          type: MidhatN/Qwen3.8-27B-V100-FP6-Diamond
          split: test
        metrics:
          - name: 4-Domain Macro Accuracy (R3_base_rsi)
            type: accuracy
            value: 58.33
          - name: Coding Accuracy (R3_base_rsi, n=15)
            type: accuracy
            value: 66.67
          - name: Natural Science Accuracy (R3_base_rsi, n=15)
            type: accuracy
            value: 33.33
          - name: Mathematics Accuracy (R3_base_rsi, n=15)
            type: accuracy
            value: 66.67
          - name: Hard Reasoning Accuracy (R3_base_rsi, n=15)
            type: accuracy
            value: 66.67
        source:
          name: eval_results/eval_summary.json
          url: https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond/blob/main/eval_results/eval_summary.json
      - task:
          type: text-generation
          name: Held-Out Quantization Quality vs BF16
        dataset:
          name: 4-Domain Disjoint Holdout (4,096 tok)
          type: MidhatN/Qwen3.8-27B-V100-FP6-Diamond
          split: test
        metrics:
          - name: Perplexity (V100-FP6-Diamond)
            type: perplexity
            value: 4.7339
          - name: Relative Perplexity Delta vs BF16 (%)
            type: rel_ppl_pct
            value: 0.243
          - name: Top-1 Argmax Agreement vs BF16 (%)
            type: accuracy
            value: 97.71
        source:
          name: diamond_eval_report.json
          url: https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond/blob/main/diamond_eval_report.json
---

# Qwen3.8-27B-V100-FP6-Diamond

**Multimodal `V100-FP6 (E2M3)` + `INT8 g=64` Diamond Quantization of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) — Built for Pre-FP8 NVIDIA Tensor Core GPUs (`SM70` Volta, `SM75` Turing, `SM80` A100/A30, `SM86` RTX 3090/A40/A6000/A10/A5000) and Native Zero-Dependency [`voltasm`](https://github.com/midhatn/voltasm) Execution.**

> **License:** `Apache-2.0` | **Base Model:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`rev: 37561816e66b5b9153b1b64c10968c18c1e6f4a0`) | **Format:** `diamond-vfp6-v2` (backward-compatible `v1` available at `--revision f7586d085ddd66a41e104b210c99efe1cb7ad2de`) | **Runtime:** [`midhatn/voltasm`](https://github.com/midhatn/voltasm) (`main`, native `v1`/`v2`/`v3`, `TP=2` & `--single-card` `TP=1`) | **Checksums:** [`SHA256SUMS`](SHA256SUMS)
>
> **Recommended flagship for `2× V100-16GB` NVLink (`TP=2`) and `1× V100-32GB` (`--single-card`):** Stay on this repository (`Diamond v2`, `22.31 GiB`, multimodal, `89/102` no-think / `33/40` think). **Only have a single `1× Tesla V100-16GB`?** Use the compact text-only edition **[`MidhatN/Qwen3.8-27B-V100-Diamond-v3`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-Diamond-v3)** (`13.85 GB`, hybrid `INT3 g=128`, fits `1× 16 GB` with `32K` ctx via `--single-card` — note `v3` is *not* a quality replacement for `v2`). See the [`Diamond v1 → v2 → v3` Engineering Manual](https://github.com/midhatn/voltasm/blob/main/docs/DIAMOND_V1_TO_V3_MANUAL.md).

---

## What Is Included in This Unified Repository

Everything required for text generation, lossless speculative decoding, long-context (`256K`), and multimodal vision runs directly out of this repository with zero conversion:

- **`6` Unified Shards (`22.31 GiB` / `23.96 GB` vs `51.7 GiB` BF16 — `2.32×` smaller):**
  - **`288× V100-FP6 (E2M3, g=64 FP16)`** Distance-8 `{s, m0}` zero-gap bitplanes (`48× linear_attn.in_proj_qkvz`, `48× self_attn.{q,k,v}_proj`, `192× mlp.{gate,up,down}_proj`).
  - **`66× INT8 (g=64, v2 offset-binary uint8 0x4800 - 9.0h, scale_shift=128.0)`** sensitive projections (`48× linear_attn.out_proj`, `16× self_attn.o_proj`, `embed_tokens`, and `FR-Spec`-permuted `lm_head`).
  - **All `333/333` lossless FP16/FP32 Vision Encoder (`model.visual.*`) tensors** + `preprocessor_config.json` + `video_preprocessor_config.json` intact (zero vision quantization loss; `0.9999997839` cosine similarity vs standalone `mmproj-F16.gguf`).
  - Intact FP16/FP32 `in_proj_a`/`in_proj_b`, `conv1d`, `A_log`, `dt_bias`, `RMSNorm`, all `15` `mtp.*` multi-token prediction tensors (including `mtp.layers.0.*`), `fr_spec.{perm_to_vocab,vocab_to_perm}` permutation LUTs, and verbatim upstream tokenizer files (`vocab.json`, `merges.txt`, `tokenizer.json` with `"truncation": null`, `tokenizer_config.json`, `chat_template.jinja`).
- **Co-Quantized Lossless `DFlash2` Speculative Drafters** (from [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)):
  - [`dflash2/`](dflash2/): `V100-FP6 (E2M3)` primary drafter (`1.431 GiB`).
  - [`dflash2_fp8/`](dflash2_fp8/): `FP8-E4M3` rowwise drafter (`1.798 GiB`).
- **Optional `512K` KV Value-Centering Sidecar ([`kv_v_center.safetensors`](kv_v_center.safetensors), `64 KiB` payload / `65,936 B`):** Multi-domain calibrated per-channel `V` mean `mu` (`F32 [16, 4, 256]`, `32 KiB/GPU` under `TP=2`), auto-loaded by `./voltasm --kv-fp4-nope` (`--no-kv-v-center` to disable). Zero inner-loop FLOPs and zero extra KV bytes (`+3.52 dB` pooled FP4-E2M1 `g=32` SQNR / `-55.5%` MSE across `16/16` full-attention layers; details below).
- **Optional Long-Context D-LSA Sparse-Attention Router Sidecar ([`dlsa_router.safetensors`](dlsa_router.safetensors), `10.55 MiB` payload / `11,060,992 B`):** Opt-in offline-distilled routing projection (`d_idx=64` FP16 + FP32 salience/temp/head-bias) for all `16` full-attention layers (`1,024` local + top-`256` far `16`-tok blocks = `4,096` far KV tokens), achieving `+0.018%–0.348%` PPL delta and **`100.0%` multi-needle MRCR recall across `32K–128K`** with zero base-model retraining.
- **`voltasm` Format Compatibility (`v1` vs `v2`):** This `main` branch uses **`diamond-vfp6-v2`** (`uint8` `INT8 g=64` bitplanes with `0x4800 - 9.0h` offset-binary unpack and `i8g64_scale_shift=128.0` in `.safetensors` `__metadata__`). Use a `v2`-capable [`voltasm`](https://github.com/midhatn/voltasm) build, or pass `--revision f7586d085ddd66a41e104b210c99efe1cb7ad2de` if pinning an older `diamond-vfp6-v1` engine (`vfp6_codec.py` auto-detects both `v1` and `v2` transparently).
- **Reference Codec, Integrity Manifest & Evaluation Artifacts:** [`vfp6_codec.py`](vfp6_codec.py) (standalone zero-dependency bit-exact decoder), [`quantize_config.json`](quantize_config.json), [`SHA256SUMS`](SHA256SUMS) (`49` file checksums), [`diamond_eval_report.json`](diamond_eval_report.json), [`looper_fpsolve/looper_fpsolve_gate.json`](looper_fpsolve/looper_fpsolve_gate.json), [`eval_results/eval_summary.json`](eval_results/eval_summary.json), and [`eval_results/split_manifest.json`](eval_results/split_manifest.json).
- **Gated & Excluded Sidecars (`0` `loop_adapter/` or `dmtp/` Files — Kept Lean):**
  - *Recurrent loop adapter (`loop_adapter/`):* Under the open-gate quality criterion for this release, audited external [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) `v3.1` (`ckpt_200.safetensors`) weights are **not uploaded** (`0` files under `loop_adapter/`): weight telemetry showed near-identity collapse (`workspace_entry.g_state_base` RMS = `0.006996`, rounded to `0.00700` in `eval_summary.json`; `mixer.gamma` RMS = `0.00616–0.00695`; `mean |tanh(g_state)| = 0.01536` [`1.54%`]; `98.46%` identity pass-through — full audit below). The opt-in `.dloop` v3 engine ships natively in [`midhatn/voltasm`](https://github.com/midhatn/voltasm).
  - *Other excluded candidates:* External `Piggy12/Qwen3.8-27B-DMTP` `iter3634` (`-5.51%` pooled `T=0.0+0.6` `NO-GO`) and `FR-Spec 32K` `lm_head` re-permutation (`+0.56 pp` lift over existing causal `supp[512]`, `NO-GO`) failed pre-upload real-data gates and are excluded to keep this repository lean.

### Memory Fit Across Pre-FP8 Tensor Core GPUs

At **`22.31 GiB`** (vs `51.7 GiB` BF16), this checkpoint fits on:
- **Single `A100-40GB` (`SM80`)** — proven on live `A100-SXM4-40GB`, where BF16 OOMs
- **Single `V100-32GB` (`SM70`)** or **`2× V100-16GB` (`SM70`, `TP=2`, `~11.5 GiB/GPU` peak runtime VRAM = `11,812 MiB/GPU`)**
- **Single `RTX 3090 24GB` / `A40 48GB` / `A6000 48GB` / `A10 24GB` / `A5000 24GB` (`SM86`)**
- **Turing (`SM75`)** FP16 Tensor Core GPUs (multi-GPU / 24–48 GB class)

---

## 1-Command Quickstarts with [`./voltasm`](https://github.com/midhatn/voltasm)

Build [`midhatn/voltasm`](https://github.com/midhatn/voltasm) in seconds using **only `nasm` and `ld`** (zero C/C++, zero `libc`, zero `libcuda.so`, zero `cuBLAS`, zero `NCCL`). For the full set of copy-paste production recipes (`--serve`, coding agents, `256K–512K` context, ACE/GEPA reasoning, sampled generation, vision, `B=16` batching, and GGUF), see [`docs/RECIPES.md`](https://github.com/midhatn/voltasm/blob/main/docs/RECIPES.md).

```bash
git clone https://github.com/midhatn/voltasm.git && cd voltasm && make
huggingface-cli download MidhatN/Qwen3.8-27B-V100-FP6-Diamond --local-dir ./Qwen3.8-27B-V100-FP6-Diamond
(cd Qwen3.8-27B-V100-FP6-Diamond && sha256sum -c SHA256SUMS)
```

### 1. Text Generation (`11,812 MiB/GPU`, auto-enables `--kv-q8` & native HF tokenizer)
```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond -p "Explain Volta Tensor Cores concisely." -n 256
```

### 2. Lossless `DFlash2` Speculative Decoding (`12,668 MiB/GPU`, up to `489.31 tok/s` = `11.6×` `llama.cpp`)
```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 64k \
  -p "Write a lock-free ring buffer in Rust." -n 256
```

### 3. Native Zero-VRAM Vision (`--image`, `0.00 MiB` explicit ViT VRAM, `289.07 tok/s` lossless `DFlash2`)
```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --image input.ppm -p "Read every line of text and code in this image verbatim." -n 256
```
*(Convert PNG/JPEG to binary `P6` PPM via `ffmpeg -i input.png input.ppm` or `convert input.png ppm:input.ppm`.)*

### 4. `256K` (`262,144`) Long Context (`15,767 MiB/GPU` on Dual V100-16GB — `617 MiB/GPU` margin)
```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --max-seq 262144 --kv-q8 --rope-fp64 --embed-host \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 32k --spec auto \
  -p "Summarize the key findings:" -n 256
```

### 5. Optional `kv_v_center.safetensors` (`64 KiB`) — `512K` (`--kv-fp4-nope`) Value Centering
`./voltasm --kv-fp4-nope` (`-41.18%` KV VRAM, unlocking `512K` context on `2× V100-16GB`) **automatically loads** [`kv_v_center.safetensors`](kv_v_center.safetensors) (`64 KiB` `F32 [16, 4, 256]` per-channel `V` mean `mu`, `32 KiB/GPU`, `0` inner-loop FLOPs, `0` extra KV bytes; pass `--no-kv-v-center` to opt out):

```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --max-seq 524288 --kv-fp4-nope --rope-fp64 --embed-host \
  -p "Summarize the key findings:" -n 256
```

| `kv_v_center.safetensors` Verification (`FP4-E2M1 g=32`, `16/16` FA layers improved, `0` regressions) | Uncentered | Centered | Delta |
|---|---:|---:|---:|
| **Pooled `FP4-E2M1 g=32` SQNR / MSE** (`2,197` held-out multi-domain tok) | `19.61 dB` | **`23.13 dB`** | **`+3.52 dB` (`-55.5%` MSE)** |
| **Layer 59 (`FA14`, `35.9%` fixed-mean energy)** | baseline | **`+2.31 dB`** | **`-41.2%` MSE** |
| **Layer 63 (`FA15`, `79.9%` fixed-mean energy)** | baseline | **`+7.00 dB`** | **`-80.0%` MSE (`5.0×` lower)** |
| **Live Dual-V100 Greedy First-Div / Pos-Agree vs `Q8_0_64`** (`5` prompts, `593–2,439` tok) | `69.6 tok` / `54.5%` | **`90.0 tok` / `69.8%`** | **`+20.4 tok` / `+15.4 pp`** (`prose`: `24 → 126`) |
| **Live Dual-V100 Teacher-Forced Top-1 vs `Q8_0_64`** (`40` disjoint prefix cuts) | `38/40` (`95.0%`) | **`40/40` (`100.0%`)** | **`+5.0 pp` (`+2W / 0L`)** |
| **Live Dual-V100 `--kv-fp4-nope` Decode `ABBA`** (`127` tok; `512K` boot `76.31 tok/s`) | `75.96 tok/s` | **`75.89 tok/s`** | **`-0.09%`** (`64/64` `DFlash2` parity @ `262.5 tok/s`, `tau=4.50`) |

### Recommended Thinking-Mode Sampling (`generation_config.json`)

| Regime | `temperature` | `top_p` | `top_k` | Use Case & Provenance |
|---|---:|---:|---:|---|
| **Official Default (`generation_config.json`)** | `1.0` | `0.95` | `20` | Upstream `Qwen/Qwen3.8-27B` thinking generation (`do_sample: true`, `eos_token_id: [248046, 248044]`) |
| **Multi-Sample Eval / Voting (`avg@k`, `Maj@k`)** | `0.6` | `0.95` | `20` | Deterministic seeded sampling (used for `AIME 2025 avg@3`, `R0_cm`, and `R3_base_rsi` voting) |
| **Deterministic Greedy** | `0.0` | `1.0` | — | Reproducible single-pass benchmarks and bit-exact `B=1 == DFlash2` parity verification |

*Tokenizer verification:* `tokenizer.json` ships verbatim from upstream with `"truncation": null` (`sha256: 0997f410c57a1f4e...`, full hash in [`SHA256SUMS`](SHA256SUMS)), ensuring long-context inputs are never silently clipped before reaching `--max-seq`.

---

## Multi-Domain Intelligence & Verifiable RSI Evaluation (Live Dual-V100)

Directly measured on **`2× Tesla V100-SXM2-16GB`** (`SM70`, `TP=2` NVLink `NV6`, Driver `580.196.07`, native `./voltasm --serve` `main @ 719f77c`, `--dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --max-seq 8192 --prefix-cache 4096`, `calibrated: true`, `thermal_throttled: false`, `0% / 0 MiB` idle preflight, total wall-clock `101.43 min`).

- **Locked Zero-Leakage Split (`strat60`, `seed=2026`):** `N_dev = 24` (`6/domain`) and `N_test = 60` (`15/domain`), derived deterministically from the locked `strat240` benchmark registry (`parent manifest_sha256: 4e4ecd7e31502306...`, `split manifest_sha256: e84aaaad54e14001...`) with **`0.00%` non-rubric 8-gram overlap** (`0` shared unique 8-grams between `dev` and `test`, and `0` shared unique 8-grams between evolved playbooks and blind `test`).
  - **Coding (`n=15`):** `10` `evalplus/humanevalplus` (`max_tokens=1536`) + `5` `livecodebench/code_generation_lite` v6 (`4096`).
  - **Natural Science (`n=15`):** `12` `m-a-p/SuperGPQA` Hard (`4` Physics / `4` Chemistry / `4` Biology, `2048`) + `3` `fingertap/GPQA-Diamond` (`1/1/1`, `3072`) — exact **`5/5/5` Physics / Chemistry / Biology** balance.
  - **Mathematics (`n=15`):** `11` `HuggingFaceH4/MATH-500` (`2048`) + `4` `MathArena/aime_2025` (`4096`, `avg@3` at `T=0.6, top_p=0.95, top_k=20`, seeds `2026, 2027, 2028` — `23` math trials, yielding `68` paired trials across all four domains).
  - **Hard Reasoning (`n=15`):** `11` `TIGER-Lab/MMLU-Pro` (`2048`) + `4` `livebench/reasoning` (`2048`).
- **Strict Stop-Only Grading:** Any trial hitting `max_tokens` without closing `</think>` receives score `0.0`; per-arm truncation rates are reported below.
- **Reproducible Raw Artifacts:** [`eval_results/eval_summary.json`](eval_results/eval_summary.json) | [`eval_results/split_manifest.json`](eval_results/split_manifest.json).

### Controlled 5-Arm Ablation Results (`N_test = 60` Blind Items / `68` Paired Trials)

| Arm | Coding (`n=15`) | Nat. Science (`n=15`; P/C/B) | Math (`n=15`; M500/AIME) | Hard Reason. (`n=15`) | 4-Domain Macro Avg [95% CI] | Δ vs `R0` (`p_boot` / `p_McNemar`) | Paired Flips (`+W/-L`) | Mean `<think>` Tok (Ratio) | Trunc (`length`) | Dual-V100 Wall (`s/prob`) | Eff. Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`R0`: `T=1` Base + `DFlash2`** | `60.00%` | `26.67%` (`20/40/20`) | `68.89%` (`72.7/58.3`) | `40.00%` | **`48.89%`** `[37.2, 60.6]` | baseline | — | `1,376` (`1.00×`) | `22/60` (`36.7%`) | **`5.57 s`** | **`305.9`** |
| **`R0_cm`: `T=1` (2×) + `DFlash2`** | `60.00%` | `26.67%` (`20/40/20`) | `68.89%` (`72.7/58.3`) | `60.00%` | **`53.89%`** `[42.2, 65.6]` | `+5.00 pp` (`0.0688` / `0.2500`) | `+3 / -0` | `2,761` (`2.01×`) | `20/60` (`33.3%`) | **`11.34 s`** | **`294.3`** |
| **`R1`: `T=2` `v3.1` Loop (audit)** | `66.67%` | `26.67%` (`0/40/40`) | `66.67%` (`72.7/50.0`) | `46.67%` | **`51.67%`** `[40.0, 63.3]` | `+2.78 pp` (`0.4466` / `1.0000`) | `+3 / -2` | `1,355` (`0.99×`) | `21/60` (`35.0%`) | `16.05 s` | `106.8` |
| **`R2`: `T=2` `v3.1` + `LoopCD` (`ω=0.25`)** | `60.00%` | **`40.00%`** (`20/60/40`) | `66.67%` (`72.7/50.0`) | `53.33%` | **`55.00%`** `[43.3, 66.7]` | `+6.11 pp` (`0.0334` / `0.3750`) | `+4 / -1` | **`1,301` (`0.95×`)** | `18/60` (`30.0%`) | `15.46 s` | `106.8` |
| **`R3_base_rsi` (`R3a` in charts): `T=1` + `RSI` + Verifier** | **`66.67%`** | `33.33%` (`20/60/20`) | `66.67%` (`72.7/50.0`) | **`66.67%`** | **`58.33%`** `[46.7, 70.0]` | **`+9.44 pp`** (`0.0034` / `0.1250`) | **`+6 / -1`** | `3,663` (`2.66×`) | **`17/60` (`28.3%`)** | **`14.89 s`** | **`298.4`** |

**Sub-benchmark & statistical notes:**
- **Per-source breakdown:** On `R0`, scores are HumanEval+ `80.0% (8/10)`, LiveCodeBench v6 `20.0% (1/5)`, SuperGPQA Hard `33.3% (4/12)`, GPQA-Diamond `0.0% (0/3, all 3 hit the 3,072-token cap)`, MATH-500 `72.7% (8/11)`, AIME 2025 `58.3% avg@3` (`7/12` trials), MMLU-Pro `45.5% (5/11)`, and LiveBench Reasoning `25.0% (1/4)`. On `R3_base_rsi` (`R3a`), MMLU-Pro rises to `72.7% (8/11)`, LiveBench Reasoning to `50.0% (2/4)`, LiveCodeBench v6 to `40.0% (2/5)`, and GPQA-Diamond to `33.3% (1/3)`, while AIME 2025 shifts to `50.0% avg@3` (`6/12` trials).
- **Paired flips & tests:** Table `p_boot` and delta CIs come from `stats.key_contrasts` (`10,000`-resample paired macro bootstrap) in [`eval_summary.json`](eval_results/eval_summary.json). For `R3_base_rsi` vs `R0`, `+6` are full-item `0→1` wins and `-1` is a single AIME 2025 `avg@3` trial (`0.33→0.0`): binary item-level (`score >= 0.5`) flips are `+6/-0` (`p = 0.0313`), continuous/trial-level exact two-sided McNemar across `68` paired trials is `+6/-1` (`p = 0.1250`), and paired macro bootstrap is `+9.44 pp` (`95% CI [+2.78, +17.22] pp`, `p = 0.0034`).
- **Throughput & prefix cache:** Effective decode `tok/s` equals aggregate post-first-token generated tokens divided by aggregate post-TTFT decode wall-time (arithmetic mean per-item decode `tok/s`: `331.6` for `R0`, `319.1` for `R0_cm`, `318.0` for `R3_base_rsi`, `110.4` for `R1`/`R2`). Warm DDR4 `4096 MiB` prefix caching cuts repeated-prompt TTFT by `3.7–6.4×` (e.g., `272.73 ms → 42.76 ms` on `571`-token LiveCodeBench repeats).

**Key Findings:**
1. **`T=1` Base + Verifiable RSI (`R3_base_rsi` / `R3a`) owns the Dual-V100 Pareto frontier:** `+9.44 pp` over `R0` (`58.33%` vs `48.89%`, paired bootstrap `p = 0.0034`) at **`14.89 s/problem`** — both **more accurate and faster** than `R1` (`51.67%`, `16.05 s`) and `R2` (`55.00%`, `15.46 s`).
2. **Compute-matched `T=1` (`R0_cm`) beats closed-gate `T=2` looping (`R1`):** `53.89%` vs `51.67%` (`R1 − R0_cm = -2.22 pp`, `p_boot = 0.6135`, `p_McNemar = 0.6875`) at **`29.4%` lower wall-clock latency** (`11.34 s` vs `16.05 s`). `R2` (`T=2 + LoopCD-Hidden`) trims `<think>` length by `5.45%` (`1,376 → 1,301` tok) and reaches `55.00%`, statistically indistinguishable from `R0_cm` (`+1.11 pp`, `p_boot = 0.8439`, `p_McNemar = 1.0000`).
3. **Why `v3.1` `loop_adapter/` is withheld (`0` files uploaded):** Weight audit on `ckpt_200.safetensors` (`sha256: f2f8e31f596384ce...`) shows `g_state_base` RMS = `0.006996` (`0.00700` rounded in `eval_summary.json` / Chart 3), `mixer.gamma` RMS = `0.00616–0.00695` (mean `0.00648`), `mean |tanh(g_state)| = 0.01536` (`1.54%`), `mean |tanh(dkappa)| = 0.01476` (`1.48%`), only `0.89%` of gates open `> 5%`, and **`98.46%` effective identity pass-through** (below the `3%` open-gate threshold).
4. **Interactive Code Sanity (`cube.py` Braille 3D renderer, `T=1 + DFlash2`, greedy `T=0.0`):** Generated `4,051` tokens (`1,622` `<think>`, `finish=stop`) in `15.89 s` total wall-time (**`256.75 tok/s`** post-TTFT decode, `TTFT = 117.62 ms`); the extracted `107`-line `cube.py` passed `ast.parse()` cleanly.

![Multi-Domain Intelligence Ladder](assets/charts/01_intelligence_ladder.png)

![Intelligence vs Dual-V100 Wall-Clock Pareto](assets/charts/02_pareto_latency_frontier.png)

![Paired Flips, Natural Science Subfields, and Gate Telemetry](assets/charts/03_flips_science_convergence.png)

![Zero-Leakage ACE/GEPA RSI Evolution Curve](assets/charts/04_rsi_evolution_curve.png)

*Provenance footnote:* Measured on `2× Tesla V100-SXM2-16GB` (`SM70`, `NV6`, Driver `580.196.07`, 72-core host with `performance` CPU governor, `0%` competing GPU processes at preflight, `SW/HW Thermal Slowdown: Not Active`). Per-item latency includes prefill, streaming SSE decode, multi-rollout aggregation, and coding sandbox verifier time.

---

## Verified Silicon Benchmarks

### 1. Dual Tesla V100-SXM2-16GB (`SM70`, `TP=2`, `./voltasm`)

| Workload | Throughput / Latency | Peak VRAM / GPU | Verification & Comparison |
|---|---:|---:|---|
| **`pp512` Prefill (zero-scratch fused `HMMA.884`)** | **`3,566.18 tok/s`** (`143.6 ms/512`) | `11,812 MiB` | **`92.4%`** Dual-V100 `cuBLAS 12.9.2` FP16 ceiling; `-2.87 GiB/GPU` vs unified `UD-Q5_K_M` |
| **Pure `B=1` `tg128` (`p0` / `plen=4,061`)** | **`77.45 tok/s`** (`12.91 ms/tok`; `73.53` @ `4,061`) | `11,812 MiB` | **`1.83×`** `llama.cpp` (`42.22 tok/s`) |
| **Lossless `DFlash2` (`p0`, `--frspec off`)** | **`296.94 tok/s`** (`1.59 ms` draft + `14.49 ms` verify)† | `12,668 MiB` | **`7.03×`** `llama.cpp`; `128/128` bit-exact |
| **Lossless `DFlash2` (`p4` code, `--frspec 64k`)** | **`461.24–489.31 tok/s`** | `12,668 MiB` | **up to `11.6×`** `llama.cpp`; `128/128` bit-exact |
| **Serve `T=1` + `DFlash2` (`--max-seq 8192 --prefix-cache 4096`)** | **`305.9–331.6 tok/s`** (eval mean; `256.8` `cube.py`) | `12,741 MiB` | `3.7–6.4×` warm prefix-cache TTFT speedup (`272.7 → 42.8 ms`) |
| **Serve `T=2` `v3.1` + `DFlash2` (audit)** | **`106.8–110.4 tok/s`** (`1.58 ms` draft + `36.68 ms` verify)‡ | `12,969 MiB` | `123.9 tok/s` (`tau=6.35`) on CLI math probe; `2.53×` verify step vs `T=1` |
| **`256K` Long-Context Needle Recall (`plen=4,231`)** | **PASS (`63194`)** | `15,767 MiB` | `617 MiB/GPU` headroom (`--kv-q8 --rope-fp64 --embed-host`) |

*Measured on `2× Tesla V100-SXM2-16GB` (`SM70`, `NV6` NVLink, Driver `580.196.07`, `voltasm main @ 719f77c`). †Per-step `T=1` `DFlash2` CLI breakdown (`draft = 1.59 ms`, `verify = 14.49 ms`) profiled on `cube.py` (`255` thinking tokens, `tau = 2.93`). ‡Per-step `T=2` breakdown (`draft = 1.58 ms`, `verify = 36.68 ms`) profiled on the CLI math probe (`127` tokens, `tau = 6.35`).*

### 2. Live 4-Pillar Pure-SASS Vision (`2× V100-16GB`, `0.00 MiB` Explicit ViT VRAM)

ViT weights (`898 MiB`) stay pinned in host DDR4 and stream over dedicated `COPY4` (`NVC3B5`) double-buffered DMA into existing scratch arenas (`+2 MiB/GPU` constant NVRM UVM PTE metadata; `0 MiB` delta when `--image` is omitted):

| Resolution / Test | Cold ViT Latency | Warm `SHA-256` Cache | Decode Throughput | Parity & Verification |
|---|---:|---:|---:|---|
| **Reference `256×256` (`256→64` tok, `rope_delta=-56`)** | **`154.88 ms`** | **`0.00 ms`** | `77.44 tok/s` (`B=1`) | `0` NaN/Inf; `l2=472.68` vs FP32 `472.54` (`0.0306%`); native `visual.*` vs `mmproj-F16.gguf` **`cos=0.9999997839`** |
| **Live OCR `576×576` (`847291`, `def fib(n)`, `1379`)** | **`157.91 ms`** | **`0.00 ms`** | **`76.80`** (`B=1`) / **`289.07 tok/s`** (`DFlash2`) | Verbatim OCR; **`81/81` bit-exact** `B=1 == DFlash2` |
| **Full `1080p` (`8,160→2,040` tok, 1 pass)** | **`463.62 ms`** | **`0.00 ms`** | `75.13 tok/s` (`B=1`) | `96/96` bit-exact across `4K`, `--rope-fp64`, `8K`, `DFlash2 8K`, `DFlash2 256K` |
| **`4K` (`3840×2160` automatic downscale)** | **`452.35 ms`** | **`0.00 ms`** | — | Zero OOM; fits single-pass `176 MiB` scratch arena |
| **Simultaneous `75 KB` Prompt Needle + Visual OCR** | — | — | PASS | Recalls byte-`69,600` needle (`998877`) + visual OCR (`847291`) in `12,765` tokens |

### 3. Cross-Generation `A100-SXM4-40GB` (`SM80`) Real-Weight Cold-L2 Proof

Measured on live `A100-SXM4-40GB` (`48 MiB` L2 flush per iteration) with real `Qwen/Qwen3.8-27B` BF16 weights (`0.0` bit-exact E2M3 unpack, `0` spills, `31.83–31.85 dB` SQNR, `< 2.5e-4` unit-norm parity vs `F.linear(x, W_deq)`):

| 64-Layer Projection Total (`A100-SXM4-40GB`, `SM80`) | `cuBLAS FP16` | `V100-FP6 (E2M3)` | Speedup |
|---|---:|---:|---:|
| **`B=1` Decode (all 64 layers)** | `47.45 ms` (`21.1 tok/s` ceil) | **`24.51 ms`** (`40.8 tok/s` ceil) | **`1.94×`** (up to **`2.12×`** on `ffn_gate_up`) |
| **`B=8` `DFlash2` Verify (Tensor Core `HMMA.16816`)** | `48.78 ms` (`164.0 tok/s` ceil) | **`30.72 ms`** (`260.4 tok/s` ceil) | **`1.59×`** (up to **`1.73×`** on `gdn_in_qkv`) |

---

## Historical Shipped `v1` Held-Out Quality Evaluation (`f7586d08`, `A100-80GB`)

Evaluated on `A100-80GB` across **`4,096` strictly disjoint unseen 4-domain tokens** (`8 × 512`: GSM8K math, Python code, WikiText-103, UltraChat SFT) decoded via bit-exact SM70 non-FTZ unpacking (`0.000e+00` unpack diff, `0` non-finite tokens; full report in [`diamond_eval_report.json`](diamond_eval_report.json)):

| Metric | `BF16` Teacher | Shipped `v1` (`f7586d08`) | Delta / Verdict |
|---|---:|---:|---|
| **Held-Out Perplexity (PPL)** | `4.9444` | **`4.9542`** | **`+0.0098` (`+0.199%`)** |
| **Median / Mean KLD vs BF16** | `0.000000` | **`0.000686` / `0.011237`** | Top-20% high-entropy KLD = `0.004654` |
| **Top-1 Argmax Agreement / Top-5 Overlap** | `100.00%` | **`97.44%` / `96.56%`** | `entropy_ratio = 1.0013` |
| **Greedy Divergence-300 (`@32` Exact Match)** | `100.0%` | **`100.0% (2/2)`** | First divergence: Coding **`186/300`**, Math **`165/300`** (mean **`175.5/300`**) |
| **Zero-Shot `Looped-Qwen3.8-27B v3.1` (`T=3`, external audit)** | Banach `0.9094` | **Banach `0.8892`** | Tighter fixed-point contraction (`0.8892 < 0.9094`; adapter not bundled; [`looper_fpsolve_gate.json`](looper_fpsolve/looper_fpsolve_gate.json)) |

---

## Model V2 Verified Gates (`diamond-vfp6-v2` & `dlsa_router.safetensors`)

### 1. Item 1: `V100-FP6 v2` (`0x4800 - 9.0h` INT8 `g=64`) vs `v1` (`f7586d08`) vs `BF16`

Evaluated side-by-side on `A100-SXM4-40GB` across `4,096` strictly disjoint 4-domain holdout tokens (`8 × 512`: GSM8K, HumanEval+, WikiText-103, UltraChat) and `10` greedy `Divergence-300 @32` trajectories (`8` held-out domain prompts + `coding_merge_intervals` + `math_two_trains`), with `0` non-finite tokens and `0` tensor-scale fallbacks across all `288 VFP6 + 66 INT8 g=64 v2 + 375 FP16 + 422 FP32` tensors:

| Metric (`4,096` Disjoint Holdout / `10` Trajectories) | `BF16` Reference | Shipped `v1` (`f7586d08`) | **`V2` (`diamond-vfp6-v2`)** | Delta (`V2` vs `v1`) |
|---|---:|---:|---:|---|
| **SM70 `float16` Perplexity (PPL)** | `4.7224` | `4.7414` (`+0.401%`) | **`4.7339` (`+0.243%`)** | **`-0.0075` PPL (`-39%` ΔPPL)** |
| **SM70 `float16` Top-1 / Top-5 Agreement** | `100.00%` | `97.68%` / `—` | **`97.71%` / `96.32%`** | **`+0.02 pp` Top-1** |
| **SM70 `float16` Mean / `p999` KLD vs BF16** | `0.000000` | `0.004670` / `0.5171` | `0.005411` / `0.7969` | **`+0.000741` (`+15.9%`)** (`median=0.000518`, `entropy_ratio=0.9998`) |
| **`bfloat16` Compute Perplexity (PPL)** | `4.7224` | `4.7399` (`+0.369%`) | `4.7534` (`+0.656%`) | `+0.0136` PPL |
| **`bfloat16` Compute Mean / Max KLD vs BF16** | `0.000000` | `0.005436` / `1.8298` | **`0.005395` / `1.3709`** | **`-0.000041` mean / `-0.4589` max KLD** (`Top-1 97.80% =`, `Top-5 96.20% vs 95.76%`) |
| **Greedy `Divergence-300 @32` Exact Match** | `100.0%` | `40.0%` (`4/10`) | **`70.0%` (`7/10`)** | **`+30.0 pp`** (`mean step: 18.4 → 23.8`, `median: 16.5 → 32.0`) |

> **Gate Note (`V2` vs `v1` Trade-off):** Under `SM70 float16` compute, `V2` beats `v1` on PPL (`4.7339 < 4.7414`), Top-1 (`97.71% > 97.68%`), and greedy `Divergence-300 @32` (`70% > 40%`), while trading `+0.000741` higher `float16` Mean KLD (`0.005411` vs `0.004670`); under `bfloat16`, `V2` beats `v1` on Mean/Max KLD and Top-5 overlap while `v1` retains lower `bfloat16` PPL (`4.7399` vs `4.7534`). Note `lm_head` Stage-4 `e2e_qp` rolled back cleanly to step-0 `qronos_alpha_gar(alpha=0.00)`. Users preferring strict `v1` KLD parity can pin `--revision f7586d085ddd66a41e104b210c99efe1cb7ad2de`.

### 2. Item 2: Opt-In D-LSA Sidecar (`dlsa_router.safetensors`, `10.55 MiB`, `32K–128K` Verified)

Evaluated on strictly disjoint FineWeb-Edu context tiers (`32K / 64K / 128K`) and planted 4-needle MRCR retrieval (`10%, 35%, 65%, 88%` depth, `max_new=56`):

| Context Tier | `Dense` PPL / MRCR | `Arm A` Zero-Shot (`192D` NoPE) | **`Arm B` Distilled (`dlsa_router.safetensors`, `11.06 MB`)** | Improvement (`Arm B` vs `Arm A`) |
|---|---|---|---|---|
| **`32K` (`32,768` tok)** | `5.7137` / `100.0%` | `5.7264` (`+0.222%`), KLD `0.006492`, Top-1 `96.82%`, MRCR `100.0%` | **`5.7148` (`+0.018%`)**, KLD **`0.003545`**, `P99.9` **`0.1302`**, Top-1 **`97.51%`**, MRCR **`100.0%`** | **`12×` smaller ΔPPL**, **`-45.4%` KLD**, `+0.69 pp` Top-1 |
| **`64K` (`65,536` tok)** | `6.2050` / `100.0%` | `6.2300` (`+0.402%`), KLD `0.008870`, Top-1 `95.95%`, MRCR `100.0%` | **`6.2131` (`+0.130%`)**, KLD **`0.005208`**, `P99.9` **`0.1757`**, Top-1 **`96.91%`**, MRCR **`100.0%`** | **`3.1×` smaller ΔPPL**, **`-41.3%` KLD**, `+0.96 pp` Top-1 |
| **`128K` (`131,072` tok)** | `5.8474` / `100.0%` | `5.8961` (`+0.833%`), KLD `0.015246`, Top-1 `94.78%`, MRCR `100.0%` | **`5.8677` (`+0.348%`)**, KLD **`0.008771`**, `P99.9` **`0.2895`**, Top-1 **`96.13%`**, MRCR **`100.0%`** | **`2.4×` smaller ΔPPL**, **`-42.5%` KLD**, `+1.35 pp` Top-1 |

---

## Weight Format & Reference Bit-Exact Decoder

`V100-FP6 (E2M3, g=64 FP16)` packs IEEE-754 finite `FP6-E2M3` (`1s + 2e + 3m`, bias `1`, `64` codes, `63` unique finite values `0`, `±0.125 .. ±7.5`) into two `uint32` bitplanes (`lo4` `[N, K//8]` + `hi2` `[N, K//16]`) plus pre-scaled FP16 group scales `S_eff = S * 16384.0` (`2^14`). Unpacking MUST use **non-FTZ FP16 multiply (`HMUL2` without `.FTZ`)** so all `14` `e=0` IEEE-754 FP16 subnormals and `±0.0` reconstruct at `0.000e+00` error:

```python
import json
from safetensors import safe_open
import vfp6_codec as vc

with open("model.safetensors.index.json") as f:
    wmap = json.load(f)["weight_map"]

base = "model.language_model.layers.0.mlp.gate_proj"
with safe_open(wmap[f"{base}.lo4"], framework="np") as sf:
    w_fp16 = vc.unpack_vfp6_distance8_sm70_bitwise(
        sf.get_tensor(f"{base}.lo4"),
        sf.get_tensor(f"{base}.hi2"),
        sf.get_tensor(f"{base}.scales"),
        group_size=64,
        out_dtype="float16",
        ftz=False,  # MANDATORY: non-FTZ preserves all e=0 FP16 subnormals bit-exact
    )
```

---

## License & Upstream Attribution

- **Quantized Model & Codec (`Apache-2.0`):** Derived from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`Apache-2.0`). See [`LICENSE`](LICENSE).
- **Bundled `DFlash2` Speculative Drafters (`Apache-2.0`):** Co-quantized from [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2). See [`dflash2/LICENSE`](dflash2/LICENSE) and [`dflash2_fp8/LICENSE`](dflash2_fp8/LICENSE).
- **External Audited Loop Adapter (not included):** Telemetry references [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) `v3.1/ckpt_200.safetensors` (`MIT`); no adapter weights are distributed in this repository.
- **Native Runtime (`MIT`):** [`midhatn/voltasm`](https://github.com/midhatn/voltasm).
