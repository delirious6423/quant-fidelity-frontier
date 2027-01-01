---
base_model: Qwen/Qwen3.8-Flash-Next
license: other
license_name: qwen-community-1.0
license_link: LICENSE
tags:
  - exl3
  - tensorfold
  - metal4
  - qwen4
  - apple-silicon
  - 4bit
  - moe
  - vision
library_name: tensorfold
thumbnail: https://huggingface.co/BobClawblaw/Qwen3.8-Flash-Next-EXL3-4bpw/resolve/main/social-card.png
---

# Qwen3.8-Flash-Next (EXL3 4.0 bpw, Metal 4 NAX)

![Qwen3.8-Flash-Next-EXL3-4bpw](social-card.png)

> **Mirrors:** Recipes, live telemetry, and cloneable Git repositories are also hosted at [recipes.c21r.com](https://recipes.c21r.com/) in addition to GitHub (use the `recipes.c21r.com` mirror links if GitHub is unavailable).

Full-Hessian EXL3 (`4.0 bpw`, `mul1` codebook, TensorFold EXL3 quantizer v3) quantization of the official [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) checkpoint, engineered to run natively at **1M (`1,048,576`) context** on a single **256 GB or 512 GB Apple M5 Ultra** with **Metal 4 NAX**, **Q8 backbone**, **disk-mapped FP8 PLE**, **vision**, and **DFlash2 speculative drafting** (`incoai/Qwen3.8-Flash-Next-DFlash2`).

- **Live Telemetry & Qualification Dossier (512 GB M5 Ultra, latest TensorFold main)**: [`recipes.c21r.com/target/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512`](https://recipes.c21r.com/target/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/) | [Logic Run](https://recipes.c21r.com/target/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/20270101-050249-logic/) | [10-Question Logic Gate (Before/After + CoT)](https://recipes.c21r.com/logic/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/)
- **Prior 256 GB M5 Ultra Dossier (1M NIAH / RULER / PDF)**: [`recipes.c21r.com/target/qwen38-flashnext-exl3-4bpw-v3-m5`](https://recipes.c21r.com/target/qwen38-flashnext-exl3-4bpw-v3-m5/20261217-083919-logic/) | [10-Question Logic Gate (Before/After + CoT)](https://recipes.c21r.com/logic/qwen38-flashnext-exl3-4bpw-v3-m5/)
- **Recipe, scripts & full evidence**: [mirror](https://recipes.c21r.com/recipe/qwen38-flashnext-exl3-4bpw-m5-ultra/)
- **Engine**: [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/qwen38-exl3-metal4-main) ([mirror](https://recipes.c21r.com/BobClawblaw/TensorFold/)) (`feat/qwen38-exl3-metal4-main` `f6564d4f` / `1dae9bc7`, rebased onto latest upstream `main` `7089c04f` with Flash-Next 48-layer DFlash2, fused `m8` EXL3 Metal 4 NAX, 2560d Q8 backbone, and opt-in `TF_QWEN4_METAL4_KERNELS=1`; prior `dc7a409a` / `1e41bfb3` runs preserved)
- **Weight revision**: `7dc4d30c96e113e6dba654ffe053e269e6ee4281` (unchanged)
- **Recommended drafter**: [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)

## Quantization Details

- **Base model**: `Qwen/Qwen3.8-Flash-Next` (48 layers: 36 GDN linear + 12 QSA sparse attention, 512 routed experts, top-10, `hidden_size=2560`, `moe_intermediate_size=640`, native vision tower, 20M-entry FP8 PLE table)
- **Routed experts (`experts-L00..L47.safetensors`)**: EXL3 `4.0 bpw` (`mul1`, `halves=8`), calibrated with TensorFold EXL3 v3 quantizer (`--exact`, `--per-group-g`, `--intra-tile-weights`, `--block-actorder`, `--swiglu-balance`, `--adaptive-eb`, `--lam-gu-eye 0.02`, `--dn-suh-alpha 0.10`, 48x1024 mixed calibration)
- **Preserved verbatim BF16**: Backbone (`backbone-bf16-01/02.safetensors`), MTP head (`mtp-bf16.safetensors`), vision tower (`vision-bf16.safetensors`)
- **Preserved FP8 PLE**: `ple-fp8-01..08.safetensors` (`51.2 GB`, disk-mapped and warmed into macOS page cache at boot)
- **Total on disk**: `~119 GiB` (`~73 GB` GPU weights + `51.2 GB` PLE)
- **1M context config**: `text_config.max_position_embeddings` is set to `1048576` (up from `262144`). Native RoPE geometry (`rope_theta = 10,000,000`, `partial_rotary_factor = 0.25`, `rope_type = "default"`) generalizes cleanly to 1M without YaRN; verified at **12/12 (100%)** multi-depth 3-needle NIAH recall across `358k`, `418k`, `611k`, and `997k` tokens.

## Verified Results (1x 512 GB Apple M5 Ultra, `--context 1048576`, DFlash2 ON, TensorFold `7089c04f` + `f6564d4f` / `1dae9bc7`)

| Check | Result |
|---|---|
| **10-Question Logic Gate (Thinking Off / Thinking On)** | **10/10 (100.0%)** (`145.6 tok/s`, up to `177.4 tok/s` code-trace) / **10/10 (100.0%)** (`123.7 tok/s`, 0 cut, 0 leaks) |
| **GSM8K-50 (Thinking Off)** | **49/50 (98.0%)** (`143.8 tok/s`, 0 cut) |
| **MMLU (57 subjects, Thinking Off)** | **51/57 (89.5%)** (`117.7 tok/s`) |
| **Speculative Decoding (DFlash2 vs Plain)** | **`142.1`** vs `74.4 tok/s` (**`1.91x`**, up to **`164.7 tok/s`** structured / **`2.21x`**), **4/4 EXACT greedy parity** (`3.41 tok/round`, 57% accept, `24.0 ms/round`) |
| **Built-in Vision Check (6 cases)** | **6/6 (100.0%)** (`60.7 tok/s`, 0 errors) |
| **Structured Output / Tools / Hermes Agentic** | **18/18** structured (`12/12` drafted == plain, bad regex -> 400), **5/5** tools, **4/4** Hermes agentic (`90.2%` warm cache, `12.9s`) |
| **Cold Prefill (`4.4K / 17.5K / 35.0K`)** | **`2,714.6`** / **`2,895.4`** / **`2,865.2 tok/s`** (`1.62s` / `6.06s` / `12.20s`) |

## Interactive WebGL2 GPU Demos, 3D Game & 3D Voxel Suites (512 GB Apple M5 Ultra, `1dae9bc7`)

| Suite / Scene | Result (Direct / Thinking) | Avg Decode | Live Playable Scene |
|---|---|---:|---|
| **WebGL2: Relativistic Black Hole** | 2/2 rendered (repaired; 0px z-fight, 0 cop) | `252.3 tok/s` | [Play](https://recipes.c21r.com/demos/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/black-hole-lensing.scene.html) |
| **WebGL2: Infinite Fractal Cathedral** | 2/2 rendered (repaired; 0px z-fight, 0 cop) | `272.6 tok/s` | [Play](https://recipes.c21r.com/demos/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/fractal-golden-cathedral.scene.html) |
| **WebGL2: 100K GPU Curl Particles** | 2/2 rendered (repaired; 0px z-fight, 0 cop) | `247.3 tok/s` | [Play](https://recipes.c21r.com/demos/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/gpu-curl-particles.scene.html) |
| **WebGL2: Chrome & Glass Kinetics** | **1/2 clean** (thinking PASS first-try; 2/2 rendered, 0px z-fight) | `189.6 tok/s` | [Play](https://recipes.c21r.com/demos/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/chrome-glass-kinetics.scene.html) |
| **WebGL2: Navier-Stokes Fluid Cymatics** | 2/2 rendered (0px z-fight, 0 cop) | `192.8 tok/s` | [Play](https://recipes.c21r.com/demos/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/navier-stokes-cymatics.scene.html) |
| **3D Game: Torchlight Depths** | 1/2 rendered (direct playable 60.2 fps, 8/8 themes, repaired; thinking syntax err) | `189.9 tok/s` | [Play Game](https://recipes.c21r.com/demos/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/torchlight-depths.scene.html) |
| **3D Voxel: Terraced Aqueduct & Glasshouse** | 2/2 rendered (6/6 themes; direct 0px z-fight, dup/cop present) | `196.3 tok/s` | [Explore 3D](https://recipes.c21r.com/voxel/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/terraced-aqueduct-glasshouse.scene.html) |
| **3D Voxel: Sunken Coral Metro Station** | **1/2 PASS** (thinking PASS first-try: 0 dup, 0 cop, 20px z-fight; 2/2 rendered) | `115.2 tok/s` | [Explore 3D](https://recipes.c21r.com/voxel/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/sunken-coral-metro.scene.html) |
| **3D Voxel: Second Voxelity '94** | 1/2 rendered (thinking 0 dup, 0 cop, 0px z-fight, repaired; direct length err) | `187.1 tok/s` | [Explore 3D](https://recipes.c21r.com/voxel/qwen38-flashnext-exl3-4bpw-v3-m5-ultra-512/second-voxelity-94.scene.html) |

## Prior Verified Long-Context & 256 GB Results (1x 256 GB Apple M5 Ultra, `--context 1048576`, TensorFold `0abae97d` + `dc7a409a`)

| Check | Result |
|---|---|
| **10-Question Logic Gate (Thinking Off / Thinking On)** | **10/10 (100.0%)** (`122.1 tok/s`, `126.2-193.1` warm) / **10/10 (100.0%)** (`123.9 tok/s`, 0 leaks) |
| **Speculative Decoding (DFlash2 vs Plain)** | **`138.5`** vs `77.0 tok/s` (**`1.80x`**, up to **`158.3 tok/s`** structured / **`2.05x`**), **4/4 EXACT greedy parity** |
| **Inline PDF (`--vision-pdf`)** | 1-page PDF PASS (`2.42s`, PDFium `chromium/7725`) |
| **RULER `c=1` @ 1M context (fresh / after)** | Code **`183.0` / `184.7`** / List **`169.1` / `173.2`** / Structured **`145.6` / `142.9`** / Prose **`120.2` / `111.0 tok/s`** (`0.06-0.17s` TTFT) |
| **Multi-depth 3-needle NIAH (`358k / 418k / 611k / 997k`)** | **12/12 (100%)** (`127.5 tok/s` decode at `418k`) |
| **Live 48k cached multi-turn (`thinking=True`, `effort=low`)** | **`0.099-0.155s` TTFT**, **`112-206.7 tok/s`** decode |

## Quick Serve (TensorFold Metal 4)

```bash
# Optional: pre-warm the 51.2 GB FP8 PLE shards into macOS page cache
(cat /path/to/Qwen3.8-Flash-Next-EXL3-4bpw/ple-fp8-*.safetensors > /dev/null &)

TF_METAL4=1 TF_QWEN4_METAL4_KERNELS=1 TF_QWEN4_Q8_BACKBONE=1 TF_PLE_READAHEAD=0 \
tensorfold-native serve \
  /path/to/Qwen3.8-Flash-Next-EXL3-4bpw \
  --drafter /path/to/Qwen3.8-Flash-Next-DFlash2 \
  --name Qwen3.8-Flash-Next-EXL3-4bpw \
  --host 0.0.0.0 --port 8888 \
  --parallel 1 --context 1048576 --max-tokens 32768 \
  --no-thinking --temperature 0.7 --top-p 0.95 --top-k 20 \
  --loop-guard --prompt-cache-gib 64 --keep-warm 86400 \
  --vision --vision-urls --vision-pdf --vision-image-tokens 4096 --vision-max-images 4
# Note: use --prompt-cache-gib 12 on 256 GB machines; omit --vision-pdf if libpdfium.dylib is not installed; set TENSORFOLD_API_KEY or --api-key-file for non-loopback binds.
```
