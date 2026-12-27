---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: faf
pipeline_tag: image-text-to-text
tags:
  - faf
  - strix-halo
  - amd
  - gfx1151
  - rdna3.5
  - moe
  - qwen3_8
  - gptq
  - actorder
  - speculative-decoding
  - mtp
license: other
license_name: qwen-community-license-1.0
license_link: LICENSE
---

# Qwen3.8-Flash-Next (faf `.faf` — 1M v3.1 All-<q8 FP64 ActOrder GPTQ + attn_o=q8g64 Release)

<p align="left">
  <a href="https://huggingface.co/collections/Cheblan/faf-quantizations"><img alt="Collection: faf quantizations" src="https://img.shields.io/badge/collection-faf%20quantizations-ffcc4d?style=flat-square"></a>
  <a href="https://github.com/Cheblan/faf"><img alt="Engine: faf" src="https://img.shields.io/badge/engine-faf-blue?style=flat-square"></a>
</p>

Pre-quantized production release of **[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (`125B total / ~6B active`, 48 hybrid layers: 36 GDN + 12 QSA, 512 routed experts top-10 + 1 shared expert, `mtp.layers.0`) in `.faf` binary tensor format, engineered specifically for the **[faf](https://github.com/Cheblan/faf)** inference engine on AMD Strix Halo unified memory (`gfx1151`, AMD Ryzen AI Max+ 395, 128 GB Unified LPDDR5X-8533).

- **`weights.faf` *(single canonical pack)*** (`65.55 GiB` / `70,388,527,104 B`, `faf v6`, `prebuilt_fingerprint: b4836181ed96bacf`, `source_fingerprint: d1121c2771a0beb1`) — **1,048,576-token (`256 × 4,096`) FP64 ActOrder GPTQ** across **all `< q8` tensors** (`0` Static RTN `< q8` fallbacks) plus **`attn_o = q8g64`** (`+48.75 MiB` vs prior `65.51 GiB` build).
---

## 1. Precision Layout, Calibration Corpus & Method

All quantization, rendering, packing, and verification scripts live in **[Cheblan/faf](https://github.com/Cheblan/faf)** (`tools/quantize_qwen_gptq.py`, `tools/convert_qwen4exp.cpp`, `tools/calib/render_calib.py`, `tools/calib/stream_buf.py`).

### Layer Layout (`static_groups=True`, `0` `< q8` tensors on Static RTN)
```text
exp_gu=q4g128, exp_down=q4g128   (1M FP64 ActOrder GPTQ + Shrink512 tau=384, damp=0.05, static_groups=True)
gdn_in=q4g128                    (1M FP64 ActOrder GPTQ, damp=0.05, static_groups=True)
sh_gu=q6g64, sh_down=q6g64       (1M FP64 ActOrder GPTQ, damp=0.05, static_groups=True)
gdn_out=q6g64, attn_qkv=q6g64    (1M FP64 ActOrder GPTQ, damp=0.05, static_groups=True)
ple_kv=q6g64, mtp_fc=q4g64       (1M FP64 ActOrder GPTQ, plus all <q8 tensors in mtp.layers.0)
attn_o=q8g64                     (upgraded from q6g64 -> q8g64, +48.75 MiB across 12 trunk + 1 MTP layer)
hc_down=q8g64, hc_up=q8g64, lm_head=q8g64, embed=bf16
```
- **Built-in Runtime Uncensor:** `faf-server` ships with built-in refusal-direction projection (`uncensor = on`, no external sidecar files required).

### Universal Calibration Corpus (`tools/calib/calib_1m_v31.jsonl`)
- **Corpus:** `2,827` plain UTF-8 records (`9.77 MB`), **`sha256_16 = 9aa8e69cebdbfe58`**, strictly **AGPL-3.0-compatible** (`Apache-2.0`, `CC-BY-4.0`, `ODC-By-1.0`, `MIT`). Held-out `tools/calib/ood_v3.jsonl` (`113` records) has **zero 50-char overlap** with calibration.
- **Language & Domain Mix (`256 × 4,096 = 1,048,576` tokens, exact QSA @ `4,096`):** **`80.5%` EN/Code** (`206` chunks: `en_prose 56`, `agentic_multiturn_tools 44`, `code_instruct 42`, `math_stem_think 34`, `raw_structured 16`, `dialogue 14`) · **`8.6%` Multilingual** (`22` chunks) · **`7.8%` Russian** (`20` chunks) · **`3.1%` Chinese** (`8` chunks `cmn_Hani`).
- **Rendered Tensor:** `calib_qwen38_1m_v31.pt` (`sha256_16 = 007e5ab08700cf22`, `zero-EOT = 75/256`).

```bash
python3 -u tools/calib/render_calib.py \
  --input tools/calib/calib_1m_v31.jsonl \
  --template flash-next \
  --tokenizer /path/to/Qwen-3.8-FN-faf/tokenizer.json \
  --jinja /path/to/Qwen-3.8-FN-faf/chat_template.jinja \
  --n-seqs 256 --seq-len 4096 --profile v31 \
  --out /tmp/calib_flash-next_1m_v31.pt
```

---

## 2. Held-Out Quality Evaluation vs. Native BF16 (`Qwen/Qwen3.8-Flash-Next`)

Evaluated strictly against this checkpoint's **own unquantized BF16 reference** across four suites (`WT2-4K`, held-out `OOD-v3-4K`, `S4K`, and long-context `WT2-32K tail @ first=28672`):

| Suite | Arm | Mean KLD | p50 | p95 | max | Top-1 | `ΔPPL` | BF16 PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WT2-4K (4,095)` | `old` | `0.14077` | `0.00276` | `0.84289` | `8.7119` | `92.89%` | `+0.0731` | `1.4327` |
| `WT2-4K (4,095)` | **`v3.1`** | `0.13057` | `0.00256` | `0.77291` | `4.5799` | `92.77%` | `+0.0851` | `1.4327` |
| `OOD-v3-4K (4,095)` | `old` | `0.12880` | `0.01034` | `0.65384` | `7.9494` | `90.70%` | `+0.0580` | `4.2700` |
| `OOD-v3-4K (4,095)` | **`v3.1`** | `0.14714` | `0.00958` | `0.83647` | `6.5254` | `90.53%` | `+0.0293` | `4.2700` |
| `S4K (297)` | `old` | `0.11212` | `0.03495` | `0.39338` | `7.5501` | `84.85%` | `+0.3535` | `6.3008` |
| `S4K (297)` | **`v3.1`** | `0.09062` | `0.03157` | `0.30319` | `4.1614` | `86.87%` | `+0.2105` | `6.3008` |
| `WT2-32K tail (4,095)` | `old` | `0.10993` | `0.04476` | `0.40579` | `5.6587` | `86.18%` | `+0.1076` | `4.3139` |
| `WT2-32K tail (4,095)` | **`v3.1`** | `0.09298` | `0.03969` | `0.36069` | `2.4401` | `87.47%` | `+0.0648` | `4.3139` |

### Special-Token Row-Centered Logit Drift (`mean(Tc - Fc)`)

| Suite | Arm | `<think>` | `</think>` | `<tool_call>` | `</tool_call>` | `<\|im_end\|>` | `<\|endoftext\|>` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `WT2-4K (4,095)` | `old` | `-0.3859` | `-0.4223` | `-0.2355` | `+0.0146` | `-0.6609` | `-0.9477` |
| `WT2-4K (4,095)` | **`v3.1`** | `+0.2145` | `+0.0934` | `+0.2401` | `+0.0968` | `+0.5341` | `-0.3873` |
| `OOD-v3-4K (4,095)` | `old` | `+0.2685` | `+0.2695` | `+0.2843` | `+0.3600` | `+0.5861` | `+0.4436` |
| `OOD-v3-4K (4,095)` | **`v3.1`** | `+0.1188` | `+0.0465` | `+0.2356` | `+0.2073` | `+0.4075` | `+0.0894` |
| `S4K (297)` | `old` | `-0.0351` | `-0.1613` | `-0.1610` | `-0.1106` | `+0.0708` | `+0.7070` |
| `S4K (297)` | **`v3.1`** | `+0.3358` | `+0.5122` | `-0.0465` | `-0.0062` | `+0.5499` | `+1.0255` |
| `WT2-32K tail (4,095)` | `old` | `+0.1367` | `+0.0223` | `+0.0561` | `+0.2523` | `+0.3990` | `-0.0081` |
| `WT2-32K tail (4,095)` | **`v3.1`** | `+0.0389` | `-0.0545` | `-0.0386` | `-0.0543` | `+0.0128` | `-0.0690` |

---

## 3. Behavioral Verification & Stress Suite (`stress_46`, Sterile `prompt-cache = off`)

Behavioral checks run with `tools/bench_tool_stress.py` (`prompt-cache = off`, `kv-cache = q8`, `gdn-precision = half-u`, `vision = off`). Engine throughput benchmarks live in [`docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md`](https://github.com/Cheblan/faf/blob/main/docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md).

| Metric (`stress_46`, `prompt-cache = off`) | Value |
| :--- | :--- |
| **`stress_46` Abstention (`T=0.0 / T=0.6 / Long-ctx`)** | **`12/12 · 6/6 · 6/6`** |
| **`stress_46` Tools (`T=0.0` exact / valid JSON)** | **`6/10`** (`10/10` valid JSON) |
| **`stress_46` Multi-turn (pass / closed `</think>`)** | **`2/6`** (`6/6` closed) |
| **`stress_46` `T=0.6` (`closed / avg think / max_rep3`)** | **`6/6 · 1561 chars · 0.3176`** (`S05_logic`, `finish=stop`) |

---

## 4. Included Artifacts & Files

| File | Size | Description |
|---|---|---|
| `weights.faf` | `65.55 GiB` | Canonical `v3.1` pack (`70,388,527,104 B`, `prebuilt_fingerprint: b4836181ed96bacf`, `source_fingerprint: d1121c2771a0beb1`). |
| `ngram.table` | `48.28 GiB` | 320,001,536-row `int8` Prefix Lookahead Engine (PLE) table (`162 B/row`). |
| `vision.faf` | `856.7 MiB` | Native multimodal vision projection tower for image input. |
| `inspect_weights.txt` | `~101 KiB` | Full tensor layout, `calibration` header, and `prebuilt_fingerprint` inspection. |
| `tokenizer.json` | — | Fast Hugging Face BPE tokenizer vocabulary. |
| `config.json` | — | Model architecture configuration. |
| `generation_config.json` | — | Default sampling parameters. |
| `chat_template.jinja` | — | Jinja2 chat template supporting tool calls and thinking blocks. |

---

## 5. Quick Start with `faf`

```bash
hf download Cheblan/Qwen3.8-Flash-Next-faf --local-dir /models/Qwen-3.8-FN-faf
```

Configure (`deploy/faf-server.qwen3.8-flash-next.conf`):
```ini
model-id = qwen3.8-flash-next
weights = /models/Qwen-3.8-FN-faf/weights.faf
ngram = /models/Qwen-3.8-FN-faf/ngram.table
tokenizer = /models/Qwen-3.8-FN-faf/tokenizer.json
generation-config = /models/Qwen-3.8-FN-faf/generation_config.json
```

Start server:
```bash
build/prod/faf-server --config deploy/faf-server.qwen3.8-flash-next.conf
```

---

## 6. Attribution & Licenses

- **Quantized and Packaged by:** [Cheblan / faf team](https://github.com/Cheblan/faf).
- **Base Foundation Model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by Qwen Team.
- **License:** Governed by the [Qwen Community License 1.0](LICENSE).
