---
base_model:
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
license: apache-2.0
license_link: LICENSE
pipeline_tag: image-text-to-text
library_name: custom
language:
  - en
  - zh
  - code
tags:
  - qwen3.8
  - qwen3_5
  - qwen3.8-27b
  - dense
  - gdn
  - linear-attention
  - multimodal
  - vision
  - mtp
  - dflash2
  - quantization
  - veloq
  - veloq1
  - chalice
  - nvfp4
  - soscal
  - cmpq
  - jointq
  - gha
  - bf16
  - bf12
  - blackwell
  - gb10
  - veloGB10
---

# Qwen3.8-27B-VeloQ1-4.50bpw

**`doth4580/Qwen3.8-27B-VeloQ1-4.50bpw`** is a **dense `VeloQ1` (`CHALICE-NVFP4 + SoScale + CMPQ`)** quantization pack of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`27.78B` parameters, `64`-layer hybrid `48× GDN + 16× Full Attention` + `27L Vision ViT` + bundled `Native MTP.0`, `262,144` trained context, `55.56 GB` / `51.75 GiB` raw BF16).

Quantized directly from stock BF16 with `velo_quant` using full-rank Hessian calibration (`--calib-seqs 128`, `131,072` tokens/layer), `2`-sweep coordinate-descent `CHALICE-NVFP4`, sequential drift attenuation (`CMPQ`, $\lambda = 0.05$), and strict per-matrix output-L2 quality guarding (`QDA` threshold `0.070`), this self-contained pack compresses the full multimodal reasoning model to **`18.60 GiB` (`19.97 GB`) on disk** (**`2.78×` smaller** than raw BF16) while achieving **`28.72 dB` mean Hessian-weighted SNR (`H_SNR`)**, **`19.36 dB` mean weight SNR (`W_SNR`)**, **`0.0394` mean relative output L2 error**, and **`0` QDA fallbacks** across all `504` quantized linear layers (`L00..L63` + `MTP.0`).

> **Companion Speculative Drafter (Public):**
> - **Recommended Fastest:** [`doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED`](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED) — delivers up to **`59 tok/s`** decode on `TP=1` and **`190 tok/s`** decode (`174 tok/s` wall) on `TP=8` at `T = 0.6, top_p = 0.95`.
> - **Zero-Extra-Download Built-In Speculation:** Omit `--draft-dir` to use the pack's bundled **Native `MTP.0` head** automatically.

---

## 1. What Makes `VeloQ1` Dense (`4.50 bpw`) Different

Unlike naïve round-to-nearest (RTN) FP4 quantization that ignores activation covariance and accumulates layer-to-layer error across 64 deep hybrid layers, **`VeloQ1` (`dense_chalice_nvfp4_qda_v1`)** combines four calibration-aware stages while writing **standard ModelOpt-compatible `NVFP4` safetensors triplets** (`weight`, `weight_scale`, `weight_scale_2`):

1. **Full-Rank Hessian Calibration (`--calib-seqs 128`, `131,072` tokens/layer):**
   - Collects an overdetermined (`6–7.5×`) input activation Hessian $H = X^\top X$ at every dense linear projection across all `48` GDN linear-attention layers, `16` full-attention layers, and the `MTP.0` draft layer.
2. **2-Sweep `CHALICE-NVFP4` + `SoScale` Two-Pass Block-16 Scaling:**
   - Solves exact FP4 (`E2M1`, 16-element microblocks with `FP8 E4M3` block scales and `FP32` tensor global scale) assignments using Hessian-weighted coordinate descent (`2` refinement sweeps) with coupled two-pass scale optimization (`SoScale`), producing **504 PTX-legal Blackwell `sm_121a` NVFP4 triplets** (`0` split matrices, `0` NaN/Inf).
3. **`CMPQ` Sequential Drift Attenuation (`cmpq_lambda = 0.05`) + `QDA` Guard (`0.070`):**
   - Attenuates activation quantization drift sequentially across all 64 layers (`L63` achieves `31.77 dB` mean `H_SNR` and `0.0375` max relative output L2 error). Every single one of the `504` quantized projections beat the `0.070` (`23.1 dB`) QDA quality threshold with **`0` fallbacks** (worst matrix globally: `0.0629` rel L2 / `24.02 dB` `H_SNR`).
4. **100% Gold `BF16` Sensitive Spine & Vision ViT (Auto-`bf12` at Serve Time):**
   - `embed_tokens`, `lm_head`, the full **27-layer Vision ViT** (`model.visual.*`), all RMSNorms, and all GDN state parameters (`conv1d`, `A_log`, `dt_bias`) remain **unquantized Gold `BF16`** on disk (`695` tensors, `5.60 GiB` / `6.01 GB`).
   - At serve time, `veloGB10` automatically packs `lm_head` + `draft_head` into **0-ULP lossless `bf12`** (`3.22 GB -> 2.42 GB`, `-24.8%`) and places static weight slabs into a **2 MiB-page pinned CUDA VMM arena** (`15.11 GiB` packed in `15.25 GiB`, `99.1%` efficiency on `TP=1`).

### 1.1 Full 65-Layer Quantization Telemetry (`quant_manifest.json`)

| Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| **Layers Quantized** | **`65`** (`L00..L63` + `MTP.0`) | `48×` GDN linear-attention + `16×` full-attention + `1×` Native `MTP.0` |
| **Quantized `CHALICE-NVFP4` Matrices** | **`504`** (`24.78B` params) | `1,512` NVFP4 tensors (`weight` + `weight_scale` + `weight_scale_2`), `0` NaN/Inf |
| **QDA BF16 Fallbacks (`threshold = 0.070`)** | **`0 / 504`** | Every matrix cleared `rel_output_l2 <= 0.0629` |
| **Mean Hessian-Weighted SNR (`H_SNR`)** | **`28.72 dB`** | Median `28.25 dB`, range `24.02–43.01 dB` |
| **Mean Weight SNR (`W_SNR`)** | **`19.36 dB`** | Median `19.69 dB`, range `14.14–20.45 dB` |
| **Mean / Max Relative Output L2 Error** | **`0.0394` / `0.0629`** | Well below `0.070` (`23.1 dB`) quality ceiling |
| **Gold `BF16` Spine & 27L Vision ViT** | **`695` tensors (`5.60 GiB`)** | `embed_tokens`, `lm_head`, `model.visual.*`, norms, GDN `conv1d`/`A_log`/`dt_bias` |
| **Total Self-Contained Pack Size** | **`18.60 GiB` (`19.97 GB`)** | `17` safetensors shards (`18.58 GiB`) + complete tokenizer, vision & template files |

| Sample Layer | Matrices | Mean `W_SNR` | Min `W_SNR` | Mean `H_SNR` | Max `rel_output_l2` | QDA Fallbacks |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L00` *(GDN)* | `8` | `18.74 dB` | `17.41 dB` | **`34.28 dB`** | `0.0381` | `0` |
| `L03` *(Full Attn)* | `7` | `18.77 dB` | `17.81 dB` | **`29.91 dB`** | `0.0587` | `0` |
| `L15` *(Full Attn)* | `7` | `19.38 dB` | `18.36 dB` | **`27.97 dB`** | `0.0592` | `0` |
| `L31` *(Full Attn)* | `7` | `19.86 dB` | `19.27 dB` | **`27.13 dB`** | `0.0627` | `0` |
| `L47` *(Full Attn)* | `7` | `19.69 dB` | `18.72 dB` | **`27.40 dB`** | `0.0606` | `0` |
| `L63` *(Full Attn)* | `7` | `19.12 dB` | `17.66 dB` | **`31.77 dB`** | `0.0375` | `0` |
| `MTP.0` *(Draft)* | `8` | `19.39 dB` | `18.43 dB` | **`30.41 dB`** | `0.0416` | `0` |

### 1.2 Component Footprint Breakdown

| Component | Files | Tensor Count | Format | Disk Size |
| :--- | :--- | :---: | :---: | :---: |
| **Quantized Dense Backbone (`L00..L63`) & `MTP.0`** | `model-00001..00017-of-00017.safetensors` | `1,512` (`504` triplets) | **`CHALICE-NVFP4`** (`E2M1` + `F8_E4M3` + `FP32`) | **`12.98 GiB`** (`13.94 GB`) |
| **Gold `BF16` Spine (`embed`, `lm_head`, 27L ViT, norms, GDN)** | `model-00001..00017-of-00017.safetensors` | `695` | **Exact Gold `BF16`** *(auto-`bf12` heads at serve)* | **`5.60 GiB`** (`6.01 GB`) |
| **Tokenizer, Vision Preprocessors, Chat Template & Manifest** | `12` auxiliary files | — | JSON / BPE / Jinja / Text | **`22.2 MiB`** |
| **Total Self-Contained Pack** | **`29` files** *(+ `README.md`)* | **`2,207` tensors** | **Dense `VeloQ1` (`4.50 bpw`)** | **`18.60 GiB`** (`19.97 GB`) |

---

## 2. Live Measured Performance (`veloGB10`, NVIDIA DGX Spark `GB10`)

Measured live on NVIDIA DGX Spark (`GB10`, `sm_121a`, `128 GiB` UMA, `200 GbE RoCEv2`) with full **`262,144` (`256K`) context** and **`65,536` (`64K`) max output**, hardware `cvt.rn.f16x2.e2m1x2` Blackwell FP4 decode, lossless `bf12` `lm_head`, and exact Leviathan rejection sampling at **`temperature > 0`**:

| Topology | Speculation | KV Cache | Batch × Context | `T = 0` Greedy (Coding) | `T = 0.6–0.8, top_p = 0.95` (Coding) | `T = 0.8, top_p = 0.95` (Prose) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TP = 1`** | Native `MTP.0` | `q4` | `8 × 256K` | **`24.9 tok/s`** | **`25.0 tok/s`** | — | `15.11 GiB` VMM, `2.42 GB` `bf12`, `31 GiB` RAM free |
| **`TP = 1`** | `DFlash2-FIXED` | `q4` / `k8v4` | `4–8 × 256K` | **`31.5 tok/s`** | **`27.0–59.1 tok/s`** | **`23.9 tok/s`** | `3.2–6.8 tok/step`; `39 GiB` RAM free (`k8v4`, `batch=4`, `22 GiB` prefix pool) |
| **`TP = 4`** | `DFlash2-FIXED` *(sharded)* | `k8v4` | `8 × 256K` | **`87.9 tok/s`** | **`70.3 tok/s`** | **`59.7 tok/s`** | `3.98 GiB`/rank VMM, `478 MB`/rank `bf12` `lm_head` |
| **`TP = 8`** | `DFlash2-FIXED` *(sharded)* | `k8v4` | `8 × 256K` | — | **`190.3 tok/s`** dec (`174.3` wall) | — | `3Q/1KV` head replication, `5.8 tok/step`, `ttft = 106 ms`, `76 GiB` free on head, `32 GiB`/box prefix pool, `60.6 °C` |

- **Batch invariance (`--probe-binv`):** **`N = 1..16 col-0 BIT-IDENTICAL`** across all 7 projection classes (`mlp.gate`, `mlp.down`, `gdn.in_proj`, `gdn.out_proj`, `attn.qkv`, `attn.o_proj`, `lm_head`).
- **Exact full-vocab `logprobs` parity:** Verified matching across `TP=1` and `TP=8` (`T = 0.6`, `top_logprobs = 5`).

---

## 3. How to Download & Run on `veloGB10`

### 3.1 Install or Update `veloGB10`

```bash
# Fresh install (latest release)
curl -fsSL https://raw.githubusercontent.com/sf-stav/veloGB10/main/install.sh | sh

# Or update an existing install in place:
gb10_inference --update
```

### 3.2 Download the Self-Contained Pack (+ Recommended Public Speculative Drafter)

```bash
# 1. Self-contained VeloQ1 dense pack (18.60 GiB; includes tokenizer, chat template, vision configs & Native MTP.0)
hf download doth4580/Qwen3.8-27B-VeloQ1-4.50bpw \
  --local-dir ./Qwen3.8-27B-VeloQ1-4.50bpw

# 2. Recommended companion speculative drafter: DFlash2-NVFP4-RTNcal-FIXED (public)
hf download doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED \
  --local-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED
```

### 3.3 Launch Commands (`256K` Context / `64K` Max Output, Lossless `T > 0`)

```bash
# A. Single NVIDIA DGX Spark / GB10 (TP=1) with k8v4 KV + Prefix Cache + DFlash2 (recommended single-box)
gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen3.8-27B-VeloQ1-4.50bpw \
  --draft-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache k8v4 --prefix-cache on --json-schema-enforce on

# B. Single GB10 (TP=1) Zero-Extra-Drafter Serving (uses bundled Native MTP.0 automatically; 8 x 256K with q4 KV)
gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen3.8-27B-VeloQ1-4.50bpw \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache q4 --prefix-cache on

# C. Multi-Node TP=4 / TP=8 Cluster over 200 GbE RoCEv2 (start `gb10_inference --node --port 29500` on each peer first)
gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen3.8-27B-VeloQ1-4.50bpw \
  --draft-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED \
  --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache k8v4 --prefix-cache on --json-schema-enforce on
```

*(For `TP=2`, `TP=3`, `TP=4`, or `TP=6`, pass `--tp N` and list the `N - 1` peer `ip:29500` endpoints. Peer shards ship automatically from the head node on first boot.)*

---

## 4. Reference Code (`CHALICE-NVFP4` Safetensors Dequantizer)

### 4.1 Tensor Format Summary
Every quantized projection `<prefix>.weight` is stored as a standard 3-tensor ModelOpt `NVFP4` triplet in `model-*.safetensors`:
- **`<prefix>.weight`** (`uint8`, shape `[M, K / 2]`): Two packed 4-bit `FP4 E2M1` values per byte (low nibble = even column, high nibble = odd column).
- **`<prefix>.weight_scale`** (`float8_e4m3fn`, shape `[M, K / 16]`): Per-16-element microblock scale.
- **`<prefix>.weight_scale_2`** (`float32`, scalar `[]`): Per-tensor global scale.

Exact weight reconstruction:
$$W[r, c] = \operatorname{e2m1}\!\big(\text{nibble}(r, c)\big) \cdot \operatorname{e4m3}\!\big(\text{weight\_scale}[r, \lfloor c/16 \rfloor]\big) \cdot \text{weight\_scale\_2}$$

### 4.2 Self-Contained Python / PyTorch Reference Inspector & Dequantizer

Verified directly against live tensors in this pack (`pip install torch safetensors`):

```python
import json
import os
import torch
from safetensors import safe_open

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequantize_nvfp4_linear(model_dir: str, weight_key: str) -> torch.Tensor:
    """Dequantize any CHALICE-NVFP4 triplet (`weight`, `weight_scale`, `weight_scale_2`) to FP32 [M, K]."""
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    shard_path = os.path.join(model_dir, wm[weight_key])
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        w_q = f.get_tensor(weight_key)
        w_s = f.get_tensor(f"{weight_key}_scale")
        w_s2 = f.get_tensor(f"{weight_key}_scale_2")
    lo = E2M1_LUT[(w_q & 0x0F).to(torch.int64)]
    hi = E2M1_LUT[((w_q >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(w_q.shape[0], -1)
    scales = w_s.to(torch.float32).repeat_interleave(16, dim=-1)
    return vals * scales * w_s2.to(torch.float32)


if __name__ == "__main__":
    model_dir = "./Qwen3.8-27B-VeloQ1-4.50bpw"
    w = dequantize_nvfp4_linear(model_dir, "model.language_model.layers.4.linear_attn.in_proj_qkv.weight")
    print("L04.in_proj_qkv:", tuple(w.shape), "rms=", round(w.pow(2).mean().sqrt().item(), 5))
```

---

## 5. Self-Contained Repository File Layout

Every tokenizer, vocabulary, merge table, vision preprocessor, chat template, and license file from upstream [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) is included:

```text
Qwen3.8-27B-VeloQ1-4.50bpw/
├── LICENSE                                  # Apache-2.0 License (from Qwen/Qwen3.8-27B)
├── README.md                                # VeloQ1-4.50bpw model card, telemetry, benchmarks & usage
├── config.json                              # Qwen3.8-27B config + VeloQ1 dense quantization_config
├── generation_config.json                   # Upstream sampling defaults (T=1.0, top_p=0.95, top_k=20)
├── chat_template.jinja                      # Upstream Qwen3.8 chat & thinking template
├── tokenizer.json / tokenizer_config.json   # Complete 248,320-vocab BPE tokenizer
├── vocab.json / merges.txt                  # Upstream BPE vocabulary & merge table
├── preprocessor_config.json                 # Vision image preprocessor config
├── video_preprocessor_config.json           # Vision video preprocessor config
├── model.safetensors.index.json             # Index mapping all 2,207 tensors across 17 shards
├── model-00001..00017-of-00017.safetensors  # 18.58 GiB: 504 CHALICE-NVFP4 triplets + 695 Gold BF16 tensors
└── quant_manifest.json                      # Complete 65-layer (504-matrix) H_SNR / W_SNR / rel_L2 telemetry
```

---

## 6. Credits, References & License

1. **Base Model — Qwen Team (Alibaba):** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0 License; see [LICENSE](LICENSE)).
2. **Second-Order Hessian-Aware Quantization Foundations:** Elias Frantar et al. (*GPTQ*, ICLR 2023); Jerry Chee et al. (*QuIP*, NeurIPS 2023); Albert Tseng et al. (*QuIP#*, ICML 2024; *QTIP*, NeurIPS 2024).
3. **Companion Speculative Drafter & Algorithmic Foundations:** [`doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED`](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED); Yaniv Leviathan, Matan Kalman, & Yossi Matias (*Fast Inference from Transformers via Speculative Decoding*, ICML 2023); Jian Chen et al. (*DFlash*, [`z-lab/dflash`](https://github.com/z-lab/dflash)).
