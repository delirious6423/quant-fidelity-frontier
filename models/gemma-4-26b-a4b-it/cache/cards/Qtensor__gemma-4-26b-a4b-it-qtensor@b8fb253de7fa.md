---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: transformers
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
tags:
  - gemma4
  - moe
  - qtensor
  - edge-ai
  - 4-bit
  - fp8
  - triton
  - multimodal
  - 16gb-vram
---

> **Enterprise / Air-Gapped Teams:** For zero-Python, zero-	rust_remote_code deployment in standard llama.cpp, Ollama, or LM Studio, see our GGUF releases at [huggingface.co/Qtensor](https://huggingface.co/Qtensor).


# QTensor v0.04 — Gemma 4 26B-A4B MoE (FP4-G32 Multimodal, 16 GB GPU Native)

> **Looking for `llama.cpp`, LM Studio, or Ollama?** Download the pre-quantized GGUF sibling **[`Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF`](https://huggingface.co/Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF)** (`12.54 GiB` `QTensor-16G-MXFP4` + `0.75 GiB` `mmproj-Q8_0.gguf`, **`88%`** SymPy MATH-500, **`150.28 tok/s`** @ 8K on 16 GB RTX 5080).

**QTensor v0.04 (`V4-FP4-G32`)** is a **training-free, zero-retraining** multimodal compression of **[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)** (pinned base revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`) engineered by **Trent Ian Parsons trading as QTensor (ABN 67 960 245 395, Launceston, Tasmania, Australia)** to run **100% inside a single 16 GB GPU (`sm_80+`, RTX 30/40/50)** natively in PyTorch / Safetensors (`AutoModelForMultimodalLM` / `AutoModelForImageTextToText`) with **native multimodal vision intact** — achieving **`131.65 tok/s`** (`512` ctx) / **`106.62 tok/s`** (`8,192` ctx) at **`14.4059 GiB` Peak 8K VRAM**, **`88/100` SymPy MATH-500**, and **`49/50 (98%)` HumanEval**.

Part of the **[QTensor — Gemma 4 Edge Series](https://huggingface.co/collections/Qtensor/qtensor-gemma-4-edge-series-6b1b6179853e784a2346c8a0)** alongside **[`Qtensor/gemma-4-e2b-it-qtensor`](https://huggingface.co/Qtensor/gemma-4-e2b-it-qtensor)** (`v0.02.1`, `< 4 GiB` peak) and **[`Qtensor/gemma-4-12b-it-qtensor`](https://huggingface.co/Qtensor/gemma-4-12b-it-qtensor)** (`v0.03`, `< 12 GiB` peak).

![Gemma 4 26B-A4B 16 GB Comparison](https://huggingface.co/datasets/Qtensor/gemma-4-edge-benchmarks/resolve/main/assets/gemma4_26b_a4b_16gb_comparison.png)

Raw per-problem MATH-500 (`1,500` rows), HumanEval (`750` rows), 4K CoT (`75` rows) Parquet traces, and verbatim audit receipts are published in **[`Qtensor/gemma-4-edge-benchmarks`](https://huggingface.co/datasets/Qtensor/gemma-4-edge-benchmarks)**.

---

## 30-Second Quickstart (Open WebUI / Cline / Roo Code)

### Requirements

```bash
pip install "transformers>=5.10.1" "torch>=2.2.0" safetensors accelerate huggingface_hub pillow fastapi uvicorn
```

*(Install `triton` on Linux/Windows CUDA `sm >= 80` for fused MoE, Flash-Decoding, INT8 LM-head, and RMSNorm kernels + automatic `bs=1` CUDA Graphs; `sm_80/86` Ampere GPUs use our verified `uint8` bit-decode FP8 fallback automatically.)*

### Option A — Stock `transformers serve` (Zero Custom Server Code)

```bash
transformers serve Qtensor/gemma-4-26b-a4b-it-qtensor --trust-remote-code --host 127.0.0.1 --port 8000
```

*(Point Open WebUI, Cline, Roo Code, or any OpenAI SDK client directly at `http://127.0.0.1:8000/v1` — `model.generate()` automatically activates our `bs=1` Hybrid Ring CUDA Graph decoder.)*

### Option B — Bundled `qtensor_serve.py` (SSE + Reasoning Split + Base64/URL Vision + RFC-8259 Tool Calling)

```bash
hf download Qtensor/gemma-4-26b-a4b-it-qtensor qtensor_serve.py --local-dir .
python qtensor_serve.py --model Qtensor/gemma-4-26b-a4b-it-qtensor --vision-offload auto --host 127.0.0.1 --port 8000
```

### Option C — Minimal Python (`AutoModelForMultimodalLM`, Text + Image)

```python
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

REPO_ID = "Qtensor/gemma-4-26b-a4b-it-qtensor"

processor = AutoProcessor.from_pretrained(REPO_ID, trust_remote_code=True)
model = AutoModelForMultimodalLM.from_pretrained(
    REPO_ID,
    trust_remote_code=True,
    device_map="auto",          # WDDM-aware vision_offload="auto" enabled by default
).eval()

# 1. Text inference (automatic bs=1 CUDA Graph decode inside generate())
msgs = [{"role": "user", "content": "Solve 7x - 11 = 3x + 25 for x and compute x^2 + 2x - 1."}]
prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = processor.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))

# 2. Native Multimodal Vision inference (supports arbitrary dynamic aspect ratios)
img = Image.new("RGB", (224, 224), color=(15, 75, 240))
v_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "What color is this image?"}]}]
v_prompt = processor.apply_chat_template(v_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
v_inputs = processor(text=v_prompt, images=[img], return_tensors="pt", add_special_tokens=False)
v_inputs = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in v_inputs.items()}
with torch.no_grad():
    v_out = model.generate(**v_inputs, max_new_tokens=48, do_sample=False)
print(processor.tokenizer.decode(v_out[0, v_inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## Audited Stage 2 Comparison (RTX 5080 16 GB Windows, Binary GiB, Greedy)

All models were evaluated on the identical deterministic RTX 5080 cohort (`100` MATH-500 Levels 3–5 problems with `max_new_tokens=2048`, `50` HumanEval problems with `max_new_tokens=512`, and `5 × 4K CoT` stress prompts with `max_new_tokens=4096`), strict greedy decoding (`do_sample=False` / `temperature=0.0`, `top_k=1`, `seed=42`, `cache_prompt=false`), default `f16`/`bf16` KV cache (no KV quantization), `enable_thinking=False`, and verified **1:1 input token ID parity (`216/216`, zero double-`<bos>`)**. All memory numbers are exact **binary GiB (`bytes / 1024^3`)**.

| Variant | Runtime & Vision | Static GPU VRAM (GiB) | Peak 8K GPU VRAM (GiB) | Host RAM (GiB) | `bs=1` @ `512` (tok/s) | `bs=1` @ `8K` (tok/s) | MATH-500 Strict / SymPy\* | HumanEval (50) | 4K CoT Stability |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V4-FP4-G32` (This Release)** | **PyTorch + Triton + RingCG • Native Vision (`0` NaNs)** | **14.124** `gpu` / **13.570** `vcpu` | **14.406** | **0.000** `gpu` / **0.554** `vcpu` | **131.65** *(16.24 eager)* | **106.62** | **81 / 88** | **49/50 (98%)** | **4/5** (`0` loops, `0` NaNs) |
| **`UD-IQ4_NL` (`-ngl 99`)** (`unsloth/gemma-4-26B-A4B-it-GGUF`) | llama.cpp CUDA 13.5 • Text-only | 13.521 | 13.631 | 0.762 | 159.41 | 152.27 | 78 / 83 | 49/50 (98%) | 4/5 (`0` loops, `0` NaNs) |
| **`UD-IQ4_NL` + `mmproj-F16.gguf`** (`1.11 GiB` vision probe) | llama.cpp CUDA 13.5 • Vision (`--fit off` / `--fit on`) | 14.617 | 14.665 | 0.762 | 120.94 / 114.45 | 110.17 / 74.90 | *(same weights: 78 / 83)* | *(49/50)* | *(4/5)* |
| **`UD-IQ3_XXS` (`-ngl 99`)** (`unsloth/gemma-4-26B-A4B-it-GGUF`) | llama.cpp CUDA 13.5 • Text-only | 11.476 | 11.586 | 0.596 | 168.46 | 148.32 | 83 / 88 | 49/50 (98%) | 4/5 (`0` loops, `0` NaNs) |
| **`UD-Q4_K_M` (`-ngl 99`)** (`unsloth/gemma-4-26B-A4B-it-GGUF`) | llama.cpp CUDA 13.5 • Text-only (WDDM spillover) | 16.367 (`CUDA0`) | WDDM thrash | — | 5.34 | 3.51 | *(WDDM stall)* | — | — |
| **`UD-Q4_K_M` (`-ncmoe 8`)** (`unsloth/gemma-4-26B-A4B-it-GGUF`) | llama.cpp CUDA 13.5 • Text-only (CPU MoE offload) | 13.412 | 13.521 | **4.307** | 77.50 | 73.74 | 84 / 90 | 49/50 (98%) | 5/5 (`0` loops, `0` NaNs) |

> **Audit & Methodology Notes:**
> - **\*Strict vs. Deterministic SymPy MATH-500 Scoring:** Strict scores use our unmodified `grade_math_robust` regex/SymPy baseline for 100% continuity with our E2B and 12B benchmarks. Deterministic SymPy equivalence (`grade_math_sympy_equiv`) re-scores the exact saved outputs without re-inference, normalizing benign LaTeX formatting differences (`90` vs `90^\circ`, `11\sqrt{2}` vs `11\sqrt2`, `4210_5` vs `4210_{5}`, `10\%` vs `10`, unordered root sets `1,-2` vs `-2, 1`, `a \pm b`, and `(3,4]` vs `3 < \lambda \le 4`). Under deterministic SymPy equivalence, **`V4-FP4-G32` scores `88/100`** (`+5` over `UD-IQ4_NL`'s `83/100`, matching `UD-IQ3_XXS`'s `88/100`, and within `2` points of `UD-Q4_K_M`'s `90/100`), with only **1 arithmetic error** across 89 completed problems (`11` reached the `2,048` token cap cleanly).
> - **16 GB Multimodal Reality (`UD-IQ4_NL` + `mmproj-F16.gguf`):** `unsloth/gemma-4-26B-A4B-it-GGUF` provides `gemma-4-26B-A4B-it-UD-IQ4_NL.gguf` (`12.68 GiB` on disk, mixing `30` `IQ4_NL` and `29` `IQ3_S` tensors). Text-only it runs at `159.4 / 152.3 tok/s`, but attaching `mmproj-F16.gguf` (`1.11 GiB`) pushes 16 GB Windows Peak 8K VRAM to **`14.665 GiB`** (`+0.762 GiB` Host) and drops throughput under WDDM pressure to **`120.9 / 110.2 tok/s`** (`--fit off`) or **`114.5 / 74.9 tok/s`** (`--fit on`). **`V4-FP4-G32`** delivers native multimodal vision at lower peak GPU VRAM (`14.406 GiB`), faster `512` decode (`131.65 tok/s`), and `+5` points higher SymPy MATH-500 accuracy (`88%` vs `83%`).
> - **HumanEval Parity:** All evaluated 26B-A4B models scored an identical **`49/50 (98%)`**, missing only `HumanEval/32`.
> - **Exact Static Weights vs. PyTorch Allocator:** `V4-FP4-G32` safetensors weight footprint is **`14.1244 GiB`** (`14.2595 GiB` allocated with 2 MiB block alignment) in `vision_offload="gpu"` mode and **`13.5704 GiB`** (`13.6754 GiB` allocated, `13.8828 GiB` reserved) in `vision_offload="cpu"` mode.

---

## Architecture & Kernel Breakdown (`V4-FP4-G32`)

| Component | Precision / Format | Exact Weight Footprint | Runtime Kernel (`sm_80+`) |
| :--- | :--- | :---: | :--- |
| **128 Routed MoE Experts × 30 Layers** (`top_k=8`, `I=704`) | **FP4-G32** (`E2M1` + `FP8 E4M3` group-32 scales + per-expert `FP32` global scale; natural-routing activation-aware calibration) | **11.2995 GiB** | In-register 128B-coalesced Triton 8-expert Gather-GEMV (`53.86 us` / `469.75 GB/s` standalone) |
| **Attention** (25 sliding @ `1,024` + 5 global `k_eq_v` @ `L5,11,17,23,29`) | Per-output-channel **FP8** (`float8_e4m3fn`) | **1.0352 GiB** | Split-K Triton FP8 GEMV (`sm_89+`) / verified `uint8` bit-decode Triton FP8 (`sm_80/86`) + Zero-Copy GQA Flash-Decoding (`4.55×–18.14×`) |
| **Always-On Shared Dense MLP** (`I=2,112`) | Per-output-channel **FP8** (`float8_e4m3fn`) | **0.4993 GiB** | Split-K Triton FP8 GEMV (`sm_89+`) / `sm_80/86` Triton fallback |
| **Tied `262,144 × 2,816` `embed_tokens` / `lm_head`** | **Group-64 Symmetric INT8** (zero duplication) | **0.7090 GiB** | Zero-temp-buffer fused Triton Group-64 INT8 LM-Head GEMV |
| **Vision Tower (`27`-layer ViT) + Multimodal Projector** | **FP8** ViT encoder linears + native **BF16** projector & norms (`0` audio tensors) | **0.5600 GiB** (`0.5540` ViT + `0.0060` proj) | Native BF16/FP8 PyTorch Vision (`vision_offload="auto"`) |
| **Routers, Norms & Layer Scalars** | Native **BF16** (100% preserved) | **0.0214 GiB** | IEEE `tl.sqrt_rn` Triton `Gemma4RMSNorm` (weighted & weightless) |
| **Hybrid Ring KV Cache (`512` → `8,192`)** | Native **BF16** (25 sliding rings capped at `1,024` + 5 global buffers) | **0.1074 → 0.3516 GiB** (`+0.2441`) | True O(1) circular ring (`pos % 1024`, zero `.roll()` copies) + `512`-token chunked prefill + single-graph CUDA Graph (`100/100` @ 512, `32/32` Cross-`1,024` parity) |
| **Total Static Model Weights** | **Zero-Fragmentation Largest-First CUDA Placement** | **14.1244 GiB** (`13.5704 GiB` `vcpu`) | Universal `sm_80+` (RTX 30 / 40 / 50 & Jetson Orin) |

### Universal `sm_80 / sm_86` Verification (RTX 30-Series Safety)
Forcing the `sm_80/sm_86` `uint8` bit-decode Triton FP8 fallback path (`triton_fp8_gemv_sm80_fallback`, `6,560` live calls) produced **`32/32` exact greedy token agreement** (`cos_sim = 0.999974`, `0` NaNs) against the native `sm_89+` FP8 path and passed both `224×224` and `640×360` dynamic-resolution vision checks cleanly.

---

## Operational Disclosures

- **WDDM-Aware `vision_offload="auto"` (Default):** On load, QTensor inspects `torch.cuda.mem_get_info()`. When free VRAM is `< 15.2 GiB` (typical on Windows 16 GB desktop GPUs where DWM reserves `~0.8–1.2 GiB`), `"auto"` automatically places the `0.5540 GiB` ViT encoder in pinned Host RAM (`13.5704 GiB` GPU weights) and streams it onto CUDA on demand only during image encoding, preventing Windows WDDM PCIe paging during 8K decode. On headless 16 GB Linux or 24 GB+ GPUs (`>= 15.2 GiB` free), `"auto"` keeps 100% of weights on GPU (`14.1244 GiB`, `0.0000 GiB` Host). Override explicitly anytime via `vision_offload="gpu"` or `vision_offload="cpu"`.
- **`trust_remote_code=True` & Runtime-Only Hygiene:** Loading requires `trust_remote_code=True` for QTensor's custom MoE/FP8/INT8/Ring-KV inference runtime. This repository contains strictly inference-only runtime files, weights, tokenizer/processor configs, `qtensor_serve.py`, `LICENSE`, `NOTICE`, `qtensor_manifest.json`, and `SHA256SUMS.txt` — zero calibration, quantization, or compiler source code is bundled.

---

## License & Attribution

Released under the **Apache License 2.0**, preserving upstream attribution to **Google LLC** for [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) ([Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license)). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full details.

For commercial pilots, sovereign edge deployments, or custom fine-tune compilation:

* **Website:** [qtensor.com.au](https://qtensor.com.au)
* **Consulting & Pilots:** `consult@qtensor.com.au`
