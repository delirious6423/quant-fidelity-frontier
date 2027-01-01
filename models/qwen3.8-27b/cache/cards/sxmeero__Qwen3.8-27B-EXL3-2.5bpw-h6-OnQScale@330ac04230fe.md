---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: exllamav3
pipeline_tag: image-text-to-text
datasets:
  - StillDeadcode/qwen3.8-27b-quant-challenge
tags:
  - exllamav3
  - exl3
  - quantization
  - hybrid-ptq
  - onq-scale
  - qwen3.8
  - gdn
  - safetensors
---

# Qwen3.8-27B — Stock EXL3 2.5 bpw (`P4v6 + OnQ-Scale`, 6-bit `lm_head`)

A **100% stock ExLlamaV3 `v1.7.6` (`mul1`)** quantization of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) produced on a **single 24 GB GPU** using the open-source MIT [`hybrid-ptq`](https://github.com/sxmeero/hybrid-ptq) pipeline (`P4v6` global VRAM DP bit allocation + frozen-trellis **`OnQ-Scale`** recovery at `step48, alpha=0.5`).

- **Zero custom kernels or forks:** Loads directly in unmodified upstream ExLlamaV3 `v1.7.6+` (`custom_keys=[]`), TabbyAPI, `trellis-serve`, and vLLM XPU.
- **License:** **Apache License 2.0** (matching upstream `Qwen/Qwen3.8-27B`; see bundled `LICENSE` and `NOTICE`).

---

## Memory & Storage Footprint (`GB` Decimal and `GiB` Binary)

| Component | Decimal (`GB`, 10^9) | Binary (`GiB`, 2^30) | Placement |
| --- | --- | --- | --- |
| **Resident GPU Weights (`text_trunk` + 6-bit `lm_head`)** | **8.4378 GB** *(cap `8.44 GB`)* | **7.8583 GiB** | **GPU VRAM** |
| Host-RAM BF16 `embed_tokens` (`-eb 16`) | 2.5428 GB | 2.3682 GiB | Host System RAM (`0 B` VRAM) |
| Text Disk Footprint (excl. MTP & Vision) | 10.9806 GB | 10.2265 GiB | Disk |
| Optional 5-bit MTP (`-mb 5`) + 6-bit Vision (`-vb 6`) | 0.2657 GB + 0.5701 GB | 0.2475 GiB + 0.5310 GiB | Optional |
| **All Safetensors Weights (excl. ~24 MB tokenizer/config)** | **11.8165 GB** | **11.0050 GiB** | Disk (`safetensors` only; full HF repo `11.8407 GB` / `11.03 GiB`) |

- **Bit allocation summary:** `350` trunk tensors at `2.5 bpw`, `50` trunk tensors at `2.0 bpw` (`ssm_in`, `mlp_down`, `mlp_up_gate` only); **100%** of `attn_kv`, `attn_qo`, `ssm_gate`, and `ssm_out` are `>= 2.5 bpw`; `lm_head` is locked at **6.0 bpw** (`0.9541 GB`); `2.6343` non-embed BPW.
- **12 GB GPU headroom (measured on L4):** Comfortable fit on 12 GB consumer GPUs (e.g., RTX 3060 12 GB / RTX 4070 12 GB) with **~2.28–2.71 GiB free** for **FP32 GDN recurrent state** (~151 MB across 48 layers) + `KV8`/`KV4` attention cache: measured `nvidia-smi` peak **`9.29 GiB`** (8K `KV4`, `2.71 GiB` free), **`9.43 GiB`** (8K `KV8`, `2.57 GiB` free), and **`9.70–9.72 GiB`** (16K/32K `KV4`/`KV8`, `2.28–2.30 GiB` free), with **`4.51–4.63 GiB`** host RAM (`VmHWM`).

---

## Verified Benchmarks (L4 24 GB, Stock ExLlamaV3 `v1.7.6`, FP32 GDN State)

All speed runs use distinct warmup/prefill/decode prompts (`3,569` prompt tokens + `512` decode tokens, `stop_conditions=[]`, cold prefill + decode-only speed). All KLD runs use FP16 attention KV and FP32 GDN recurrent state.

| Checkpoint (`<= 8.44 GB` cap) | Head | Resident VRAM (`GB` / `GiB`) | WT2 (↓) | Code (↓) | `micro20` (↑) | `cap50` (↑) | 58-doc KLD (↓) | 574-doc KLD (↓) | 574 `p99.9` (↓) | 574 Top-1 (↑) | L4 Decode (`KV8` / `KV4`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `NariQ 2.5` (`llama.cpp` GGUF) | Banded | n/a *(8.44 GB disk)* | 6.6718 | 2.2701 | 18/20 | 43/50 | 0.14916 | 0.13889 | 5.3423 | 87.03% | n/a |
| `EXL3 P1b` (Stage 1 ablation) | 5-bit | 8.4323 / 7.8532 | 6.1014 | 2.2674 | 14/20 | 43/50 | 0.06643 | 0.07224 | 3.7895 | 90.07% | 18.58 / 18.75 |
| `EXL3 P1b + OnQ-Scale` *(control, step80 α=0.75)* | 5-bit | 8.4323 / 7.8532 | **6.1330** | 2.2706 | 14/20 | 43/50 | **0.06573** | 0.07022 | **3.7080** | 90.39% | **19.62 / 19.88** |
| `P4v6` Stage 1 (clean DP 2.44) | 6-bit | 8.4378 / 7.8583 | 6.2766 | **2.2620** | 16/20 | 43/50 | 0.06800 | 0.07269 | 4.1005 | 90.10% | 17.90 / 18.30 |
| **`P4v6 + OnQ-Scale`** *(this release, step48 α=0.5)* | **6-bit** | **8.4378 / 7.8583** | 6.2794 | **2.2641** | **16/20** | **43/50** | 0.06607 | **0.06987** | 3.9951 | **90.46%** | 17.93 / 18.01 |

### Honest Ablations & Evaluation Notes
- **574-doc Challenge KLD (`645,289` positions, `<= 8K` tokens):** `P4v6 + OnQ-Scale` lowers Stage 1 KLD by **−3.88%** (`0.07269 → 0.06987`), achieves **−49.7% lower 574-doc KLD than `NariQ 2.5`** (`0.06987` vs `0.13889`), and holds the best 574-doc KLD, Top-1 (`90.46%`), Code PPL (`2.2641`), 58-doc `p99.9` (`2.458`), and `micro20` (`16/20`).
- **Where ablations won on individual axes:** `P4v4` beat `P4v6` Stage 1 on 574-doc KLD (`0.07064` vs `0.07269`) before recovery, and the 5-bit head control `P1b + OnQ-Scale` slightly beat `P4v6 + OnQ-Scale` on WT2 (`6.1330` vs `6.2794`), 574-doc `p99.9` (`3.7080` vs `3.9951`), and decode speed (`19.62` vs `17.93 tok/s`), while losing 2 points on `micro20` (`14/20` vs `16/20`).
- **No unaligned KLD comparisons:** We do not compare our held-out 574-doc KLD directly against `superbolt-labs/Qwen3.8-27B-EXL3` (`0.04561` in-domain `qbench.py` KLD) without a matched re-score.
- **Scale honesty:** Produced on a single 24 GB L4 GPU (~300K `OnQ-Scale` distillation tokens, ~$21–22 total incl. ablations)—far smaller compute than multi-million-row datacenter QAD runs.

---

## How to Run (Preserve FP32 GDN Recurrent State)

This checkpoint preserves upstream **FP32 GDN recurrent state semantics** across all 48 GDN layers (~151 MB total). Always keep `recurrent_dtype=torch.float32` (`mamba_ssm_dtype="float32"`) and quantize only the attention KV cache (`KV8` or `KV4`):

```python
import torch
from exllamav3 import Cache, Config, Generator, Model, Tokenizer
from exllamav3.cache import CacheLayer_quant
from transformers import AutoTokenizer

model_dir = "./Qwen3.8-27B-EXL3-2.5bpw-h6-OnQScale"
config = Config.from_directory(model_dir)
model = Model.from_config(config)
cache = Cache(
    model,
    max_num_tokens=8192,
    layer_type=CacheLayer_quant,
    k_bits=8,
    v_bits=8,
    recurrent_dtype=torch.float32,
)
model.load(progressbar=True)
tokenizer = Tokenizer.from_config(config)
hf_tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
prompt = hf_tok.apply_chat_template(
    [{"role": "user", "content": "Summarize the role of Gated DeltaNet layers:"}],
    add_generation_prompt=True,
    tokenize=False,
    enable_thinking=False,
)
stop_ids = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []
enc = tokenizer.encode("<|im_end|>", encode_special_tokens=True)
if getattr(enc, "numel", lambda: 0)() == 1:
    stop_ids.append(int(enc[0, 0].item()))
stop_ids = list(dict.fromkeys(stop_ids))

gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
print(
    gen.generate(
        prompt=prompt,
        max_new_tokens=512,
        completion_only=True,
        encode_special_tokens=True,
        stop_conditions=stop_ids,
    )
)
```

### Runtime Notes
- **Chat template, stop conditions & special tokens:** Raw completion prompts may emit literal `<think>`/`</think>` tags or overrun; use `apply_chat_template(..., enable_thinking=False)` with `completion_only=True`, `encode_special_tokens=True`, and `stop_conditions`. Sanitize user text for `<|im_start|>`, `<|im_end|>`, and `<|endoftext|>` before encoding with `encode_special_tokens=True`.
- **Vision API (`v1.7.6`):** ExLlamaV3 `v1.7.6` has no `VisionModel` class—load vision via `Model.from_config(config, component="vision")` and `get_image_embeddings(...)` (`default_chat_prompt` emits `<think>` reasoning).
- **Cache sizing & unload host RAM:** Size `max_num_tokens >= prompt + max_new_tokens` (ExLlamaV3 clamps `max_new_tokens` to remaining cache room). `model.unload()` frees GPU VRAM (~25 MiB torch / ~174 MiB `nvidia-smi`), while host `VmRSS` retains `~0.9 GiB` (repeated cycles untested).
- **2.5 bpw long-context guidance:** Multi-needle facts are recalled cleanly at 16K/32K, while 6-step arithmetic/state tracking degraded at 16K `KV8` (`25` vs `20`) and 32K `KV4` (`17` vs `20`; 16K `KV4` passed `20`). Prefer `KV8` and straightforward prompts for long multi-step tasks.

---

## Method, Terminology & Prior Art

- **`OnQ-Scale` disambiguation:** Our Stage 2 recovery (`OnQ-Scale`) freezes all discrete EXL3 trellis codes and optimizes only stored FP16 `.suh`/`.svh` per-channel scale vectors and RMSNorm/GatedRMSNorm weights (`+0 B` checkpoint overhead) using Candidate-wise Dynamic KL. This is distinct from **OnQ** (*"Right On Q"*, Zheng et al., `arXiv:2610.29378`), which performs on-policy QAT updating both weights and scales on student rollouts.
- **Prior art credited:** Zheng et al. (`arXiv:2610.29378`), Jung et al. ToDi (`arXiv:2505.16297`), zero-byte scale/norm healing (`Morrowmake/fitq`, `Hero422 V3.1-QAD`, QAH `arXiv:2608.20953`), randomized Hadamard transform `.suh`/`.svh` scales (QuIP# `arXiv:2402.04396`, QTIP `arXiv:2406.11235`, ExLlamaV3 `v1.7.6`), DP bit allocation (ExLlamaV3 `doc/optimize.md`, GAMMA `arXiv:2605.18475`, Q-PACE `arXiv:2610.09183`), and FP32 GDN recurrent state semantics (`arXiv:2412.06464`, `arXiv:2609.04098`, LeapQuant `arXiv:2609.38166`, `arXiv:2612.29580`, `arXiv:2611.38968`).
- **Full reproduction code & evidence:** [`sxmeero/hybrid-ptq`](https://github.com/sxmeero/hybrid-ptq) (MIT).

## Transparency & AI Credit

All code, quantization scripts, evaluation harnesses, and documentation used to produce this checkpoint were written by AI—primarily **DeepSeek 4.1 Flash** and **Google Antigravity (Gemini)**—under the direction of `sxmeero` (who set objectives, budgets, and release gates). Every reported benchmark, stock ExLlamaV3 `v1.7.6` load check (`custom_keys=[]`, 48 FP32 GDN layers, `forward_ok=True`), and accounting byte count was empirically measured and verified on hardware.
