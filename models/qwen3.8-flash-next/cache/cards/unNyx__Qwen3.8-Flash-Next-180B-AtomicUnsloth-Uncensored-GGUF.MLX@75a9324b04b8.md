---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
pipeline_tag: image-text-to-text
tags:
- uncensored
- abliterated
- atomicchat
- unsloth
- gguf
- moe
- qwen3_8
- flash-next
- reasoning
---

# Qwen3.8-Flash-Next 180B AtomicUnsloth Uncensored

AtomicChat's uncensored edit of `Qwen/Qwen3.8-Flash-Next` reconstructed in full precision, including a draft-model build. AtomicChat publishes the edit as GGUF quants and a LoRA; this repository contains the merged **BF16 master** (with MTP block) plus accessories.

## Recipe

- Direction: AtomicChat's published `directions.npz` (sha256 matches the hash embedded in their LoRA GGUF): difference-of-means of the residual stream at the last prompt token, entering block 34 of 48, EN prompts, averaged over the four hyper-connection streams.
- Edit: `W' = W − 1.25 · r·rᵀW` on all 146 trunk residual-writer sites (attention/DeltaNet outputs, 512 routed experts × 48 layers, 48 shared experts, PLE value projection, token embedding), applied in FP32 and rounded once to BF16. Routers, hyper-connection weights, and the vision tower untouched.
- The MTP block's residual writers (attention output projection, shared/routed expert down projections) carry the same edit; its input projections, norms, and routers remain stock.
- Quantized-tensor KB metadata (`quantize.imatrix.*`) is included in the quantized files for traceability.

## Files

| File | Size | Notes |
|---|---:|---|
| `qwen3.8-flash-next-180b-atomicunsloth-uncensored-bf16.gguf` | 359 GB | full-precision master, MTP block included (drafting-ready) |
| `mmproj-qwen3.8-flash-next-180b-atomicunsloth-uncensored-bf16.gguf` | 0.9 GB | vision projector (stock, untouched by the edit) |
| `qwen3.8-flash-next-180b-atomicunsloth-uncensored.imatrix.gguf` | 0.6 GB | importance matrix for quantizing from the master |

Verification (weights): all 146 trunk sites match the FP32 formula recomputation bit-for-bit after BF16 rounding; residual component along `r` shrinks to 0.25× on every writer; MTP sites 0.2498–0.2499×; untouched tensors byte-identical to the official release.

AtomicChat BF16 measurements for this edit: JailbreakBench harmful refusals 92.6% → 1.2%, XSTest safe refusals 5.2% → 0.8%, thinking low/xhigh 0/30 refused, MMLU (2000) 87.30% → 86.80%, mean KL 0.020 (neutral) / 0.017 (code).

## License & limitations

- Derived from `Qwen/Qwen3.8-Flash-Next` under the **Qwen Community License 1.0**.
- Refusal removal is based on an English single-token-position direction; China-censored topics are partially unlocked; `xhigh` thinking can loop.
- This model answers requests the original declines. Use is your responsibility.

## Usage

Drop-in for Transformers/vLLM/SGLang/llama.cpp (via `convert_hf_to_gguf.py`). Pass the mmproj file for vision; the MTP block inside the BF16 master supports speculative drafting in runtimes that read it.
