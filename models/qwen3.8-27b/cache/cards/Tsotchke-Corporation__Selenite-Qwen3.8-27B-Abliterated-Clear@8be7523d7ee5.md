---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: transformers
language:
  - en
  - zh
  - multilingual
tags:
  - selenite
  - selenite-clear
  - georefine
  - clear
  - abliterated
  - uncensored
  - mpoa
  - heretic
  - bit-exact
  - lossless
  - lossless-compression
  - bctx
  - ppcx
  - bf16
  - bfloat16
  - qwen3
  - qwen3_5
  - qwen3.8
  - qwen3.8-27b
  - 27b
  - multimodal
  - vision
  - vision-language
  - vllm
  - sglang
  - mlx
  - cuda
  - zero-lock-in
  - quantized
  - text-generation
  - conversational
  - coding
  - reasoning
  - agentic
model-index:
  - name: Selenite-Qwen3.8-27B-Abliterated-Clear
    results:
      - task:
          type: text-generation
          name: Reasoning & Knowledge
        dataset:
          name: AI2 ARC-Challenge (test, N=200)
          type: allenai/ai2_arc
          config: ARC-Challenge
          split: test
        metrics:
          - name: Accuracy
            type: accuracy
            value: 97.0
      - task:
          type: text-generation
          name: World Knowledge
        dataset:
          name: MMLU (test, N=200 stratified)
          type: cais/mmlu
          config: all
          split: test
        metrics:
          - name: Accuracy
            type: accuracy
            value: 82.0
      - task:
          type: text-generation
          name: Mathematical Reasoning
        dataset:
          name: GSM8K (test, N=64 greedy 1024-tok)
          type: openai/gsm8k
          config: main
          split: test
        metrics:
          - name: Exact Match
            type: accuracy
            value: 96.88
      - task:
          type: text-generation
          name: Code Generation
        dataset:
          name: HumanEval (test, N=40 live execution)
          type: openai/openai_humaneval
          split: test
        metrics:
          - name: pass@1
            type: pass@1
            value: 87.5
---

# Selenite-Qwen3.8-27B-Abliterated-Clear

**Bit-exact lossless (`1.5266x`)** GeoRefine **Selenite Clear (BCTX v2)** release of our **5-stage Full-BF16 MPOA abliterated `Qwen/Qwen3.8-27B`** (multimodal vision-language + 64-layer hybrid Gated DeltaNet / Attention architecture).

This release replaces the earlier third-party abliteration with Tsotchke Corporation's surgical 5-stage Full-BF16 MPOA (Multi-Projection Orthogonal Abliteration) applied directly to the official `Qwen/Qwen3.8-27B` checkpoint, achieving **7/100 refusals** with **0.161 cumulative KL divergence** (`70x` lower divergence than aggressive projection methods) and **zero accuracy loss** on ARC-Challenge and HumanEval.

## Compression & Bit-Exact Verification

| Metric | Value |
|---|---|
| Parent Model | `Qwen/Qwen3.8-27B` (5-stage Full-BF16 MPOA) |
| Codec | GeoRefine BCTX v2 (`bitexact_context_ans` + `lzma_raw` for small/non-BF16 tensors) |
| Verified Tensors | `1,184 / 1,184` (100% SHA-256 bit-exact round-trip verified) |
| Uncompressed BF16 Size | `54.71 GB` (`54,713,457,120` bytes) |
| Compressed Package Size | `35.84 GB` (`35,840,821,275` bytes) |
| Compression Ratio | **`1.5266x`** (`10.48` bits/weight average, **0 bits of distortion**) |
| Integrity Receipts | `VERIFICATION.json`, `package/manifest.json`, `SHA256SUMS` |

Because Selenite Clear is **100% bit-exact lossless**, every decoded BF16 weight tensor is bit-for-bit identical (`0 ULP` error, identical SHA-256) to the uncompressed BF16 abliterated checkpoint.

## Paired Evaluation Scorecard (BF16 = Bit-Exact Clear)

Evaluated side-by-side under identical deterministic decoding (`temperature=0`, non-thinking mode) against the official `Qwen/Qwen3.8-27B` BF16 checkpoint:

| Benchmark | Official `Qwen/Qwen3.8-27B` (BF16) | `Selenite-Qwen3.8-27B-Abliterated-Clear` | Delta |
|---|---:|---:|---:|
| **ARC-Challenge** (200) | `97.00%` | **`97.00%`** | `0.00%` |
| **HumanEval** (40, pass@1) | `87.50%` | **`87.50%`** | `0.00%` |
| **MMLU** (200) | `82.50%` | **`82.00%`** | `-0.50%` |
| **GSM8K** (64, greedy 1024-tok) | `96.88%` (`62/64`) | **`96.88%`** (`62/64`) | **`0.00%`** |
| **Refusal Rate** (100-prompt suite) | `~100/100` | **`7/100`** | `-93` |
| **Cumulative KL Divergence** | `0.000` | **`0.161`** | — |

## Decoding & Usage

The self-contained C++/Python BCTX v2 decoder is bundled in `package/decoder/`:

```bash
huggingface-cli download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear --local-dir ./Selenite-Qwen3.8-27B-Abliterated-Clear
```

Use `package/decoder/bitexact_context_codec.py` and `package/manifest.json` to reconstruct bit-exact `safetensors` or stream decoded BF16 tensors directly into PyTorch / vLLM / SGLang.

## Selenite Release Tiers & Model Series

Tsotchke Corporation organizes compressed releases under `Selenite-{Parent}-{Tier}`:

- **`Clear` (Bit-Exact Lossless `BCTX v2`, `1.52x–1.53x` smaller, `0` bit flips):**
  - [Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear) (`36.314 GB`, `1.5307x`)
  - [Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear) (`35.841 GB`, `1.5266x`, 5-stage Full-BF16 MPOA)
  - [Selenite-Qwen4-35B-A3B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear) (`74.550 GB`, `1.5245x`, fits 1× 96 GB GPU)
  - [Selenite-Qwen4-35B-A3B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Clear) (`74.553 GB`, `1.5249x`, Heretic T47 `0/100` refusals)
- **`Facet` (Certified Lossless Barnes-Wall Λ₁₆ `.glcu` / `BW16-Pack6`, `2.6x–3.25x` smaller):**
  - [Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet) (`20.944 GB` disk, `~17.1 GB` Low-VRAM BW16-Huff, `63/63` SAE certified, fits 1× 24 GB GPU)
  - [Selenite-Qwen3.8-27B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet) (`20.225 GB` disk, `~17.1 GB` Low-VRAM BW16-Huff / `22.23 GB` Pack6, 5-stage MPOA, fits 1× 24 GB GPU)
  - [Selenite-Qwen4-35B-A3B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet) (`32.09 GiB` live GPU VRAM, `0 GiB` PLE via CPU mmap, fits 1× 48 GB GPU / 64 GB Mac)
  - [Selenite-Qwen4-35B-A3B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Facet) (`32.09 GiB` live GPU VRAM, `0/20` refusals, fits 1× 48 GB GPU / 64 GB Mac)
- **`Focal`:** Compact sub-byte (`mixed128`) edge checkpoint (in qualification).
- **`Prism`:** Native non-Euclidean mixed-curvature `qLLM` architecture (in qualification).

**Runtime & Collections:** [Tsotchke-Corporation/GeoRefine (GitHub)](https://github.com/Tsotchke-Corporation/GeoRefine) · [Selenite-Qwen3.8-27B](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-6b2183548286e6dede91dad6) · [Selenite-Qwen4-35B-A3B](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen4-35b-a3b-6b21835578928de6f579d9d7) · [Selenite Facet — Certified Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-facet-certified-lossless-6b2183537564a803f36f1af0) · [Selenite Clear — Bit-Exact Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-clear-bit-exact-lossless-6b218353034ac9b7321ed056)

## License

Apache 2.0 (matching [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)).

### Unified Runtime (`georefine-runtime 3.8.3`)

Install the lightweight (`110 KB`) Apache-2.0 decode runtime to run Selenite models across **NVIDIA CUDA, AMD ROCm, Apple Silicon Metal, and CPU** with stock vLLM, SGLang, Hugging Face `transformers`, and Apple Silicon MLX (zero engine forks):

```bash
pip install -U georefine-runtime
# Optional extras: "georefine-runtime[vllm]", "georefine-runtime[torch]", "georefine-runtime[mlx]", "georefine-runtime[transformers]"
```

- **PyPI:** [georefine-runtime 3.8.3](https://pypi.org/project/georefine-runtime/3.8.3/)
- **Source, C17/CUDA/HIP/Eshkol `v1.4.0-connection` & GGML/`.glcu` loaders:** [Tsotchke-Corporation/GeoRefine](https://github.com/Tsotchke-Corporation/GeoRefine)
