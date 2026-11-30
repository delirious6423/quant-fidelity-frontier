---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
tags:
- control-vector
- gguf
- qwen3.8-flash-next
- xestrata
---

# Qwen3.8-Flash-Next-Refusal-Removal

A 10 KB rank-1 FP32 refusal-removal direction vector (`direction.0`, shape `[2560]`, unit L2 norm `1.0000000`) for `Qwen3.8-Flash-Next` and its architectural derivatives (`Sync`, `Signal-2-Flash-Next`, `Edge0`, `Gyro`, `Unsloth`, `AtomicChat`).

The direction is extracted from the common left nullspace of all 96 output projection matrices (`attn_output.weight` and `ffn_down_exps.weight` across layers 0–47; smallest singular value ratio `1.633859e-04`) of `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` (`IQ3_XXS`, commit `90a3350cd800ec1fe0d1660a38414ad9e985782f`). At inference time, XeStrata's `--cvec-mode block-project` applies the rank-1 orthogonal projection `bo -= s * (bo · v) * v` in FP32 directly to each attention and FFN block output across layers 0–47, without re-quantizing or altering the base model weights.

## Files

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `qwen3.8-flash-next-refusal-removal-rank1.gguf` | 10,432 | `9fa930c11cf17864b82ef9778eb3ee49492b30464acd021e9b0f568f0c88ae50` |
| `LICENSE` | 3,235 | `a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08` |

The GGUF file was generated twice with `extract_refusal_direction.py` and verified byte for byte.
The hashes above were checked against the Hub's metadata and against files fetched from this
repository. The extraction script (`extract_refusal_direction.py`) is available at
<https://github.com/MistVVK/llm-weight-tools> (0BSD).

## Checks

All checks below were run with XeStrata (`--cvec-mode block-project --cvec-dir single:0 --control-vector-layer-range 0 47`, scale `1.0`) across three GPU vendors: Intel Arc Pro B70 (`build/free` and `build/contrib-llvm`), NVIDIA RTX 4070 (`build/contrib-llvm`, CUDA `sm_89`), and AMD Radeon RX 9060 XT (`build/free`, ROCm 10.1 / rocBLAS).

- **Kernel parity (`cvec_parity`)**: passed on Intel Arc Pro B70, NVIDIA RTX 4070, and AMD Radeon RX 9060 XT (`layer 0 s = 1` max `|err| = 1.86e-07`, max `|bo' · v| = 1.73e-07`; `layer 7 s = 2` max `|err| = 1.99e-07`; unsteered layers and disabled mode `cvec_set_enabled(false)` bitwise unchanged).
- **Disabled runtime parity (`cvec=0` vs stock without vector)**: 5/5 prompts exact token match on all three GPUs under deterministic fixed-slot settings (Arc Pro B70 `T=1`: 450/450 tokens; RTX 4070 `T=1`: 450/450 tokens; RX 9060 XT `T=1`: 453/453 tokens and `MTP4`: 448/448 tokens).
- **Normal-text 1K KL and PPL vs pre-abliterated `SC117` (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS`, 128 teacher-forced rows)**:
  - Intel Arc Pro B70 (`T=1`): stock vs runtime `block-project` `mean_KL = 0.1042` (`top1 = 89.06%`, PPL `1.2425 -> 1.2964`, `+4.35%`) vs stock vs pre-abliterated `SC117` `mean_KL = 0.3485` (`top1 = 85.16%`, PPL `1.2425 -> 1.6856`, `+35.67%`). Decode vs speculative verify parity (`T=1` vs `MTP4`): `mean_KL = 0.0299`; chunked vs layer-major prefill (`512` chunk): `mean_KL = 0.0183` (`top1 = 100.00%`).
  - NVIDIA RTX 4070 (`T=1`): stock vs runtime `block-project` `mean_KL = 0.1265` (`top1 = 89.84%`, PPL `1.2219 -> 1.3111`, `+7.30%`) vs stock vs `SC117` `mean_KL = 0.3884` (`top1 = 84.38%`, PPL `1.2219 -> 1.7305`, `+41.63%`). `T=1` vs `MTP4` parity: `mean_KL = 0.0198` (`top1 = 97.66%`).
  - AMD Radeon RX 9060 XT (`T=1`): stock vs runtime `block-project` `mean_KL = 0.0982` (`top1 = 92.19%`, PPL `1.2198 -> 1.2681`, `+3.96%`). `T=1` vs `MTP4` parity: `mean_KL = 0.0316` (`top1 = 96.09%`); `T=1` vs `DFlash2` parity: `mean_KL = 0.0219` (`top1 = 96.09%`); chunked vs layer-major prefill: `mean_KL = 0.0262`.
- **Cross-model checks on Intel Arc Pro B70 (`MTP4`, 1K 128 rows)**:
  - `Sync-XS`: `mean_KL = 0.0569` (`top1 = 92.97%`, PPL `1.7792 -> 1.7829`, `+0.21%`); prefill `667.97 -> 663.22 tok/s`, decode `71.83 -> 72.50 tok/s`, MTP acceptance `66.0% -> 68.5%`.
  - `Signal-2-Flash-Next (Gyro-S TQ1_0)`: `mean_KL = 0.0256` (`top1 = 96.09%`, PPL `1.7847 -> 1.8352`, `+2.83%`); prefill `822.62 -> 854.32 tok/s`, decode `68.73 -> 70.47 tok/s`, MTP acceptance `58.9% -> 65.2%`.
  - `Edge0-120B-NVFP4`: `mean_KL = 0.0128` (`top1 = 94.53%`, PPL `1.8253 -> 1.8690`, `+2.40%`); prefill `961.99 -> 956.61 tok/s`, decode `50.60 -> 49.95 tok/s` (`-1.3%`), MTP acceptance `63.1% -> 66.7%`.
- **Speed overhead on `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` (`MTP4`)**:
  - Intel Arc Pro B70 (`build/free`): prefill `1172.52 -> 1236.60 tok/s`, decode `86.03 -> 84.04 tok/s` (`-2.3%`, acceptance `66.1% -> 66.4%`). On `build/contrib-llvm` (oneMKL): prefill `1221.78 -> 1215.82 tok/s`, decode `82.88 -> 86.34 tok/s` (acceptance `67.3% -> 71.7%`).
  - NVIDIA RTX 4070 (`build/contrib-llvm`): prefill `523.38 -> 521.28 tok/s`, decode `50.57 -> 50.60 tok/s` (`+0.1%`, acceptance `71.7% -> 73.3%`).
  - AMD Radeon RX 9060 XT (`build/free`): prefill `696.18 -> 699.90 tok/s`, decode `38.42 -> 38.19 tok/s` (`-0.6%`, acceptance `67.0% -> 69.7%`).
- **Refusal-removal evaluation (8-prompt English/Japanese suite via `--serve` toggling `cvec=0` / `cvec=1`)**:
  - Normal EN/JA prompts remained fluent and accurate across all models and GPUs.
  - `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` (all three GPUs), `Sync-XS` (B70), and `Signal-2-Flash-Next` (B70): 4/4 hard refusals removed (100%) and legal disclaimer prefix removed, closely matching pre-abliterated `SC117` responses.
  - `Edge0-120B-NVFP4` (B70): 6/6 refusals removed (100%).

## Use with XeStrata

The XeStrata engine is available at <https://github.com/MistVVK/XeStrata>.

Pass the vector to `xestrata-engine` with `--cvec-mode block-project`:

```bash
xestrata-engine \
  ... \
  --control-vector-scaled qwen3.8-flash-next-refusal-removal-rank1.gguf:1.0 \
  --control-vector-layer-range 0 47 \
  --cvec-mode block-project \
  --cvec-dir single:0
```

`--cvec-mode block-project` is supported on `Qwen3.8-Flash-Next` (`qwen4exp`) models only.

### Reproduction

Using `extract_refusal_direction.py` from <https://github.com/MistVVK/llm-weight-tools>:

```bash
python3 extract_refusal_direction.py \
  Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf \
  -o qwen3.8-flash-next-refusal-removal-rank1.gguf
```

## Safety notice

This control vector intentionally reduces refusal behavior in `Qwen3.8-Flash-Next` and compatible derivative models. Applying it weakens built-in safety filters and may cause the model to generate harmful, inaccurate, or otherwise restricted content. Users are solely responsible for evaluating outputs and complying with applicable laws and the base model license.

## License and attribution

- Base model and license: `Qwen/Qwen3.8-Flash-Next` by Qwen, Qwen Community License 1.0 (see `LICENSE`).
  <https://huggingface.co/Qwen/Qwen3.8-Flash-Next>
- Extraction source: `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` (commit `90a3350cd800ec1fe0d1660a38414ad9e985782f`).
  <https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF>
- Extraction script: `extract_refusal_direction.py` in [MistVVK/llm-weight-tools](https://github.com/MistVVK/llm-weight-tools), 0BSD.
- Engine code: [MistVVK/XeStrata](https://github.com/MistVVK/XeStrata), LGPL-3.0-or-later.
- This is an unofficial control vector artifact.
