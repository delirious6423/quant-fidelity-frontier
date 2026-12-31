---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: text-generation
base_model:
  - Qwen/Qwen3.8-Flash-Next
  - huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated
  - hiru2005/Sync-shared
base_model_relation: quantized
tags:
  - abliterated
  - gguf
  - sync
  - qwen4_exp
  - image-text-to-text
---

# Qwen3.8-Flash-Next-Abliterated-Sync

![Overview: model identity, evaluation, downloads and compatibility](assets/model-card.svg)

**An abliterated shared dense GGUF for Sync-Strata (`Sync-XS` / `Sync-S` / `Sync-M`), as a drop-in replacement for the `hiru2005/Sync-shared` common file or as a 431 MiB patch for an existing copy.**

## Edited tensors

Weight edit only. No training, fine-tuning, or distillation.

| Layers | Tensors | Weight |
| :--- | :--- | ---: |
| Layers 6–41 | 72 dense residual writers: `ffn_down_shexp.weight` (36), `ssm_out.weight` (27), `attn_output.weight` (9) | α = 1.95 |

Untouched: every quantization scale, all 24,576 routed MoE experts (`experts.v2.bin`), `mtp-rt`, tokenizer, PLE tables, layers 0–5 and 42–47, attention gates/QKV/routers, `token_embd`, and the `output` LM head. The edited tensors are about 431 MiB of the 30.45 GiB shared file; every byte outside them is bit-for-bit identical to upstream.

## Downloads

The examples in [USAGE.md](USAGE.md) use the shared GGUF; that is an example choice, not a measured recommendation.

| Variant | Model file | Size | SHA-256 | Notes |
| :--- | :--- | ---: | :--- | :--- |
| `Sync-common` | [native-gguf/Qwen3.8-Flash-Next-Abliterated-Sync-common.gguf](https://huggingface.co/onemunanoyo/Qwen3.8-Flash-Next-Abliterated-Sync/blob/main/native-gguf/Qwen3.8-Flash-Next-Abliterated-Sync-common.gguf) | 32.69 GB (30.45 GiB) | `110ad4ee8006f23f26662fae2975c98ed8284e670cd48718a2fc11b5cbc6c108` | Drop-in replacement for `Qwen3.8-Flash-Next-Sync-common.gguf`; same byte length as upstream |
| `patch` | [patch/dense_mid_6_41_a195_dual.patch.bin](https://huggingface.co/onemunanoyo/Qwen3.8-Flash-Next-Abliterated-Sync/blob/main/patch/dense_mid_6_41_a195_dual.patch.bin) | 0.45 GB (0.42 GiB) | `12ce25e73dcb49b3afad90d0e2ca7243363376f2e42cd648647219f0454099d3` | Raw payload of the 72 edited tensors, for an existing `hiru2005/Sync-shared` copy |

File sizes use decimal GB (1 GB = 10⁹ bytes) and are **not** RAM or VRAM requirements.

[SHA-256 checksums](SHA256SUMS) · [Full artifact manifest](MANIFEST.json)

### Shared and auxiliary files

| Component | File | Size | Required for |
| :--- | :--- | ---: | :--- |
| Patch manifest | `patch/patch_manifest.json` | 35,087 B | Source/target SHA-256, per-tensor offsets and hashes |
| Patcher / auditor | `patch/apply_patch.py` | 8,357 B | Applying the patch (`--input`/`--output`) and full audit (`--verify`); Python 3 stdlib only |
| Evaluation summary | `audit/eval_summary.json` | 9,710 B | Aggregate evaluation numbers (`Sync-XS` and `Sync-S`) |
| Patch report | `audit/patch_report.json` | 43,822 B | Recorded edit statistics |
| Edit vector | `audit/refusal_dir.npy` | 20,608 B | Recorded edit vector (`float64`) |

## Runtime compatibility

| Runtime | Status | Version / notes |
| :--- | :--- | :--- |
| Sync-Strata | Used for the evaluation below | `Sync-XS`, `Sync-S` and `Sync-M` packs, including Sync-Strata Desktop; verified locally |

- The shared GGUF has the exact byte length of upstream (`32,692,038,016` bytes), so Sync-Strata recognizes it without extra flags. All three packs read from this one shared file.
- After replacing the file, do not run Sync-Strata's upstream SHA-256 repair on `native-gguf`: it compares against the unmodified upstream digest and would flag or overwrite this copy.
- Running `strata` directly from the CLI: pass `--native` and `--ple-gguf` pointing to the exact same path; two different GGUF paths make `strata` register dense tensors twice.
- A `Sync-XS`, `Sync-S` or `Sync-M` pack (routed experts, `mtp-rt`, tokenizer, PLE tables) is still required; this repository carries only the shared dense file and the patch.

## Evaluation

[Full evaluation tables, conditions and records](EVALUATION.md)

## License and credits

- License: Qwen Community License 1.0 (`license_name: qwen-community-1.0`; copy included as `LICENSE` in the repository).
- Original model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next); abliterated BF16 source: [huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated); Sync shared weights and Sync-Strata format/engine: [hiru2005/Sync-shared](https://huggingface.co/hiru2005/Sync-shared) ([hiruhiru2005/sync-strata](https://github.com/hiruhiru2005/sync-strata))

## Support

If you find this release useful and would like to help fund compute for future open-weight experiments:

[![Support on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/onemunanoyo)
