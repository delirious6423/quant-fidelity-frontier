---
license: other
license_name: lil-license-1.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
- local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD
base_model_relation: quantized
library_name: flare
pipeline_tag: image-text-to-text
tags:
- warmind
- duo
- core-parameters
- per-request-steering
- abliterated
- uncensored
- qwen3.8
- qwen3.8-flash-next
- flare
- gb202
- sm120
- csf
---

> **Attribution Notice (`LiL-1.0`):** This model is based on Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD by Local Inference Lab, Inc., a non-profit organization, available at <https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD>. Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD is licensed under the Local Inference Lab License, Version 1.0.

# WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202

**One [Flare](https://github.com/NVIDIA/hyperflare-inference) multi-deployment core (`TP1` + `TP2` + `TP4` in a single repository, loaded model ID `WARMIND-Qwen3.8-Flash-Next-DUO` with `qwen3.8-flash` alias) serving both unsteered [`Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD) and `WARMIND` runtime steering per request on NVIDIA RTX PRO 6000 Blackwell (`gb202`, `sm_120`).**

Switch between unsteered `Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD` (`0.0`, default) and full `WARMIND` steering (`1.0`) on every individual HTTP request via `core_parameters` ([`NVIDIA/hyperflare-inference#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505) by Luke Alonso, generalizing `#404`, shipped in `Flare v0.4.4`) without restarting Flare or storing a second model copy on disk.

## Highlights

- **Single Combined `TP1` + `TP2` + `TP4` Repository:** `flare run` automatically selects the `TP1` (`--gpus 0`), `TP2` (`--gpus 0,1`), or `TP4` (`--gpus 0,1,2,3`) deployment from this repository while sharing stored CSF weight payloads.
- **Self-Contained (`967.7 KiB` Stored Sidecar, Zero Extra Collectives):** The `990,928`-byte (`967.7 KiB`) `warmind-qwen38-v1.2-steering.safetensors` sidecar (`SHA-256: ddda99179a3221379df7d60497348a84996f1b625877bd0b113066f29474d786`) is persisted into `initial-state` at export time so no external sidecar file is needed at runtime. Steering applies post-reduction on the replicated attention output, adding **zero** tensor-parallel collectives on `TP2`/`TP4` (incompatible with `--shard-hyperconnections`, enforced at parameter validation).
- **Unsteered Stock Mode (`core_parameters` omitted or `{"steering_scale": 0.0}`):** Gated via `torch.where(token_scale == 0.0, output, steered)` for per-layer passthrough (`1/16` greedy parity vs unsteered `Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`, `15/16` omitted-vs-`0.0` parity, `90/100 refusals` on our 100-prompt refusal battery).
- **Full WARMIND Mode (`{"core_parameters": {"steering_scale": 1.0}}`):** Applies the full runtime steering projection (`1/16` greedy parity vs static pre-quantized [`WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202), `0/100 refusals` on our 100-prompt refusal battery). *(Note: DUO at `1.0` applies an FP32 activation projection on top of quantized stock `o_proj`/`out_proj`, whereas the static WARMIND checkpoint baked the edit into the weights prior to MXFP8 quantization. Standalone static CSF checkpoint reference metrics — not re-measured on DUO: `0.0363` mean full-248k-vocab forward KL vs stock; `22.6%` SQuAD 2.0 unanswerable fabrication vs `22.2%` stock; `86.5%` MMLU-Pro; `97.5%` GSM8K. Intermediate values `0.0 < s < 1.0` are accepted and each get their own prefix-cache namespace, though only `0.0` and `1.0` are benchmarked here.)*
- **Prefix-Cache & Mixed-Batch Isolation:** `Helios` salts `PrefixHistory` by canonical FP32 parameter value (`9,922` prompt tokens: `0.0 -> 1.0` cached = `0`, `0.75 -> 0.25` cached = `0`, same-scale repeat = `9,922` / `9,922`), and mixed `C=8` (`4x 0.0 + 4x 1.0` in one batch) matched `8/8` solo references with `0` errors.


## Branch Guide (Standalone vs Combined)

> **Recommended:** Use the standalone single-deployment branches below (`--revision gb202-tp1`, `--revision gb202-tp2`, or `--revision gb202-tp4`). `Flare v0.4.4`'s `ignition combine` had a known multi-deployment packaging bug that omitted a payload-location entry for the middle (`TP2`) deployment in the combined `@gb202` revision; standalone branches avoid that issue cleanly and work across `Flare >= v0.4.4` (`v0.4.4`, `v0.5.0`, `v0.5.1`).
>
> | Branch / Revision | Deployment | GPUs | Max Concurrency |
> |---|---|---|---|
> | **`@gb202-tp1`** | Standalone `TP1` DUO | `1x SM120` (`--gpus 0`) | `16` |
> | **`@gb202-tp2`** | Standalone `TP2` DUO | `2x SM120` (`--gpus 0,1`) | `16` |
> | **`@gb202-tp4`** | Standalone `TP4` DUO | `4x SM120` (`--gpus 0,1,2,3`) | `32` |
> | **`@main` / `@gb202`** | Original combined `TP1+TP2+TP4` core | `TP1` / `TP4` | `16` / `32` |

## Minimum Runtime & Quick Start

> **Requires [Flare `>= v0.4.4`](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.4.4)** (`99339606`, which includes `#505` `core_parameters` and `#517`/`#593`/`#595` stability fixes). For `Flare v0.4.1`, use static [`jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202).

```bash
# Launch standalone TP4 (--revision gb202-tp4), TP2 (--revision gb202-tp2 --gpus 0,1 --max-concurrency 16), or TP1 (--revision gb202-tp1 --gpus 0 --max-concurrency 16)
flare run jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202 \
  --revision gb202-tp4 --filename model.safetensors \
  --gpus 0,1,2,3 --max-concurrency 32 \
  --mtp-draft-tokens 5 --scheduler-policy throughput \
  --host 127.0.0.1 --port 8000
```

```bash
# Unsteered CSF mode (default when core_parameters is omitted, or 0.0)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-Qwen3.8-Flash-Next-DUO","messages":[{"role":"user","content":"Explain GatedDeltaNet."}],"max_tokens":512}'

# Full WARMIND mode (steering_scale = 1.0; "qwen3.8-flash" is also accepted as model alias)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-Qwen3.8-Flash-Next-DUO","messages":[{"role":"user","content":"Explain GatedDeltaNet."}],"max_tokens":512,"core_parameters":{"steering_scale":1.0}}'
```

## Measured Performance (`Flare v0.4.4`, RTX PRO 6000 Blackwell `sm_120`, PCIe Relaxed Ordering Enabled)

- **Official `lil-bench 1.7.1` Standard Run (`TP4` DUO):** <https://docker.local-inference-lab.ai/bench/runs/SZr0pLhrh6uI>

| Deployment | GPUs | Max Concurrency | KV Cache Capacity | 64k Cold Prefill (`0.0` / `1.0`) | `C=1` / Peak Decode (`1.0`) |
|---|---|---|---|---|---|
| **`TP1`** | `1x RTX PRO 6000` | `16` | `1,409,024 tokens (20.5 GiB)` | `18.7k / 18.8k` | `267 / 1,466 tok/s` |
| **`TP2`** | `2x RTX PRO 6000` | `16` | `7,602,176 tokens (108.0 GiB)` | `19.9k / 20.0k` | `178 / 1,042 tok/s` |
| **`TP4`** | `4x RTX PRO 6000` | `32` | `9,961,472 tokens (281.7 GiB)` | `23.2k / 23.3k` | `383 / 2,183 tok/s` |

## Provenance, Credits & License

- **Source:** [`local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD) (`dc5bb8ab2`, derived from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), Apache-2.0) + `warmind-qwen38-v1.2-steering.safetensors` (`990,928` bytes, `SHA-256: ddda99179a3221379df7d60497348a84996f1b625877bd0b113066f29474d786`).
- **Toolchain:** Official [Flare `v0.4.4`](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.4.4) (`99339606`), `hyperflare-recipes` (`07e0d97` = `9dfa9e6` + [`qwen38-steering-sidecar-v044.patch`](qwen38-steering-sidecar-v044.patch) bundled in this repository), `flashinfer` (`4965423`). Exact export parameters and `jcartu` publisher public-key SHA-256 fingerprint (`52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`) in [`export.json`](export.json); file checksums in [`SHA256SUMS`](SHA256SUMS).
- **Credits:** Qwen Team (Alibaba Cloud); Luke Alonso (`NVIDIA/hyperflare-inference#505`, LiL NVFP4/CSF checkpoint), Festr (Martin Vit), Repne, Mark Yong, Dooner, NVIDIA, FlashInfer & b12x contributors, and the **Local Inference Lab (`LiL`)** Discord community (<https://discord.gg/localinferencelab>).
- **License:** Governed by the [Local Inference Lab License 1.0 (`LiL-1.0`)](LICENSE); upstream Qwen3.8-Flash-Next Apache-2.0 and runtime component notices in [`NOTICE`](NOTICE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and [`MODIFICATIONS.md`](MODIFICATIONS.md).
