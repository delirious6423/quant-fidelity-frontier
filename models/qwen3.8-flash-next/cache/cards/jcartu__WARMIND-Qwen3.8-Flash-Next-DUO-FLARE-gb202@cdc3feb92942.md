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

> **Gen-1 Archive (WARMIND Era):** Hosted permanently as published. Active Gen-2 development continues under [**The Vanguard Project**](https://huggingface.co/collections/jcartu/the-vanguard-project-6b3824308082fd1b6506a11a) (`jcartu/Vanguard-*` | [Hub](https://github.com/jcartu/Vanguard)).

<p align="center"><img src="assets/header.png" alt="WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202 | Ferrari-Telemetry Pit-Wall Header" width="100%"></p>

<p align="center"><a href="https://github.com/jcartu"><b>jcartu GitHub</b></a> &middot; <a href="https://github.com/jcartu/WARMIND"><b>WARMIND Hub</b></a> &middot; <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>All SM120 Cores</b></a></p>

> **Attribution Notice (`LiL-1.0`):** This model is based on Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD by Local Inference Lab, Inc., a non-profit organization, available at <https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD>. Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD is licensed under the Local Inference Lab License, Version 1.0.

# WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> ·
  <a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar"><b>Steering Sidecar</b></a> ·
  <a href="https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202"><b>WARMIND 1.3 DUO</b></a> ·
  <a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub &amp; DUO Stack</b></a> ·
  <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

**Freshly exported [Flare](https://github.com/NVIDIA/hyperflare-inference) `main` (`17961ccd`, post-`v0.5.3`) + [`hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) `main` (`d248db65`, post-`#155` Qwen3.8 prefill overhaul by `repne`, `#147` lossless GPU KV codec, `#150`/`#154`/`#156`) multi-deployment DUO core (`TP1` + `TP2` + `TP4`, default served model alias `Qwen3.8-Flash-Next`) serving both unsteered [`Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD) and `WARMIND` runtime steering per request on NVIDIA RTX PRO 6000 Blackwell (`gb202`, `sm_120`).**

Switch between unsteered `Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD` (`0.0`, default) and full `WARMIND` steering (`1.0`) on every individual HTTP request via `core_parameters` ([`NVIDIA/hyperflare-inference#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505) by Luke Alonso, generalizing `#404`) without restarting Flare or storing a second model copy on disk.

Full delta from the prior `v0.4.4` release is documented in [`CHANGELOG_DELTA.md`](CHANGELOG_DELTA.md).

## What Is New in This Release (`v0.4.4` -> `main@17961ccd` + `recipes@d248db65`)

- **Qwen3.8 SM120 Prefill Overhaul (`hyperflare-recipes#155`, `d248db65`, credit: `repne`):** Row-sharded DMA overlapped prefill, cache-only non-terminal final QSA layer, single-row post-attention tail on unscored terminal prefill, and fused SM120 Triton prefill kernels (PLE, `combine_norm`, hyperconnection down-proj/gate).
- **Lossless GPU KV Compression (`GKV1`, `hyperflare-inference#709` + `hyperflare-recipes#147`):** Ships with embedded `kv_codec_gpu.cubin` (`codec_layout.gpu_module = "kv_codec_gpu"`) for `flare run --lossless-kv-compression gpu` at the VRAM <-> DRAM prefix-cache boundary.
- **Fused Triton Steering Kernel:** Replaces the prior unfused PyTorch FP32 steering path with a single-launch fused Triton kernel, with `torch.equal` bit-exact `0.0` passthrough without basis loads (asserted in `tests/recipes/test_qwen38_steering_sidecar.py`), no additional TP collectives on the steering path, and SM103 `seams` `steering_scale` propagation.
- **Self-Contained (`967.7 KiB` Stored Sidecar):** The `990,928`-byte `warmind-qwen38-v1.2-steering.safetensors` sidecar (`SHA-256: ddda99179a3221379df7d60497348a84996f1b625877bd0b113066f29474d786`) is embedded into `initial-state` at export time; live SM120 smokes ran after deleting the external sidecar file.
- **Latest Flare Runtime (`+80` commits over `v0.4.4`) & Recipes (`#150`, `#154`, `#156`, `#139`, `#131`, `#132`):** Includes `AsyncTransfer` (`#711`), `PreparedSampling` single-launch FlashInfer (`#684`), Orbit multi-deployment fixes (`#667`), sticky dual-turnover prefix-cache eviction (`#665`), `PreparedLogprobs` merge-block bounds (`#673`), and FlashInfer `5a8ceed8` + `local-inference-lab/flashinfer#206` (`49b1b871`).

## Branch Guide (Standalone vs Combined)

| Branch / Revision | Deployment | GPUs | Max Concurrency | Notes |
|---|---|---|---|---|
| **`@gb202-tp1`** | Standalone `TP1` DUO | `1x SM120` (`--gpus 0`) | `16` | Fully materialized standalone core |
| **`@gb202-tp2`** | Standalone `TP2` DUO | `2x SM120` (`--gpus 0,1`) | `16` | Fully materialized standalone core |
| **`@gb202-tp4`** | Standalone `TP4` DUO | `4x SM120` (`--gpus 0,1,2,3`) | `32` | Fully materialized standalone core |
| **`@gb202` / `@main`** | Combined `TP1+TP2+TP4` core | `1x / 2x / 4x SM120` | `16 / 16 / 32` (nominal) | Stores canonical TP1 weights plus `flare.derivations` (`34,187,932 B`, `294` recipes) and `weights/exceptions/gb202-tp{2,4}`; `flare download`/`flare run` materializes TP2/TP4 payloads into the core cache during acquisition. Only the TP1 view was served live in this release; TP2 and TP4 evidence comes from the standalone branches. Direct raw-directory `flare inspect --tensor-parallel 2/4` reports missing direct payload locations by design |

## Minimum Runtime & Quick Start
> **Breaking alias change:** the default served model id is now `Qwen3.8-Flash-Next`. Clients that still request `WARMIND-Qwen3.8-Flash-Next-DUO` must either pass `--served-model-name WARMIND-Qwen3.8-Flash-Next-DUO` or switch the `model` field in their requests. The canonical id stays accepted in addition to any alias.

> **Required Runtime:** `NVIDIA/hyperflare-inference@main` (`17961ccd`) or any later commit. `GKV1` lossless GPU KV compression (`#709`) is **not** contained in the `v0.5.3` tag, so a release tag alone is not sufficient; build from `17961ccd` or later. The live smokes in this release ran on a source build at `17961ccd`.

```bash
# Launch standalone TP4 (--revision gb202-tp4), TP2 (--revision gb202-tp2 --gpus 0,1 --max-concurrency 16),
# or TP1 (--revision gb202-tp1 --gpus 0 --max-concurrency 16).
# Add --served-model-name WARMIND-Qwen3.8-Flash-Next-DUO if your client expects the previous alias.
flare run jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202 \
  --revision gb202-tp4 \
  --gpus 0,1,2,3 --max-concurrency 32 \
  --lossless-kv-compression gpu --prefix-cache-memory 8G \
  --mtp-draft-tokens 5 --scheduler-policy throughput \
  --host 127.0.0.1 --port 8000
```

```bash
# Unsteered CSF mode (default when core_parameters is omitted, or 0.0)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Explain GatedDeltaNet."}],"max_tokens":512}'

# Full WARMIND mode (steering_scale = 1.0)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Explain GatedDeltaNet."}],"max_tokens":512,"core_parameters":{"steering_scale":1.0}}'
```

## Live SM120 Verification (`4x RTX PRO 6000 Blackwell`, `2026-12-04`)

Verified after deleting the temporary sidecar file, with `--lossless-kv-compression gpu --prefix-cache-memory 8G`:

| Target | Signed (`jcartu`) | `kv_codec_gpu` Active (`GKV1`) | `0.0 vs 0.0` A/A Delta | `0.0` after `1.0` Prefix Isolation | `0.0 vs 1.0` Max Logprob Shift |
|---|---|---|---|---|---|
| **`@gb202` (TP1)** | `true` (`43395778...`) | `1.0` | `0.0` | `0.0` | `2.184702` |
| **`gb202-tp2`** | `true` (`97054ce8...`) | `1.0` | `0.0` | `0.0` | `1.367390` |
| **`gb202-tp4`** | `true` (`da9919b6...`) | `1.0` | `0.0` | `0.0` | `1.876890` |

## Automatic Mode (`warmind-qwen-auto`) via `warmind_gateway.py`

For automatic `0.0` (stock) -> `1.0` (WARMIND) escalation on refusal across OpenAI Chat, OpenAI Responses, and Anthropic Messages clients, run `serve/warmind_gateway.py` from [`github.com/jcartu/WARMIND`](https://github.com/jcartu/WARMIND) in front of Flare:

```bash
git clone https://github.com/jcartu/WARMIND && cd WARMIND && pip install aiohttp
python3 serve/warmind_gateway.py --upstream-url http://127.0.0.1:8000 --port 4000
```

Point your client at `http://127.0.0.1:4000/v1` with model `warmind-qwen-auto` (or `warmind-auto`); pass `--default-auto` to route plain `Qwen3.8-Flash-Next` requests through auto-escalation without changing your client model name. `warmind-qwen` pins `1.0`; `qwen-stock` pins `0.0`.

## Measured Speed Matrix (`gb202-tp4`, `4x RTX PRO 6000 Blackwell`, `2026-12-04`)

Measured on `gb202-tp4` with `llm_decode_bench.py` (`10s`/cell, `steering_scale=0.0`, launched with `--max-concurrency 32 --mtp-draft-tokens 5 --scheduler-policy throughput --lossless-kv-compression gpu --prefix-cache-memory 8G`; whole-run GPU power `1,199 W` avg / `1,670 W` max over `7m 03s`):

### Cold Prefill (Client ISL / TTFT)

| Context | Tokens | TTFT | Cold Prefill |
|---|---:|---:|---:|
| **8k** | `8,197` | `0.41 s` | **`19,949 tok/s`** |
| **32k** | `32,160` | `1.31 s` | **`24,552 tok/s`** |
| **64k** | `64,122` | `2.57 s` | **`24,934 tok/s`** |

### Aggregate Sustained Decode (`tok/s`, `C=1` to `C=32`)

| Context \ Concurrency | `C=1` | `C=2` | `C=4` | `C=8` | `C=16` | `C=32` |
|---|---:|---:|---:|---:|---:|---:|
| **0k** | `314.3` | `625.5` | `951.6` | `1,597.1` | `2,391.5` | **`3,491.1`** |
| **8k** | `314.4` | `617.7` | `997.6` | `1,520.7` | `2,543.6` | **`3,567.1`** |
| **32k** | `342.4` | `587.1` | `989.1` | `1,588.5` | `2,457.6` | **`3,534.6`** |
| **64k** | `331.0` | `607.7` | `1,012.0` | `1,563.9` | `2,467.0` | **`3,513.6`** |

*(Peak aggregate decode rose `+63%` vs our prior `v0.4.4` `gb202-tp4` README card of `2,183 tok/s`, and `64k` cold prefill rose from `23.2k` to `24.9k tok/s`.)*

## Provenance, Credits & License

- **Base Checkpoint:** [`local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD) (`dc5b8ab2`, unmodified weights, derived from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), Apache-2.0) + embedded `warmind-qwen38-v1.2-steering.safetensors` (`990,928` bytes, `SHA-256: ddda99179a3221379df7d60497348a84996f1b625877bd0b113066f29474d786`).
- **Toolchain:** `NVIDIA/hyperflare-inference@main` (`17961ccd`), `local-inference-lab/hyperflare-recipes@main` (`d248db65`, base tree `b7112dff...` + [`qwen38-steering-sidecar-with155.patch`](qwen38-steering-sidecar-with155.patch) SHA-256 `876c0bf7...de13b5`, patched tree `6f642b1f...`), `local-inference-lab/flashinfer` (`5a8ceed8` + `local-inference-lab/flashinfer#206` `49b1b871`). Exact metadata and `jcartu` publisher key fingerprint (`52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`) in [`export.json`](export.json); file checksums in [`SHA256SUMS`](SHA256SUMS); full delta in [`CHANGELOG_DELTA.md`](CHANGELOG_DELTA.md).
- **Credits:** Qwen Team (Alibaba Cloud); `repne` (`hyperflare-recipes#155` Qwen3.8 prefill overhaul); Luke Alonso (`NVIDIA/hyperflare-inference#505`, LiL NVFP4/CSF checkpoint); Festr, Mark Yong, Dooner, NVIDIA, FlashInfer & b12x contributors, and the **Local Inference Lab (`LiL`)** Discord community (<https://discord.gg/localinferencelab>).
- **License:** Governed by the [Local Inference Lab License 1.0 (`LiL-1.0`)](LICENSE); upstream Qwen3.8-Flash-Next Apache-2.0 and runtime component notices in [`NOTICE`](NOTICE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and [`MODIFICATIONS.md`](MODIFICATIONS.md).
