---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - hyperflare
  - flare
  - mxfp4
  - warmind
  - rtx-pro-6000
  - sm120
---

# DeepSeek V4.1 Flash 1017 MXFP4 WARMIND DUO for HyperFlare

Flare package built from DeepSeek-AI’s MXFP4 checkpoint for two 96 GB RTX PRO 6000 Blackwell GPUs (GB202, TP2). WARMIND DUO enables per-request abliterated mode. Up to eight active requests share the GPU KV cache, with a limit of 1,048,576 tokens per request.

- DeepSeek-AI published the source checkpoint with MXFP4 routed experts and FP8 Engram tables. [Original checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- AzallazA’s [experimental TP2 FP4 recipe and export guide](https://github.com/AzallazA/RTX-PRO-6000-TP3-Inference-Recipes/tree/4c728fd0a2e1704afcf950f602e35e0effa1bb7e/DeepSeek-V4.1-Flash%20Hyperflare-tp2-nvfp4-experimental-20261204) provides the export and matching runtime.
- jcartu developed WARMIND and supplied the orth4c steering vectors. [WARMIND](https://github.com/jcartu/WARMIND/tree/9c5c571e5f76879862e2db0e2c830564ee318c9c) · [Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar/tree/1bf69d8f31e84ac08deaa6d15eb18a22137e305f)
- The package uses NVIDIA HyperFlare and draws on the recipe and kernel work from Local Inference Lab. [NVIDIA HyperFlare](https://github.com/NVIDIA/hyperflare-inference) · [HyperFlare recipes](https://github.com/local-inference-lab/hyperflare-recipes) · [FlashInfer/b12x](https://github.com/local-inference-lab/flashinfer)

## Package releases

| Release | Package | Recommended runtime |
| --- | --- | --- |
| [`20261206`](https://huggingface.co/sousekd/DeepSeek-V4.1-Flash-1017-MXFP4-WARMIND-DUO-HyperFlare-GB202-TP2/tree/20261206) | Signed GB202 TP2 core with WARMIND DUO | `ghcr.io/sousekd/hyperflare-ds41-mxfp4:20261206-68d58222` |

## Download

Allow about 470 GiB of disk space. Download the pinned snapshot to a local directory so Docker can mount the complete package. Run both blocks in the same shell.

```bash
core="$PWD/deepseek-flare-mxfp4-duo-20261206"
hf download \
  sousekd/DeepSeek-V4.1-Flash-1017-MXFP4-WARMIND-DUO-HyperFlare-GB202-TP2 \
  --revision 20261206 --local-dir "$core"
```

## Run

The Docker command assumes the two GB202 GPUs are visible to Docker. It keeps both Engram tables in RAM and sets a `64G` host prefix-cache budget.

```bash
image=ghcr.io/sousekd/hyperflare-ds41-mxfp4:20261206-68d58222@sha256:ebf0e42445b526fd4eeffbfca260c1999d7ef206b97809b54c040be41aba3f56

docker run --rm -it --init --gpus all --ulimit memlock=-1:-1 \
  --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=${core:?Download the snapshot first},target=/model,readonly" \
  -e FLARE_ENGRAM_PRIVATE_TABLES=1 -e FLARE_FAST_EXIT=1 \
  -e FLARE_CUDA_STACK_LIMIT=128 -e FLARE_ENGINE_HEADROOM_MIB=256 \
  -e FLARE_LAZY_SPEC_CACHE_SLOTS=8 -e FLARE_LAZY_SPEC_SLOT_CAP_MIB=12 \
  -e FLARE_SCHEDULER_PREFILL_MERGE_MIN_ROWS=512 \
  "$image" run /model \
  --offline --publisher-keys /model/publisher.json --host 0.0.0.0 \
  --served-model-name DeepSeek-V4.1-Flash --max-concurrency 8 \
  --embedding-table-storage ram --prefix-cache-memory 64G --prefix-cache-disk-limit 0 \
  --mtp-draft-tokens 5 --mtp-adaptive-verification \
  --mtp-max-verification-token-budget 32 --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy interactive --scheduler-ttft-order shortest \
  --scheduler-prefill-tail-merge true
```

At the trust prompt, compare the fingerprint below before accepting `sousekd`. For full verification of stored data, pass `--verify-weights`.

`67a70cc0418d2d7a56c7224428b6cac9786c85ab3f6157a88a734315751a02e1`

### WARMIND DUO

Both modes share a model endpoint. Steering defaults to `0.0`. Set `core_parameters.steering_scale` to `1.0` in a request to enable full WARMIND orth4c steering.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "Explain why CPUs have caches."}],
    "core_parameters": {"steering_scale": 1.0}
  }'
```

### Unattended runs

To start without the trust prompt, verify the signing key, remove `-it`, and pass the two flags below. Flare still verifies the signatures.

```text
--dangerously-approve-key 67a70cc0418d2d7a56c7224428b6cac9786c85ab3f6157a88a734315751a02e1
--dangerously-accept-publisher sousekd
```

Mount a writable directory at `/state` and use `--trust-store /state/trust.toml` to persist trust decisions across container launches.

[Benchmarks](BENCHMARKS.md) · [Build notes](BUILD.md) · [Model license](https://huggingface.co/sousekd/DeepSeek-V4.1-Flash-1017-MXFP4-WARMIND-DUO-HyperFlare-GB202-TP2/blob/20261206/LICENSE) · [Third-party notices](https://huggingface.co/sousekd/DeepSeek-V4.1-Flash-1017-MXFP4-WARMIND-DUO-HyperFlare-GB202-TP2/blob/20261206/NOTICE)
