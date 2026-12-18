---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
license: mit
pipeline_tag: text-generation
tags: [radiance, quantized, amd, rocm, rdna4, gfx1201, moe, iq2-xxs]
---

# DeepSeek-V4.1-Flash-1017 — IQ2_XXS for Radiance

A text-only conversion of the official mixture-of-experts checkpoint for AMD RDNA4. No abliteration or other behavior edits were applied. Quantization can change outputs. Source: [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).

**Model:** `deepseek41-iq2xxs.rad` (250.42 GiB) · **Configured context:** 1,048,576 tokens · **Runtime:** [Radiance](https://codeberg.org/StillDeadcode/radiance), not llama.cpp.

## Quantization

`rad-convert` (Radiance 2.4.1) converted the official FP8 trunk and MXFP4 experts using a [release-specific importance matrix](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF). Gate and up statistics were merged and the layer entries broadcast to per-expert names. The quant name describes the routed experts, not the entire file.

| Component | Encoding |
|---|---|
| Routed experts | Uniform IQ2_XXS for gate/up and down across all 40 layers. |
| Attention and shared experts | Mixed Q6_K, Q5_K and Q8_0; selected small tensors kept floating point |
| Token embeddings and output head | Q6_K |
| Engram | IQ4_NL; hash tables derived from the matching tokenizer and configuration |
| Vision and DSpark | Omitted; speculative decoding disabled |

A minimal chat template is embedded. No separate Jinja file is required. The example leaves reasoning to the embedded template and runtime. The template does not implement a thinking toggle or tool calls. Historical benchmarks requested direct answers.

## Tested runtime

- Image: `docker.io/stilldeadcode/radiance:2.6.0`
- Local image manifest digest: `sha256:faa9d6fdc7cccf7dd180270893461c48e81061db1df3e2df60a49045daaf8f6a`
- Upstream release source: [v2.6.0 · `63965a4e2c146b131a54d2e28e8e4b3ab8fabc86`](https://codeberg.org/StillDeadcode/radiance/commit/63965a4e2c146b131a54d2e28e8e4b3ab8fabc86) (release tag, not an independent build attestation).

## Download and verify

Start in an empty directory and use the same Bash session throughout. You need `uv`, Podman, AMD GPU driver access via `/dev/kfd` and `/dev/dri`, and at least 251 GiB for the model, plus cache and runtime space.

```bash
set -euo pipefail
ROOT="$PWD"
export HF_HOME="$ROOT/hf-cache" UV_TOOL_DIR="$ROOT/.uv/tools" UV_CACHE_DIR="$ROOT/.uv/cache"
mkdir -p models disk-tier logs
uvx hf download wimmmm/deepseek-v4.1-flash-iq2xxs-radiance --local-dir "$ROOT/models"
cd "$ROOT/models"
rad='deepseek41-iq2xxs.rad'
echo '0397ac16fa7d321411cc80b2e29e6e89af649939d84a1014e4f041f4866c9974  deepseek41-iq2xxs.rad' | sha256sum -c -
```

## Run with Podman

The example uses four GPUs and binds to localhost without authentication. It reproduces our trusted-host setup: `--privileged` relaxes container isolation and was needed for bind mounts on our host. Use only with trusted images. The Podman service must allow sufficient locked memory for the host pool.

```bash
cd "$ROOT"
cat > radiance.yaml <<'YAML'
server:
  host: 127.0.0.1
  port: 8000
memory:
  gpu-headroom-mib: 0
  disk-tier: /disk-tier
scheduler:
  load-timeout: 3600s
models:
  deepseek-v4.1-flash-iq2xxs:
    model: /models/deepseek41-iq2xxs.rad
    tp: 4
    tp-wire: exact
    max-model-len: 1048576
    max-num-seqs: 4
    max-num-batched-tokens: 4096
    kv-cache-dtype: fp8
    placement: expert_tiered
    host-pool-mib: 200000
    weights-disk-tier: true
    ngram-placement: disk
    num-speculative-tokens: 0
    spec-ngram: 0
    prefix-cache-mib: 4096
YAML

image='docker.io/stilldeadcode/radiance:2.6.0'
model='deepseek-v4.1-flash-iq2xxs'
base='http://127.0.0.1:8000'
name="radiance-$model"
podman run -d --name "$name" --privileged --network host --init \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined --ulimit memlock=-1 \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(stat -c %g /dev/kfd)" \
  -v "$ROOT/models:/models:ro" \
  -v "$ROOT/disk-tier:/disk-tier" \
  -v "$ROOT/logs:/logs" \
  -v "$ROOT/radiance.yaml:/etc/radiance/radiance.yaml:ro" \
  "$image" --config /etc/radiance/radiance.yaml
```

Follow startup with `podman logs -f "$name"`. Once the model is resident, test the API:

```bash
curl -fsS "$base/health"
curl -fsS "$base/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 + 25? Answer with just the number.\"}],\"temperature\":0,\"max_tokens\":64}"
```

Expected answer: `42`. Stop and remove the server with `podman rm -f "$name"`.

## Verification and performance

Measured 2026-12-08 on **4 × Radeon AI PRO R9700** (gfx1201, 32 GiB each), 251 GiB RAM, 96 CPU cores. TP4, FP8 KV cache, 200,000 MiB host pool, up to 4 active sequences. Eight concurrent requests therefore include queueing.

**Smoke tests:** 8/8 passed on upstream 2.6.0. The fork run flagged repeated text on the divisibility probe. The suite checks expected answer fragments and flags empty or repetitive output. Passing is not a general quality score.

**Long context:** The context setting above is a capacity limit, not a verified retrieval length.

### Decode throughput

Single recorded run per image, greedy generation, up to 128 output tokens per request. Aggregate throughput is total generated tokens divided by elapsed wall time, including request overhead. Early stops affect comparisons.

| Runtime | Requests | Output tokens | Aggregate tok/s | Per stream tok/s |
|---|---:|---:|---:|---:|
| 2.6.0 | 1 | 128 | 54.6 | 54.6 |
| 2.6.0 | 4 | 140 | 65.6 | 16.4 |
| 2.6.0 | 8 | 280 | 96.9 | 12.1 |
| baKon | 1 | 128 | 52.9 | 52.9 |
| baKon | 4 | 512 | 142.7 | 35.7 |
| baKon | 8 | 280 | 95.0 | 11.9 |

Comparison build: [Quay image tags](https://quay.io/repository/wvdschel/radiance?tab=tags) · `quay.io/wvdschel/radiance:bakon-ds41-novl-b8542e34455d`

The historical `ds41-novl` build was based on [baKon’s deepseek41-wip branch](https://codeberg.org/bakon/radiance/src/branch/deepseek41-wip) at `4d355640434e41a95925b91c07e3f23145c0ae14`. Local build commit `b8542e34455dd1dd1333d278a8b33e1867b61882` disabled the vision router correction (`rc.vl = 0`). The local patch branch has no verified public URL.

### Prompt timing on the primary runtime

These historical runs buffered streaming events before measuring first-token time. The values below are **full request times**, not TTFT or uncached prefill rates. Prefix caching was enabled; prompts shared repeated text.

| Prompt tokens | Output tokens | Wall time (s) |
|---:|---:|---:|
| 8,179 | 9 | 3.54 |
| 32,748 | 13 | 11.71 |
