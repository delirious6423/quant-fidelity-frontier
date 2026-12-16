---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
tags:
- transformers
- selenite
- georefine
- clear
- lossless-compression
- bit-exact
- bf16
- bctx
- ppcx
- multimodal
- custom-format
- linux
- cuda
- qwen3_5
- text-generation
- conversational
- reasoning
- coding
- agentic
- qwen3
- qwen3.8
- qwen3.8-27b
- lossless
- bfloat16
- quantized
- vision
- vllm
- mlx
- llama-cpp
library_name: transformers
language:
- en
- zh
- multilingual
base_model_relation: quantized
---

# Selenite-Qwen3.8-27B-Clear

`Selenite-Qwen3.8-27B-Clear` (formerly `Qwen3.8-27B-GeoRefine-Context`) is the **Clear-tier bit-exact lossless** checkpoint in the Selenite series, derived from `Qwen/Qwen3.8-27B` (revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, `27,781,427,952` parameters) using GeoRefine Context codec v2 from Tsotchke Corporation. The complete parent-reference to compressed-package storage ratio is **1.530696x**, reducing total checkpoint storage from `55,586,113,293 bytes` (`55.586 GB`) to `36,314,261,945 bytes` (`36.314 GB`) with zero weight quantization, zero pruning, and zero ablation.

**Release scope: Linux x86-64/CUDA. Windows and macOS Metal are unqualified.** Results below cover the named artifacts and configurations; they are not a universal serving or cross-platform certificate.

## Codec and Storage Architecture

`Selenite-Qwen3.8-27B-Clear` stores the full multimodal checkpoint in the reversible `bitexact-predictive-context-package-v1` format, combining `BCTX` weight frames with reference-conditioned `PPCX` predictive frames. Every component of the upstream checkpoint is retained verbatim and restored bit-for-bit identically (`18` safetensors shards and `13` checkpoint assets), including all language weights, vision-tower weights, multi-token prediction (MTP) weights, configuration files, and tokenizer assets.

Because weights are stored in compressed `BCTX`/`PPCX` frames rather than dense safetensors, ordinary `transformers.from_pretrained` cannot load these codec files directly. Restore the bit-exact BF16 checkpoint with the bundled decoder or serve the package directly with the matched Linux CUDA runtime below. Preserve the upstream Apache-2.0 license and notices.

## Measured Linux CUDA Results

The installed runtime is `georefine-context-fast-runtime==0.1.1+cu129`, source `6e24ede1489fa1061c9a435cbc66d5987f1762b7` ([source in Tsotchke-Corporation/GeoRefine](https://github.com/Tsotchke-Corporation/GeoRefine/tree/main/context-runtime)). The measured entry point is **`glc_serve.context_batch_server`**, using TBE21-v2 CUDA kernels on an NVIDIA RTX PRO 6000 Blackwell 96GB GPU.

| Measurement | Result | Scope |
|---|---:|---|
| Complete parent reference / package | `55,586,113,293 / 36,314,261,945 bytes`; **1.530696x** | Complete frozen inventories, including metadata |
| Parent tensor payload / package | `55,562,855,904 / 36,314,261,945 bytes`; **1.530056x** | Tensor-payload numerator; same complete package denominator |
| Original checkpoint restoration | `18` shards and `13` assets matched | Lossless stored-weight restoration |
| Linux installed batch-runtime decode vs BF16, 64 users | **1.2106x**; `14.6145` vs `12.0724` tokens/s | Mean per-request token-generation rate |
| Linux installed batch-runtime decode vs BF16, 128 users | **1.4197x**; `8.7160` vs `6.1393` tokens/s | Mean per-request token-generation rate |
| Linux installed batch-runtime end-to-end throughput vs BF16, 64 users | **1.2333x**; `787.1734` vs `638.2456` aggregate tokens/s | Complete measured client window |
| Linux installed batch-runtime end-to-end throughput vs BF16, 128 users | **1.3412x**; `855.4938` vs `637.8640` aggregate tokens/s | Complete measured client window |
| Same-runtime exactness | **768 comparisons identical** | Registered token/logit comparisons in the Blackwell frame |
| Candidate TTFT p99 | `2.4738 s` at 64 users; `5.7606 s` at 128 users | Same Blackwell frame |
| Candidate whole-process GPU peak | `93,306,486,784 bytes` | Includes the serving process and its allocations |
| Candidate host RSS peak | `67,127,918,592 bytes` | Same Blackwell frame |
| Blackwell TBE21 CUDA component | `462` matrix cases plus one complete BF16-domain decode; zero mismatches | Separate device-bound component result |

These are actual Linux measurements, replacing the older card's blanket "Not proven" entries for the old reference adapter. They do not qualify every entry point named "fast" in the source tree.

The Blackwell test used 48 vCPU, 180 GiB nominal host RAM, a 1,024-token context limit, and 64 output tokens. Measured prompts averaged about 68 tokens. Each concurrency cell included three sequential requests per worker after excluded warmup: 192 requests at 64 users and 384 at 128. The reported ratios use the complete cell-wide statistics, not minima from independently synchronized trials. Decode rate is `(output_tokens - 1) / (last_token_time - first_token_time)`; end-to-end throughput uses all output tokens divided by the full client window.

The candidate used natural MTP (`spec_k=1`, KV-only confirmation); the dense BF16 reference used `spec_k=0`. These speedups cover the combined codec, runtime, batching, and MTP serving path. They are not isolated codec-only speedups or an independent Hugging Face parent-runtime comparison. Whole-process GPU memory is not the stored-weight compression ratio.

### A100 40GB Resident-Worker Evidence

A separate full-model Linux run on one visible A100-SXM4-40GB recorded **512/512 identical comparison rows over eight requests**, `15.7556` aggregate tokens/s, `17.9645` mean per-request decode tokens/s, and `0.6212 s` TTFT p99. Its GPU process peak was `40,133,197,824 bytes`. The test used a two-GPU VM for its 170 GiB host RAM, with one GPU visible to the worker; this is not a two-GPU inference result or a claim about single-GPU VM billing.

External startup was `906.861 s` / `908.570 s` for the two stages. This exceeded the original 600-second cold-start criterion and was separately accepted for a resident worker. Requests reuse a loaded process; restart or eviction repeats startup. The separate compiler-observer profile failed process classification and remains recorded as failed. These functional measurements do not certify that observer/lifecycle profile.

## Cryptographic Verification and Pinned Artifacts

| Artifact | SHA-256 |
|---|---|
| Package `package/manifest.json` | `bbac23fdeba3020f8951d7a0a005016985c40add08979f37a85df2f22ccbacee` |
| Linux CUDA wheel | `e64de51241c387efbdbc63f7185985b6106e5310350eb9540415dc3a6339e752` |
| Installed runtime source manifest | `49c8e64604bb6209fde937914943b95e87f2eeed1e6c76b9d5da21d7009d50ff` |
| Runtime source archive | `d45ef9f97ce7366b7c9586021f44422be8441ad6640169ded5d21f95d8e9dce4` |
| Measured tuning configuration | `1c5375c91f6fc084a5263f7da9177faafbb17fd4bf2281fc520bca1f74ef8024` |
| Retained Blackwell raw archive | `6373de64a53e4b67f8d324f9c86133c4a2b9fa917fc7601c8c802b7078fefa4c` |

The wheel was reproduced twice with the same checksum; all 234 runtime manifest entries were checked. See [measured results and receipt hashes](qualification/linux-cuda-v2/summary.json), [benchmark configuration](qualification/linux-cuda-v2/benchmark-config.json), and [release checksums](release-linux-v2.json). The original broader four-platform release matrix remains unqualified and is not represented as passed by this Linux-only release.

## Download, Verify, and Restore

```sh
hf download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear \
  --revision v2-linux-20261101 --include 'package/*' 'runtime/linux-cuda-v2/*' \
  --local-dir ./selenite-qwen38-27b-clear
python -c 'import hashlib,pathlib; p=pathlib.Path("selenite-qwen38-27b-clear/package/manifest.json"); assert hashlib.sha256(p.read_bytes()).hexdigest()=="bbac23fdeba3020f8951d7a0a005016985c40add08979f37a85df2f22ccbacee"'
python ./selenite-qwen38-27b-clear/package/decoder/predictor_package.py verify ./selenite-qwen38-27b-clear/package
python ./selenite-qwen38-27b-clear/package/decoder/predictor_package.py restore \
  ./selenite-qwen38-27b-clear/package ./qwen38-restored-bf16
```

Use Python 3.10 or newer, NumPy, and a C++17 compiler for package tools. Allow disk space for the compressed package (`36.3 GB`), the restored BF16 checkpoint (`55.6 GB`), and working files. Keep caches outside `package/`.

## Install the Measured Linux CUDA Runtime

Use a fresh environment. The measured profile uses Python 3.10, PyTorch `2.9.1+cu129`, TorchVision `0.24.1+cu129`, Transformers `5.5.0`, and a CUDA 12.9 toolkit with `nvcc`, C++17 compiler, and Python development headers.

```sh
python3.10 -m venv .venv-georefine
. .venv-georefine/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu129 \
  ./selenite-qwen38-27b-clear/runtime/linux-cuda-v2/georefine_context_fast_runtime-0.1.1+cu129-py3-none-any.whl
```

For the Blackwell 96GB / large-host-RAM configuration, inspect the launcher plan first:

```sh
python ./selenite-qwen38-27b-clear/runtime/linux-cuda-v2/serve_blackwell.py \
  --package ./selenite-qwen38-27b-clear/package --parent ./qwen38-restored-bf16 \
  --build-root "$PWD/.scratch/georefine-context-build"
```

Add `--execute` to launch on the matching Linux CUDA environment. This launcher delegates to `glc_serve.context_batch_server`; it is not the older serial reference adapter. The A100 resident-worker measurements use a different bounded profile and are not covered by this Blackwell launcher. Loading includes Context-to-TBE21 preparation; prepared native code caches were used for the startup measurements. No Windows, Metal, universal hardware-speed, isolated codec-only speed, or independent HF-runtime parity claim is made here.

## Selenite Release Tiers

Tsotchke Corporation organizes compressed releases under the naming convention `Selenite-{Parent}-{Tier}`.

- `Clear`: Bit-exact lossless restoration of the parent model via GeoRefine Context codec v2 (`BCTX`/`PPCX`), achieving `1.53x+` compression with zero quantization (this release; see also [Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear)).
- `Facet`: `63 of 63` FP32 SAE-certified and formally witnessed `.glcu` (`BW16`) compression ([Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet), `20.944 GB`, `2.6124x` smaller).
- `Focal`: Compact, surgically weakpoint-repaired, and constitutionally aligned checkpoint targeting local and edge hardware.
- `Prism`: Native non-Euclidean mixed-curvature `qLLM` architecture.

The earlier TBE1.x bit-exact release remains preserved under its original repository name [Qwen3.8-27B-GeoRefine-TBE](https://huggingface.co/Tsotchke-Corporation/Qwen3.8-27B-GeoRefine-TBE).

## License

This checkpoint is released under the Apache 2.0 license, inherited from `Qwen/Qwen3.8-27B`.

---

## Explore the Full Selenite Lossless Series by Tsotchke Corporation

- **[Selenite-Qwen4-35B-A3B Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen4-35b-a3b-6b21835578928de6f579d9d7)** — 100% bit-exact BF16 Clear & Heretic Abliterated (`0/100` refusals, `KL = 0.1727`, all `31` MTP heads preserved, fits 1× 96 GB GPU)
- **[Selenite-Qwen3.8-27B Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-6b2183548286e6dede91dad6)** — Bit-Exact Clear + SAE-Certified Lossless Facet (`BW16-Pack6`, `48+ tok/s` on 1× 24 GB GPU w/ `MTP=3`)
- **[Selenite Clear — Bit-Exact Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-clear-bit-exact-lossless-6b218353034ac9b7321ed056)** · **[Selenite Facet — Certified Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-facet-certified-lossless-6b2183537564a803f36f1af0)**
