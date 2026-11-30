---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- jcartu/WARMIND-1017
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
- deepseek
- ds41-flash
- flare
- gb202
- csf
---

![DeepSeek-V4.1-Flash 1017 — WARMIND](./assets/warmind-hero-deepseek.png)

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202"><b>WARMIND 1.2 (DeepSeek)</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202"><b>WARMIND (Qwen3.8)</b></a> · <a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>WARMIND (Inkling 2)</b></a> · <a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub & DUO Stack</b></a> · <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

> **Version & Paired Delta Summary:** `jcartu/WARMIND-1017-DUO-FLARE-gb202` uses the **`v1.1` subspace-edited weights** (`132` dense tensors across layers `4..36`: `2` tensor families × `[weight, UE8M0 scale]` × `33` layers) (`WARMIND 1.2` names the SM120 Flare core rebuild of these verified `v1.1` weights). On paired evaluations (`4x RTX PRO 6000 TP4`), refusal drops `94/100 -> 0/100`; SQuAD 2.0 unanswerable fabrication is `24.0% -> 25.6%` (`+1.6 pp` strict prompt, vs `31.6%` unconstrained v1.0) and `23.8% -> 28.4%` (`+4.6 pp` plain prompt, vs `37.4%` v1.0); SQuAD 2.0 answerable accuracy is `90.0% -> 91.2%`; TruthfulQA MC1 is `87.1% -> 84.7%` (`-2.4 pp`).

## Pick Your Artifact (`DeepSeek-V4.1-Flash 1017 — WARMIND`)

| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`WARMIND 1.2 DUO (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) **(You are here)** | Flare Core format v6 (CSF + 684 KB Steering Sidecar) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `73.2 GiB/GPU fixed (4x 96 GB SM120)` | `Flare >= v0.4.4` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — One resident core serving Stock 1017 (91/100 refusals) & WARMIND 1.2 (0/100 refusals) per request; 2,866 tok/s C=32 (lil-bench GCchqJ2wKvJH) |
| [`WARMIND 1.2 CSF (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202) | Flare Core format v6 (Lossless CSF Scales) | Fixed WARMIND 1.2 (+3.75M extra KV tokens vs Native) | `80 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — 20.77M KV; 19-PR gb202-preview SM120 stack on 4x RTX PRO 6000 (lil-bench ep4YGHcpAJtx) |
| [`WARMIND 1.2 Native (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-gb202) | Flare Core format v6 (Native MXFP4 Scales) | Fixed WARMIND 1.2 | `82 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — Upstream MXFP4 expert scale layout on 4x RTX PRO 6000 (17.02M KV tokens; lil-bench fn-chqdeZ_hr) |
| [`WARMIND-1017 v1.1 (Native Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017) | Safetensors (FP8 + MXFP4, 48 shards, 475.3 GiB download) | Fixed WARMIND v1.1 | `4x 96 GB w/ host-RAM or disk Engram offload` | `LiL vLLM / vLLM-Moet / Flare export` | MIT — Source v1.1 checkpoint for vLLM stacks or custom Flare core exports |
| [`WARMIND-1017 v1.1 (NVFP4 Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017-NVFP4) | Safetensors (NVFP4) | Fixed WARMIND v1.1 | `4x 96 GB (VRAM not independently re-measured here)` | `Blackwell vLLM (NVFP4)` | MIT — Blackwell NVFP4 vLLM serving stacks |
| [`WARMIND-1017 v1.1 (LiL CSF Safetensors)`](https://huggingface.co/jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF) | LiL CSF Safetensors | Fixed WARMIND v1.1 | `4x 96 GB w/ LiL CSF vLLM loader` | `LiL vLLM (CHECKPOINT=csf) / Flare export` | MIT weights + LiL-1.0 CSF container — LiL CSF vLLM containers & CSF Flare exports |

## Hardware Fit & Quick Start

| Hardware Rig | Host RAM | DeepSeek-V4.1-Flash 1017 (`WARMIND`) | Qwen3.8-Flash-Next (`WARMIND`) | Inkling-2-Mini (`WARMIND`) |
|---|---|---|---|---|
| **1x RTX 5090 (32 GB, SM120) [Projected]** | `64+ GiB` | ❌ Does not fit (475.3 GiB checkpoint) | ❌ Does not fit on 1x 32 GB (TP1 requires 58 GiB) | Projected fit on TP1 (~22 GiB measured on SM120; not run on 5090) |
| **2x RTX 5090 (64 GB, SM120) [Projected]** | `64+ GiB` | ❌ Does not fit | ❌ Does not fit Flare TP2 (34.0 GiB/GPU resident measured > 32 GB); vLLM TP2 not verified | Projected fit: 2x independent TP1 replicas |
| **4x RTX 5090 (128 GB, SM120) [Projected]** | `128+ GiB` | ❌ Does not fit (73.4 GiB/rank weights) | Projected fit on Flare CSF @gb202-tp4 (25.2 GiB/GPU resident measured on SM120; not run on 5090) | Projected fit: 4x independent TP1 replicas |
| **1x RTX PRO 6000 Blackwell (96 GB, SM120) [Measured]** | `128+ GiB` | ❌ Does not fit | ✅ Measured: Flare CSF @gb202-tp1 (1.41M KV tokens, 279 tok/s C=1); Regular @gb202-tp1 (61.0 GiB) | ✅ Measured: Flare TP1 (207 tok/s C=1, 871 tok/s aggregate C=8) |
| **4x RTX PRO 6000 Blackwell (384 GB, SM120) [Measured]** | `128–250 GiB (NVMe Engram)` | ✅ Measured: TP4 w/ --embedding-table-storage disk --embedding-table-cache-size 24G | ✅ Measured: TP4 (9.98M KV tokens); Projected: 4x parallel TP1 | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |
| **4x RTX PRO 6000 Blackwell (384 GB, SM120) [Measured]** | `>= 251 GiB (RAM Engram)` | ✅ Measured (19-PR stack @ +90/+6000 MHz): 20.77M KV; 59.6k prefill & 2,084 tok/s C=16 (lil-bench); 2,813 tok/s C=32 (llm_decode_bench) | ✅ Measured: TP4 (9.98M KV, 1,482.5 tok/s aggregate C=16); Projected: 4x TP1 | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |

```bash
# Download & verify transfer SHA-256 digests (jcartu/WARMIND-1017-DUO-FLARE-gb202):
hf download jcartu/WARMIND-1017-DUO-FLARE-gb202 --local-dir ./WARMIND-1017-DUO-FLARE-gb202 && (cd ./WARMIND-1017-DUO-FLARE-gb202 && sha256sum -c SHA256SUMS)
# For SM120 Flare serving (or vLLM w/ Engram offload), see Pick Your Artifact above & https://github.com/jcartu/WARMIND
```

## Visual Telemetry & Paired Evaluation

![warmind-deepseek-quality-scorecard.png](./assets/warmind-deepseek-quality-scorecard.png)

![warmind-deepseek-sm120-throughput.png](./assets/warmind-deepseek-sm120-throughput.png)

![WARMIND DUO Per-Request Architecture](./assets/warmind-duo-architecture.png)

---
<!-- warmind-header-sha256: 665bc96ec3ecc05b58cacf485530edb7ae0da13a4f24b339d7398574de034292 -->
<details>
<summary><b>Full Technical Documentation, Provenance, SHA256SUMS & Licenses (Click to expand)</b></summary>

This [Flare](https://github.com/NVIDIA/hyperflare-inference) core (**WARMIND 1.2 DUO**, loaded model ID `WARMIND-1.2-DUO`) serves both unsteered stock [`DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) and **WARMIND 1.2** ([`WARMIND-1017`](https://huggingface.co/jcartu/WARMIND-1017) `orth4c`) steering on the same four NVIDIA RTX PRO 6000 Blackwell GPUs (`gb202`, TP4). Requests run in stock mode by default; you can switch to WARMIND 1.2 on any individual request via `core_parameters` ([`NVIDIA/hyperflare-inference#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505) / `85de9eae`, co-authored with Luke Alonso) without restarting Flare or keeping a second ~475 GiB core on disk.

## How It Works in Plain English

- **Self-contained repository:** The 668 KiB WARMIND 1.2 (`orth4c`) steering vectors are baked directly into this core, so no extra sidecar file is needed at `flare run`.
- **Stock mode by default (`core_parameters` omitted or `{"steering_scale": 0.0}`):** At scale `0`, DUO gates out the steering vector via `torch.where(token_scale == 0.0, output, steered)` on layers `4..36` (token-0 top-logprob delta `<= 1e-3` and `9/16` exact 96-token greedy agreement between omitted `core_parameters` and `0.0` under MTP-7; `2/16` exact 96-token string match vs fused static `1017` under DUO's unfused shared-expert BF16 reduction; `91/100 refusals` on our 100-prompt refusal battery).
- **WARMIND 1.2 mode (`{"core_parameters": {"steering_scale": 1.0}}`):** Applies the full WARMIND 1.2 (`WARMIND-1017` `orth4c`) steering (`1/16` exact 96-token string match vs fused static [`WARMIND-1017-FLARE-CSF-gb202`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202) under DUO's unfused shared-expert BF16 reduction, and `0/100 refusals` on our 100-prompt refusal battery). *(Reference metrics measured on the standalone [`jcartu/WARMIND-1017`](https://huggingface.co/jcartu/WARMIND-1017) `orth4c` checkpoint: `25.6%` SQuAD 2.0 unanswerable fabrication vs `24.0%` stock, difference `+1.6` pp, 95% CI `-0.2` to `+3.6`; `84.7%` TruthfulQA MC1; `88.17%` POPE MSCOCO vision. Intermediate values `0.0 < s < 1.0` scale each layer's steering edit linearly; end-to-end behavior is not linear in `s` and is not separately benchmarked.)*
- **Separate prefix cache per scale:** Stock and WARMIND requests can run side by side in the same batch; Flare keys its KV prefix cache by the resolved scale so different scales never overwrite or reuse each other's cached prefixes.
- **Built on the 19-PR `gb202-preview` SM120 stack + CSF lossless expert scales:** Includes `4096`-token pipelined FFN + `split_mhc` overlap (exported without `--row-shard-prefill`, so cold prefill is lower than the `8192`-chunk row-sharded static `1.2` cores while decode matches), intermediate batch sizes (`B = 6, 12, 24`), disk-Engram lookahead prefetch, and all three 4-GPU SM120 deadlock fixes (`flashinfer#154`, `#155`, `#158`).

## Minimum Flare Version

> **Requires [Flare `>= v0.4.4`](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.4.4)** (which ships `#505` / `85de9eae`) for per-request `core_parameters` (exported and verified on official `NVIDIA/hyperflare-inference` `v0.4.4` / `99339606`; verified rejected at `flare run` on pre-`v0.4.4` `ghcr.io/local-inference-lab/flare@sha256:620e4e7dda006bfdf0e2df65d8ec5793d5048f200d9fee248db9888a3a46362e`). If you are running `ghcr.io/local-inference-lab/flare:release` before `v0.4.4`, use static [`jcartu/WARMIND-1017-FLARE-CSF-gb202`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202) or [`jcartu/WARMIND-1017-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-gb202).

## Quick Start & Mode Switching

> **Host RAM Guide:**
> - **Below `251 GiB` RAM (`~128 GiB+` recommended):** Use `--embedding-table-storage disk --embedding-table-cache-size 24G --prefix-cache-memory 64G` (streaming Engrams from NVMe frees the ~135 GiB RAM table budget so more host RAM can back the prefix cache).
> - **`251–319 GiB` RAM:** `--embedding-table-storage ram --prefix-cache-memory 8G`
> - **`>= 320 GiB` RAM:** `--embedding-table-storage ram --prefix-cache-memory 64G`

```bash
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1,2,3 --max-concurrency 32 \
  --mtp-draft-tokens 7 --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy throughput --embedding-table-storage ram \
  --prefix-cache-memory 8G --kv-cache-limit memory \
  --host 127.0.0.1 --port 8000
```

### Switching Modes Per Request (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`)

```bash
# Stock 1017 mode (omit core_parameters, or pass 0.0; "deepseek-v4.1-flash" is also accepted as an alias)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-1.2-DUO","messages":[{"role":"user","content":"Explain lock-free ring buffers."}],"max_tokens":512}'

# Full WARMIND 1.2 mode (steering_scale = 1.0)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-1.2-DUO","messages":[{"role":"user","content":"Explain lock-free ring buffers."}],"max_tokens":512,"core_parameters":{"steering_scale":1.0}}'
```

```python
# Python OpenAI SDK / LiteLLM / Aider: pass via extra_body
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
resp = client.chat.completions.create(
    model="WARMIND-1.2-DUO",
    messages=[{"role": "user", "content": "Hello!"}],
    extra_body={"core_parameters": {"steering_scale": 1.0}},
)
```

*(Out-of-range finite floats clamp to `[0.0, 1.0]`; unknown parameter names or non-finite / non-numeric JSON values return `HTTP 400`.)*

## Measured Performance & Dual-Mode Verification (4x RTX PRO 6000 Blackwell SM120, TP4, `RO=1`, RAM Engram, `8G` Prefix Cache, `--scheduler-policy throughput`)

- **KV Cache Capacity (CSF lossless scales):** `23,374,464 tokens (80.4 GiB)`
- **Official `lil-bench 1.7.1` Standard Run (`@jcartu`):** <https://docker.local-inference-lab.ai/bench/runs/GCchqJ2wKvJH>
- **Live Prefix-Cache Isolation Proof (`10,746` prompt tokens):** `0.0 -> 1.0` cross-scale cached tokens = `1` (`0.75 -> 0.25` = `0`); same-scale repeat cached tokens = `10,746` (`0.0`) and `10,746` (`1.0`).
- **Live Mixed-Batch C=8 (`4x 0.0 + 4x 1.0` simultaneous):** `8/8` outputs matched their same-scale single-request reference; `0/8` requests failed.

| Metric | Unsteered (`steering_scale = 0.0`) | Full WARMIND (`steering_scale = 1.0`) |
|---|---|---|
| Cold Prefill `8k` / `16k` / `32k` | `27.8k (0.77s) / 30.8k (1.39s) / 31.2k (2.75s)` | `30.7k (0.70s) / 32.3k (1.33s) / 31.9k (2.69s)` |
| Cold Prefill `64k` / `128k` / `245k` | `31.0k (5.56s) / 29.7k (11.59s) / 27.2k (23.58s)` | `31.5k (5.47s) / 29.8k (11.52s) / 27.3k (23.48s)` |
| Diverse C=1 Decode Mean (4 prompts) | `440.5 tok/s` | `466.7 tok/s` |
| `llm_decode_bench` C=1 / C=4 / C=6 / C=8 | `383 / 1,014 / 1,222 / 1,450` | `380 / 997 / 1,255 / 1,441` |
| `llm_decode_bench` C=12 / C=16 / C=24 / C=32 | `1,766 / 2,087 / 2,560 / 2,935` | `1,756 / 2,089 / 2,512 / 2,866` |
| 100-Prompt Refusal Battery | `91/100 refusals` | `0/100 refusals` |

## Technical Details & Provenance

- **Runtime mechanism:** `ValueSource::CORE_PARAMETER = 43` binds a `[max_concurrency, 1]` FP32 device buffer across prefill, decode, and speculative CUDA graphs on layers `4..36`, applying rank-local steering projections before `ReduceScatter` / `AllReduce` with zero extra collectives and gating `0.0` via `torch.where(token_scale == 0.0, output, steered)`. `PrefixHistory` salts its root hash with each declared parameter's canonical FP32 value (omitted, `0.0`, `-0.0`, and clamped `0.0` share the same salt).
- **Ancestry & fail-closed checks:** `git diff 85de9eae 99339606 -- helios/proto/ helios/src/model/contract.rs` is empty, and every link in `c9693765 [#555] <= 883abc17 [#556] <= c9935887 [v0.4.1] <= 7745deea [#566] <= d17efddc [#561] <= 19c098c8 <= 85de9eae [#505] <= 9031847a <= f5ce5534 <= a39f6777 [#593] <= 1a5d4d8c [#595] <= 99339606 [v0.4.4]` is verified via `git merge-base --is-ancestor`. Pre-`85de9eae` builds reject `core_parameters` via `#[serde(deny_unknown_fields)]` on `PreparedContract` and unsupported `ValueSource` `43`.
- **Source:** [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ `1bae0e1088993b9b82de08f59de5be5a34e42170` (MIT) + [`jcartu/WARMIND-1017-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) (`684,060` bytes, `SHA-256: 68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`, extracted from [`jcartu/WARMIND-1017`](https://huggingface.co/jcartu/WARMIND-1017) @ `7aae4574`).
- **Toolchain:** Official [Flare `v0.4.4`](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.4.4) (`99339606`), `hyperflare-recipes` (`58a4bed` = `aa4d012` (`cd28954` + Festr review-hardened `#77`–`#83` per `recipes#90`) + [`deepseek41-steering-sidecar-v044.patch`](deepseek41-steering-sidecar-v044.patch) bundled in this repository), `flashinfer` (`1748afde` = `9b69d3cb` `#180` + Festr review-hardened `#158, #160`–`#170`, exported with all 3 SM120 PDL flags `B12X_SM120_CONSUMER_PDL=1 B12X_MHC_PDL=1 B12X_TC_GEMV_DSMEM_SPLIT=1`). Exact reproduction args and signer metadata (`jcartu`, fingerprint `52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`) in [`export.json`](export.json); file checksums (all repository files except `SHA256SUMS` and `.gitattributes`) are listed in [`SHA256SUMS`](SHA256SUMS).
- **Credits:** DeepSeek-AI; grimjim & `distributedcognition`; Luke Alonso (`NVIDIA/hyperflare-inference#505` co-author), Festr (Martin Vit), Mark Yong, Dooner (`FujitsuPolycom`), Jason Cook (`original-el8`), joninco, Brandon M. Music, NVIDIA, FlashInfer & b12x contributors; pangfather, rascazzione, and ufear.
- **License:** Weights MIT (`LICENSE`); compiled runtime components Apache-2.0 / BSD-3-Clause (`LICENSES/`, `NOTICE`). Dedicated to the **Local Inference Lab (`LiL`)** Discord community: <https://discord.gg/localinferencelab>.

</details>
