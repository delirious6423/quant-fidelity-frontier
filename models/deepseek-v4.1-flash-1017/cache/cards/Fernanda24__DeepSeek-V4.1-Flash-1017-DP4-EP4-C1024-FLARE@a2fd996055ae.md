---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
license: other
license_name: mixed-mit-apache-bsd-nvidia-cuda
license_link: https://huggingface.co/Fernanda24/DeepSeek-V4.1-Flash-1017-DP4-EP4-C1024-FLARE/blob/main/NOTICE
pipeline_tag: image-text-to-text
tags:
- flare
- flare-runtime-core
- hyperflare
- deepseek_v41
- mxfp4
- csf
- dp-ep
- dp4-ep4
- dual-catalog
- speculative-decoding
- mtp
- vision
- multimodal
- gb202
- sm120
- c1024
---

# DeepSeek-V4.1-Flash-1017 — Dual-Catalog DP4-EP4 `C1024` Hyperflare (`gb202`)

This repository publishes a production-signed **Hyperflare (`flare`)** runtime core for
[`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
(pinned at revision `1bae0e1088993b9b82de08f59de5be5a34e42170`), prepared for
**4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPUs** (`96 GB` GDDR7 per GPU, SM120 / `gb202`)
in **dual-catalog DP4-EP4 `C1024`** mode (`1,024` fleet request slots / `256` per rank).

It includes prepared MXFP4/CSF weights, deduplicated host Engram tables (`~188.8 GiB`), compiled SM120
CUDA kernels, `212` captured execution graphs per rank (Wide + Narrow catalogs, vision enabled), and
embedded tokenizer assets (`185` signed core files, `538,652,583,877` bytes / `538.65 GB` / `501.66 GiB`;
`185` payloads totaling `538,639,839,887` bytes).
**These files require Flare; they cannot be loaded by Transformers, vLLM, SGLang, or llama.cpp.**

> **Required Flare Build:** This core uses dual-catalog DP4-EP4 serving, split `W6/D5` speculation with
> packed grammar masks, interleaved KV pages, wide packed prefill, and dedicated host-snapshot transfer
> rows. Serving it requires building `flare` from the matching snapshot branch
> [`fernandaspets/hyperflare-inference@dp4-ep4-c1024-20261213`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-c1024-20261213)
> (`a860571e82ee5b1f7c28da31f2e08781410d35f1`) rather than upstream `flare:release`.
> See the full reproducible build and benchmark runbook at
> [`docs/dp4-ep4-c1024-runbook-20261213.md`](https://github.com/fernandaspets/hyperflare-recipes/blob/dp4-ep4-c1024-20261213/docs/dp4-ep4-c1024-runbook-20261213.md).

---

## Package Summary (`gb202` Revision)

| Property | Value |
|---|---|
| **Base Checkpoint** | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ `1bae0e1088993b9b82de08f59de5be5a34e42170` (MIT) |
| **Target Hardware** | Linux x86-64; **4× NVIDIA RTX PRO 6000 Blackwell 96 GB (SM120 / `gb202`, arch `[12, 0]`)** on one host |
| **Revision & Deployment ID** | `gb202` / `gb202-dp4ep4` (`ranks [0, 1, 2, 3]`, directory canonical form: `185` signed core files, `538,652,583,877 B` / `538.65 GB` / `501.66 GiB`; largest files `weights/engram-{0,1}-weights.safetensors` at `~98.31 GB` each) |
| **Signed Core Digests** | `core_id`: `f75da62a045c876c2d36bb27e0ea468bb9a0da951647f84ede0638b57504f033` · `envelope_sha256`: `663b8240fda64a3f462a1418a83ea87409490e53c56e6a60d2933c46517314b7` · `model.safetensors` (`18,357,583 B`) SHA-256: `c048fa728117075940dfe64d06f487723629220f3f85207ae790fa66895415c3` |
| **Parallelism & Concurrency** | **DP4-EP4** dual-catalog: **`1,024` fleet slots (`256`/rank)**, Narrow catalog `<= 32` fleet (`ep_hetero_recv_tokens = 12,288`, `ep_max_local_tokens = 4,096`) |
| **Context & Modalities** | `1,048,576` tokens/request · Text + Vision (`vision576..9216`, up to `1,024` image tokens/image) · Served name `DeepSeek-V4.1-Flash` |
| **Speculation** | Split `W6/D5` (`--mtp-draft-tokens 5`, `--speculative-token-capacity 1536`, `--packed-grammar-mask`, `packed_grammar_width = 6`) |
| **Captured Graphs** | **`212` graphs/rank** (`147` Wide + `65` Narrow, including `--wide-packed-prefill` `b8-w256`, `b4-w512`, `b2-w1024` and narrow variants) |
| **KV Cache Pool (4× 96 GB)** | `81.95 GiB` loaded/GPU · `12.50 GiB` KV budget/GPU (`50.0 GiB` fleet) · **`110,085` KV pages/GPU (`14.09M` tok/GPU · `56.36M` fleet tokens)** · `128` tok/page (`113,920 B` contiguous interleaved slab) · `32` dedicated transfer rows/GPU (`16,384` fleet host snapshot slots, `0` KV-aliased snapshot pages) |
| **Sampling Defaults** | `temperature = 1.0`, `top_p = 1.0`, `top_k = -1`, `repetition_penalty ∈ [1.0, 1.1]` |
| **Publisher Identity** | Display name: `neolithic_5452_v2` · Namespace: `Fernanda24` · Key profile: [`publisher.json`](publisher.json) · SHA-256 fingerprint: `ef21a9002418d9d8768963ff02e3a7b061dd05a6b22a43104cd975784568f7f6` |

### Snapshot Source Provenance

Exported and verified from the three matching `dp4-ep4-c1024-20261213` branches:

| Repository | Branch | Pinned Commit SHA | Role |
|---|---|---|---|
| [`fernandaspets/hyperflare-inference`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-c1024-20261213) | `dp4-ep4-c1024-20261213` | `a860571e82ee5b1f7c28da31f2e08781410d35f1` | Serving `flare` binary (`cb5f5289` exporter ancestor on same branch; exporter paths byte-identical) |
| [`fernandaspets/hyperflare-recipes`](https://github.com/fernandaspets/hyperflare-recipes/tree/dp4-ep4-c1024-20261213) | `dp4-ep4-c1024-20261213` | `cb31b4e3adc2debe5cfd23449deeaa4e48d852b3` | `deepseek41` recipe code (`HEAD` adds `docs/dp4-ep4-c1024-runbook-20261213.md`) |
| [`fernandaspets/flashinfer`](https://github.com/fernandaspets/flashinfer/tree/dp4-ep4-c1024-20261213) | `dp4-ep4-c1024-20261213` | `d150cea80686399b10b2e88f027e43d0fae7a213` | `b12x` SM120 kernels & PCIe EP all-to-all |

---

## Hardware & Host Prerequisites

- **GPUs:** 4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB` VRAM each, SM120 / `gb202`) on one Linux x86-64 host with working CUDA PCIe P2P (`flare doctor --gpus 0,1,2,3` clean; tested with driver `615.71.09`).
- **Storage:** `~540 GB` (`502 GiB`) free on fast local NVMe for the prepared core directory.
- **File descriptors:** Set `ulimit -n 16384` (or higher) on server and client shells for `C1024`.
- **Host RAM (in-RAM vs. disk-backed Engram):**
  - **In-RAM Engram (default on large-RAM hosts):** Needs `~216+ GiB` free host RAM (`~188.8 GiB` deduplicated Engram tables plus headroom reserve; `256 GiB+` / `512 GB` host RAM recommended).
  - **Disk-backed Engram (hosts with `64–128 GiB` RAM):** On discrete-GPU Linux hosts below the in-RAM threshold, `flare run` automatically uses `O_DIRECT` disk-backed Engram with a single shared row cache across all 4 ranks (auto-sized to `[4 GiB, 64 GiB]`). You can also force or tune it explicitly with `--embedding-table-storage disk`, `--embedding-table-cache-size 16G`, `--no-embedding-table-resident-scales`, and `--embedding-table-workers 1|2|4|8`. *(Note: disk-backed Engram was not benchmarked on the reference 512 GB host.)*

---

## Build `flare`, Download, Verify, and Serve

### 1. Build the Matching Native `flare` Binary

Prerequisites: Rust `>= 1.88`, CUDA `13.2+` toolkit, OpenSSL and `liburing` development headers.

```sh
git clone --branch dp4-ep4-c1024-20261213 --single-branch \
  https://github.com/fernandaspets/hyperflare-inference.git flare-rt
test "$(git -C flare-rt rev-parse HEAD)" = "a860571e82ee5b1f7c28da31f2e08781410d35f1"
cargo build --locked --release --manifest-path flare-rt/flare-cli/Cargo.toml
./flare-rt/target/release/flare --version
```

### 2. Run Directly via `flare` (Automatic `gb202` Selection & Online Verification)

`flare run` selects the `gb202` revision automatically for SM120 GPUs, fetches `publisher.json` from
`resolve/main/publisher.json` to verify the signing key under namespace `Fernanda24` (SHA-256
fingerprint `ef21a9002418d9d8768963ff02e3a7b061dd05a6b22a43104cd975784568f7f6`), and prompts
interactively on first use to review the key fingerprint and license before entering `Fernanda24`:

```sh
ulimit -n 16384
./flare-rt/target/release/flare run \
  Fernanda24/DeepSeek-V4.1-Flash-1017-DP4-EP4-C1024-FLARE \
  --gpus 0,1,2,3 \
  --host 127.0.0.1 --port 8000
```

### 3. Or Download the `gb202` Revision with the Hugging Face CLI

Keep `model.safetensors`, `weights/`, `deployments/gb202-dp4ep4/`, and `publisher.json` together under
their original relative paths:

```sh
hf download Fernanda24/DeepSeek-V4.1-Flash-1017-DP4-EP4-C1024-FLARE \
  --revision gb202 --local-dir ./dsv41-gb202

# Verify all 6 Ed25519 signatures and companion layout offline (no GPU needed)
./flare-rt/target/release/flare inspect --graphs \
  --publisher-keys ./dsv41-gb202/publisher.json \
  ./dsv41-gb202

# Serve on 4× RTX PRO 6000 Blackwell
ulimit -n 16384
./flare-rt/target/release/flare run ./dsv41-gb202/model.safetensors \
  --publisher-keys ./dsv41-gb202/publisher.json \
  --gpus 0,1,2,3 \
  --host 127.0.0.1 --port 8000
```

- Pass `--max-concurrency-per-rank <N>` to cap below the `256`/rank (`1,024` fleet) default. Bare
  `--max-concurrency` is rejected on DP-EP cores.
- Expected startup lines on 4× 96 GB GPUs:
  - `Plan cache`: `81.95 GiB loaded · 12.50 GiB cache budget · 110085 KV pages · 32 dedicated transfer rows`
  - Ready: `http://127.0.0.1:8000 · 1048576 tokens/request · DP4-EP4 (hetero recv 12,288, narrow<=32 fleet) · 1024 fleet slots (256/rank) · 4 independent KV pools`

---

## Verified Benchmarks & Gate Checks

All numbers below come directly from recorded receipts for this exact Export 3 core served on
`flare` `a860571e` on 4× RTX PRO 6000 Blackwell (96 GB, PCIe Gen4 x16, resized BAR1, `+250 MHz` core /
`+6000 MHz` mem, driver `615.71.09`, 2× AMD EPYC 72F3, 512 GB DDR4-3200 ECC, Ubuntu 24.04.5 LTS).

### Power-Independent Gate Checks
- **Boot:** Clean startup in `82.8 s`; `110,085` KV pages/GPU (`56,363,520` fleet KV tokens), `0` KV-aliased snapshot pages.
- **Greedy text:** `50 / 200 / 1000` tokens — OK (`0` faults).
- **Vision:** PASS (image recognition with concurrent `200`-token text).

### Aider Polyglot `C225` (`500 W` per card, `reasoning_effort = 100`, `max_tokens = 65536`, `temperature = 1.0`, `seed = 42`)

| Metric | Measured Value (`flare-c225-effort100-export3`) |
|---|---|
| **Exercises Graded** | **`225/225`** across 6 languages (C++, Go, Java, JavaScript, Python, Rust) |
| **Pass@1 / Pass@2** | **`48.44%` (109/225)** · **`89.33%` (201/225)** |
| **Total Wall / LLM-Only Wall** | **`13.10 min`** (`785.7 s`) · **`13.09 min`** (`785.4 s`) |
| **Requests & Reliability** | `343` benchmark requests (`+1` primer) · **`0` errors, `0` preemptions, `0` reasoning cuts** |
| **Completion Tokens** | `2,982,411` (`93.16%` reasoning) |
| **Prefix Cache Hit** | **`29.19%`** overall (`407,584 / 1,396,545` prompt tok) · Try 1 **`41.40%`** (`203/225` hits) · Try 2 `19.67%` |
| **TTFT / ITL** | TTFT p50 / p95: **`2.88 s` / `10.71 s`** (Try 2 p50 **`0.94 s`**) · ITL p50 / p95: **`52.5 ms` / `91.0 ms`** |
| **Fleet Decode Throughput** | Avg **`3,795.8 tok/s`** · Peak 60 s **`9,036 tok/s`** (avg `184.6` lanes) · 15 s bin scaling: `169 tok/s` (`1` lane) → `2,960 tok/s` (`32` lanes) → `4,295 tok/s` (`64` lanes) → `6,959 tok/s` (`128` lanes) → **`10,461 tok/s`** (`224` lanes) |
| **MTP Speculation (`W6/D5`)** | **`70.05%`** acceptance (`3.17` emitted tok/verify round) · Depth 1–5: `82.0% / 68.2% / 63.0% / 61.6% / 61.1%` |
| **Peak KV Occupancy** | **`6.4%`** of `440,340` fleet pages (`56.36M` tokens); `0` evictions; `0` snapshot-backing pages |

Full per-language breakdowns and historical `240 W` / `475 W` comparisons are documented in
[`docs/dp4-ep4-c1024-runbook-20261213.md`](https://github.com/fernandaspets/hyperflare-recipes/blob/dp4-ep4-c1024-20261213/docs/dp4-ep4-c1024-runbook-20261213.md).

---

## Licensing, Compiled-Kernel Attributions & Notices

This package is a **composite distribution** (`license: other` in Hugging Face metadata; the signed
core header preserves the base checkpoint's `mit` record). See [`LICENSE`](LICENSE),
[`NOTICE`](NOTICE), and [`licenses/`](licenses/) for complete legal notices and verbatim license texts:

- **Model weights, Engram tables, and embedded tokenizer (`deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e10`):**
  **MIT License** (`Copyright (c) 2023 DeepSeek`; see [`LICENSE`](LICENSE)).
- **Compiled open-source kernels and captured CUDA graphs (`deployments/gb202-dp4ep4/`, all-4-ranks census: `1,682` unique symbols, `0` unclassified C++ `_Z*`):**
  Retain compiled object code from Apache-2.0, BSD-3-Clause, and MIT projects — including
  Hyperflare (`NVIDIA/hyperflare-inference`) & Hyperflare Recipes (`local-inference-lab/hyperflare-recipes`, Apache-2.0),
  vLLM-derived Markov sampling (`6` unique `_markov_step*` symbols, `Copyright contributors to the vLLM project`, Apache-2.0),
  FlashInfer & `b12x` (Apache-2.0 — including `33` native CuTe `b12x/attention/dsa_indexer` kernels, `5` `flashinfer::sampling::air_top_p` kernels adapted from TensorRT-LLM's AIR Top-P algorithm, and `flashinfer::sampling` compiled against NVIDIA CCCL/CUB `cub::_V_300600_SM_1200` & `curand_philox4x32_x.h`; plus `49` NVIDIA `b12x/_lib/dense_gemm` kernels under `BSD-3-Clause`, `1` FlashAttention-3 / `b12x/attention/_shared/contiguous/forward` kernel `Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao` under `BSD-3-Clause`, and `3` DeepSeek `b12x/attention/mla_compress` kernels under `MIT`),
  PyTorch ATen CUDA (`21` unique `_ZN2at*`/`_ZN3c10*` symbols, `torch==2.14.1+cu132`, `BSD-3-Clause`), and
  Triton (`1,181` unique `triton_*` symbols plus Triton-compiled Hyperflare/Recipes kernels, `triton==3.8.0`, `MIT`).
  All-4-ranks inspection empirically confirmed `0` symbols from SGLang `sm120_dsa_indexer` C++ / `tiled_topk.py`, vLLM `_glm_pool_kernels.py`, Thinking Machines Lab `batch_invariant_ops` / `hc_sum_sm100`, vLLM v0.32.0 / DeepGEMM / MegaMoE, ds41 SM103 W1 attention, RoCE / `libibverbs`, KDA, cuDNN Frontend, Cursor MoK, cuDNN, NCCL, NVSHMEM, `tiered_moe` C++, and CUTLASS C++ templates (`cutlass_80`).
  Full attributions and license texts are in [`NOTICE`](NOTICE) and [`licenses/`](licenses/).
- **Proprietary NVIDIA compiled binaries & toolchain outputs (NOT licensed under MIT/Apache-2.0/BSD):**
  All-4-ranks inspection confirms the embedded SM120 `.cubin` modules include **`79` unique precompiled NVIDIA `libcublasLt` SASS kernels**
  (`2` `cublasLt::splitKreduce_kernel<...>` + `77` `nvjet_sm120_tss_mma_*`; `0` `cutlass_80`, `0` `xmma`, from `nvidia-cublas==13.11.0.59` / CUDA Toolkit 13.2) and
  **`299` unique CuTe DSL kernels** compiled with `nvidia-cutlass-dsl==4.8.1`.
  Those proprietary NVIDIA binary kernels and compiled GPU output artifacts are **explicitly carved out** from any open-source license
  and remain governed by:
  - [`licenses/LICENSE-NVIDIA-CUDA-Toolkit-EULA.txt`](licenses/LICENSE-NVIDIA-CUDA-Toolkit-EULA.txt) (Jan 26, 2026: NVIDIA GPUs only §2.1, access limited to serving this core §1.1.2(2), no reverse engineering / modification / open-sourcing / non-NVIDIA translation §1.2(1),(2),(5),(8), plus mandatory Attachment B third-party notices for cuBLAS Items 6–10 & 18, cuRAND Item 13, Math Item 14, Thrust Item 3, and LLVM Item 4); and
  - [`licenses/LICENSE-NVIDIA-CUTLASS-DSL-SLA.txt`](licenses/LICENSE-NVIDIA-CUTLASS-DSL-SLA.txt) (May 8, 2025: NVIDIA GPUs only §1.1, no non-NVIDIA translation §2.11, ownership subject to NVIDIA rights §7.2).
  This publication is an independent community release by `neolithic_5452_v2` (`Fernanda24`) and is **not** sponsored or endorsed by NVIDIA Corporation or DeepSeek.
- **Open Third-Party Redistribution Question, Good-Faith Publication & Removal Contact (see [`NOTICE`](NOTICE) §3(C)):**
  - **What is unclear:** Under the NVIDIA CUDA Toolkit EULA (Jan 26, 2026), Attachment A (§2.6) authorizes redistributing whole Linux cuBLAS library binaries (`libcublasLt.so`, `libcublasLt_static.a`) as incorporated into an application (§1.1.1(3), §2.2), while §2.3 requires that *"the object code files are not modified in any way (except for unzipping of compressed files)"* (see also §1.2(2)). Because Hyperflare's graph exporter embeds **`79` `libcublasLt` SM120 kernels extracted and debug-stripped/pruned** from `libcublasLt` (`heliopause/src/export/capture.rs`, `cubin.rs::strip_and_prune`) rather than unmodified Attachment A library files — alongside **`299` compiled CuTe DSL cubin kernels** under the NVIDIA CUTLASS DSLs SLA (May 8, 2025, where §1.1(d) expressly covers redistributing Python source files, §2.2 restricts other distribution, and §7.2 makes output ownership subject to NVIDIA's rights in any incorporated Software portions) — whether an independent third-party publisher is authorized to redistribute these extracted/pruned kernels is **an open licensing question** not expressly resolved by the NVIDIA agreements or upstream Hyperflare documentation. No separate written clearance from NVIDIA Corporation has been obtained for this release.
  - **Good-faith publication alongside existing practice:** This core was exported and signed using NVIDIA's open-source Hyperflare toolchain (`NVIDIA/hyperflare-inference`, Apache-2.0) and matches the compiled-core package format already published on Hugging Face (for example, [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE) similarly embeds captured `libcublasLt` SM120 kernels). Existing ecosystem practice does **not** itself establish a license grant or NVIDIA authorization; `neolithic_5452_v2` (`Fernanda24`) is an independent third-party publisher unaffiliated with NVIDIA Corporation and publishes this package in good faith for community use on NVIDIA GPUs while strictly preserving NVIDIA's proprietary carve-outs, verbatim license texts, and Attachment B notices. Downstream users considering further redistribution should assess this open question independently or contact NVIDIA at `nvidia-compute-license-questions@nvidia.com` (CUDA Toolkit EULA §2.5).
  - **Rights-holder removal contact:** If NVIDIA Corporation or any other rights holder objects to the inclusion of these embedded kernels or any other portion of this repository, please open a discussion on this repository's [Hugging Face Community tab](https://huggingface.co/Fernanda24/DeepSeek-V4.1-Flash-1017-DP4-EP4-C1024-FLARE/discussions) or use Hugging Face's standard content-reporting / takedown process. Upon receiving a rights-holder request, we will promptly remove the affected artifacts or take down the repository.
- **Serving runtime (`flare`):** Built separately from
  [`fernandaspets/hyperflare-inference@dp4-ep4-c1024-20261213`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-c1024-20261213)
  under **Apache-2.0** (with its own `NOTICE` and `THIRD_PARTY_NOTICES.md`) and requires a separately
  installed NVIDIA CUDA driver.
