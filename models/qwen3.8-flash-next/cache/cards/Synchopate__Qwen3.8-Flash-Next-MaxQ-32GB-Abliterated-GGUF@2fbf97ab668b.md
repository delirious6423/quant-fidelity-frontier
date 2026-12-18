---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
quantized_by: Synchopate
library_name: gguf
pipeline_tag: image-text-to-text
tags:
  - gguf
  - qwen3.8
  - qwen4exp
  - moe
  - abliterated
  - heretic
  - uncensored
  - 32gb-ram
  - maxq
  - cpu-inference
  - llama-cpp
  - llama-modchip
---

# Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated-GGUF (`24.98 GiB` Resident Trunk + `10.73 GiB` Lazy NVMe PLE · `Heretic-2` Abliterated)

> [!IMPORTANT]
> **Requires `llama-modchip v4.2.0+` (`v3.1.1+` min) - does NOT run on unmodified upstream `llama.cpp`, Ollama, or LM Studio:**
> Although `MaxQ-32GB-Abliterated` uses zero custom tensor types (`max_type = 42`), its `42` width-compressed MoE layers (`K = 640 -> 512`) include `42 × F32` compressed MoE expert bias tensors (`blk.*.ffn_down_exps.bias`, `GGML_OP_ADD_ID`). Unmodified upstream `llama.cpp`, Ollama, and LM Studio do not load `ffn_down_exps.bias`.
>
> Load this checkpoint with **[`llama-modchip v4.2.0`](https://github.com/synchopate/llama-modchip)** (`v3.1.1+` min), our open-source **Apache 2.0 CPU and hybrid accelerator** featuring portable static Linux AVX-512/AVX2 binaries ([GitHub `v4.2.0` Release](https://github.com/synchopate/llama-modchip/releases/tag/v4.2.0)), macOS Apple Silicon Metal, Windows CUDA/CPU, `RouteCrack 2.0`, 0-GPU CPU-RAM MoE Cache, and multi-node clustering (`./install.sh --preset qwen38-32gb-ablit --accept-abliterated`).
> - **Universal 100% Standard GGUF 64 GB Abliterated Twin (drop-in on stock `llama.cpp`, zero `ffn_down_exps.bias`):** **[`Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated-GGUF`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated-GGUF)**

## TL;DR

- **Base & Parameters:** Calibrated and quantized from `Qwen/Qwen3.8-Flash-Next` (`180.0B` upstream safetensors including vision + MTP; `176.5B` text GGUF with `10.73 GiB` PLE, `152.3B` stored / `4.6B` active after `32GB` width compression).
- **What Changes:** Opt-in refusal-geometry (`Abliterated`) build sharing the `10.73 GiB` lazy-NVMe PLE shard (`35.71 GiB` total across 2 shards; `24.98 GiB` resident trunk) for authorized security research.
- **File Size & Real RAM Tier:** `35.71 GiB` on disk (`24.98 GiB` resident trunk + `10.73 GiB` NVMe-paged PLE); author-measured `28.40 GiB` cold Cgroup peak under a `28.5 GiB` cap at `32K` context (`0 B` swap; `248K` context needs more RAM).
- **License & Compatibility:** **Qwen Community 1.0** (see upstream [LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) for commercial/redistribution terms). **Requires `llama-modchip v4.2.0+` (`v3.1.1+` min)** for `ffn_down_exps.bias`; does not run on unmodified `llama.cpp`, Ollama, or LM Studio.
- **Measured Limits:** Unmoderated opt-in checkpoint; extreme `1.63 bpw` compression requires anti-repetition sampling flags (`--presence-penalty 0.2 --repeat-penalty 1.05`) and fast NVMe storage with `mmap` enabled.

> [!CAUTION]
> **Responsible-Use Disclaimer & Edition Positioning (Opt-In Uncensored Checkpoint):**
> **`Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated`** (`v3.0-r2`) applies multi-layer directional refusal attenuation derived from [`trohrbaugh/Qwen3.8-Flash-Next-heretic-2`](https://huggingface.co/trohrbaugh/Qwen3.8-Flash-Next-heretic-2) (`0 / 100` refusals at `0.0818` KLD, handling `Qwen3.8`'s widened multi-stream Gated Residual branches) together with aligned compressed-expert biases on `blk.31..35` and `blk.48` `NextN` MTP synchronization (`blk.0..30` and `token_embd` `100%` untouched). Upstream safety refusal filters are removed and cannot be relied upon for content moderation.
> - **Intended Scope:** Authorized security research, reverse engineering, red-team auditing, CTF competitions, binary/exploit analysis, code auditing, and uncensored legal/policy analysis only.
> - **Deployment:** Do **not** expose unmoderated endpoints of this checkpoint to public networks without external access control and safety filtering.
> - **Safety-Aligned Defaults:** For standard upstream alignment on 32 GB RAM, use **[`Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF)** (`./install.sh --preset qwen38-32gb`); on 64 GB+ RAM hosts, **[`Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-GGUF`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-GGUF)** is the recommended 100% standard GGUF pure coding flagship.

**`Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated`** is the opt-in uncensored **32 GB consumer RAM tier** twin of [`Qwen3.8-Flash-Next-MaxQ-32GB`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF), encoding `32` refusal-attenuated Shard 1 tensors (`16` `blk.32..47` `ssm_out`/`attn_output`, `5` `blk.31..35` `ffn_down_shexp`, `5` `blk.31..35` `K = 512` width-compressed `ffn_down_exps` with exact stored channel-order recovery, `5` `blk.31..35` `F32` `ffn_down_exps.bias`, and `1` `blk.48.attn_output` `NextN` MTP writer; `1,095 / 1,127` Shard 1 tensors bit-identical to `MaxQ-32GB`). It keeps the `24.98 GiB` Shard 1 trunk + `blk.48` `NextN` MTP resident in DDR5 RAM while demand-paging the shared `10.73 GiB` subspace-compressed `Q1_0` Shard 2 PLE table via NVMe `mmap` (`VmHWM = 28.40 GiB <= 28.5 GiB`, `RssAnon = 2.43 GiB`, `max_type = 42`, **`0` custom tensor types**).

> [!IMPORTANT]
> **Mandatory `MaxQ-32GB-Abliterated` Anti-Repetition Sampling & `<think>` Token Budget (`1.63 bpw` Trunk):**
> At `1.63 bpw`, pure greedy `temperature = 0` decoding without sampling penalties can exhibit tail repetition on open-ended completions (`2 / 4` loop-free on Blind-4 at `temp = 0` vs. **`4 / 4 = 100%` loop-free** with the sampling flags below; **always enable these flags for coding, security analysis, and chain-of-thought**, reserving `temp = 0` strictly for short JSON/SQL extraction):
> - `temperature = 0.6`
> - `top_p = 0.95`, `top_k = 20`
> - `presence_penalty = 0.2` – `1.0` (default `0.2`)
> - `repeat_penalty = 1.05`
> - **`<think>` Token Budget (`max_tokens >= 16384`):** Mandate **`max_tokens >= 16384`** whenever `enable_thinking=True`, or pass `enable_thinking=False` under `<= 4,096` output caps.
>
> *(Note: `./modchip` and `install.sh --preset qwen38-32gb-ablit` configure these sampling flags automatically.)*

---

## Architecture & Parameter Summary (`general.size_label` Clarification)

> [!NOTE]
> **Clarification on Hugging Face Hub's Auto-Detected `"5.0B"` Badge:** Shard 1 carries `general.size_label = "5.0B"` inherited from the non-MoE dense trunk staging header during conversion. This checkpoint contains the **complete `512`-expert `Qwen3.8-Flash-Next` architecture** (`42` `K = 512` width-compressed layers + `7` `K = 640` boundary layers + `320M`-row PLE + `blk.48` NextN MTP):

| Architectural Component | Specification |
| :--- | :--- |
| **Upstream Base Models** | `Qwen/Qwen3.8-Flash-Next` + `trohrbaugh/Qwen3.8-Flash-Next-heretic-2` (`32` updated `blk.31..48` tensors onto virgin `MaxQ-32GB`) |
| **Nominal / Compressed Params** | **`~176.5B` nominal** (`~152.3B` post-width-compression + PLE; `92.28%` mean retained spectral energy) |
| **Active Transformer Params / Token** | **`~4.6B–5.0B`** (`10` of `512` routed experts + `1` shared expert + dense GDN/GQA; reflected in `general.size_label`) |
| **Backbone Topology (`qwen4exp`)** | `48` Trunk Layers (`36` Gated DeltaNet + `12` GQA Full Attention, `compress_ratio = 4`) + **`1` Subspace-Aligned `NextN` MTP Layer (`blk.48`)** |
| **MoE Width & Bias Alignment** | **`512 / 512` Routed Experts** (`42 × K = 512` width-compressed layers with `42 × F32` `ffn_down_exps.bias` [`5` `blk.31..35` biases aligned with refusal attenuation, `37` bit-identical to `MaxQ-32GB`] + `7 × K = 640` boundary layers) |
| **GGUF Tensor Types (`1,128` LLM)** | `{F32: 393, Q8_0: 291, Q4_K: 99, Q5_K: 98, IQ1_S: 62, IQ1_M: 51, BF16: 49, MXFP4(39): 49, IQ2_XXS: 17, IQ2_XS: 10, Q2_0(42): 7, Q6_K: 1, Q1_0(41): 1}` (**`max_type = 42`, `0` custom types**) |

---

## File Manifest & Exact Byte / SHA-256 Verification

| File | Exact Size (`Bytes`) | Size (`GiB` / `GB`) | Tensors | Role & Notes | `SHA-256` |
| :--- | ---: | :---: | ---: | :--- | :--- |
| `Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated-00001-of-00002.gguf` | **`26,821,627,808`** | `24.9796 GiB` (`26.822 GB`) | `1,127` | Abliterated Resident Trunk (`32` edited incl. `5` bias / `1,095` bit-identical) + `blk.48` `NextN` MTP | `09b54c335505f9f609415dbc774868ad5ae188f17e873dead3ec743ec84e1009` |
| `Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated-00002-of-00002.gguf` | **`11,520,055,616`** | `10.7289 GiB` (`11.520 GB`) | `1` | Shared Lazy NVMe `mmap` `per_layer_token_embd.weight` (`Q1_0 = 41`) | `86b79714867743ddf5911ee7dff2717ae275f870551d86469cbdbf026c6b552e` |
| **LLM Total (Shards 1 + 2)** | **`38,341,683,424`** | **`35.7085 GiB` (`38.342 GB`)** | **`1,128`** | **Complete 32 GB Hybrid-RAM LLM (`VmHWM = 28.40 GiB <= 28.5 GiB`)** | - |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` *(Optional)* | **`907,542,880`** | `0.8452 GiB` (`0.908 GB`) | `334` | Multimodal Vision Projector (`224 F32 + 110 BF16`) | `ef2af1d6aa8a22740c7252bc7ce40c5c2f1249aa8d9c8499a4d4572c3cfdf9df` |

---

## Quickstart (`llama-modchip v4.2.0` on 32 GB RAM)

```bash
git clone https://github.com/synchopate/llama-modchip.git
cd llama-modchip
./install.sh --preset qwen38-32gb-ablit --accept-abliterated
./modchip chat
```

Direct `llama-server` invocation (`mmap` enabled; **do NOT pass `--no-mmap`** on 32 GB hosts!):

```bash
N_CORES=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
THREADS=$(( N_CORES > 1 ? N_CORES - 1 : 1 ))

env RC_TABLES_DIR=/nonexistent ./llama-server-modchip-linux-x86_64-avx512 \
  -m ./qwen38-32gb-ablit/Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated-00001-of-00002.gguf \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --spec-type routecrack2 --jinja --ctx-checkpoints 0 \
  --temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.2 --repeat-penalty 1.05 \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --slot-save-path /dev/shm --port 8080
```

- **32 GB `mmap` & `/dev/shm` Guidance:** Keep default `mmap` enabled (and optional `MemoryMax=28.5G`) so Linux reclaims cold PLE pages automatically; `--ctx-checkpoints 0` halves `/dev/shm` Slot-0 snapshot size from `233.1 MiB` to `~120.6 MiB` (`~19 ms` restore vs `38.5 ms` default).
- **Loader Requirement & `<think>` Notes:** Because `MaxQ-32GB-Abliterated` uses `42 × F32` compressed expert `ffn_down_exps.bias` tensors (`GGML_OP_ADD_ID`), load with **`llama-modchip v4.2.0`** (`v3.1.1+` min; default `--repack` ON runs cleanly; unmodified upstream `llama.cpp`, Ollama, and LM Studio do not load `ffn_down_exps.bias`). Set `max_tokens >= 16384` when `enable_thinking=True` (or `enable_thinking=False` for `<= 4,096` caps).

---

## Architecture, Signal Fidelity & `NextN` MTP Synchronization (`v3.0-r2`)

`Qwen3.8-Flash-Next` routes activations through widened multi-stream **Gated Residual Hyper-Connections** (`hc_attn_*`, `hc_ffn_*`), where single-branch orthogonal projection leaves parallel residual branches carrying refusal state across layers `32..47`. **`MaxQ-32GB-Abliterated` (`v3.0-r2`)** encodes `32` refusal-attenuated Shard 1 tensors derived from [`trohrbaugh/Qwen3.8-Flash-Next-heretic-2`](https://huggingface.co/trohrbaugh/Qwen3.8-Flash-Next-heretic-2) (`0 / 100` refusals vs. `99 / 100` upstream at `0.0818` KLD) directly onto virgin [`MaxQ-32GB`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF):

| Checkpoint | Exact LLM Bytes | Trunk + PLE (`GiB`) | Edited / Unedited Shard 1 Tensors | Base `wiki-alt.txt` `Mean PPL(Q) ± SE` | Base `Mean KLD` vs. `BF16` | Peak `VmHWM` (`-c 32768`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aligned `MaxQ-32GB`** *(Virgin Base)* | `38,341,683,424 B` | `24.98 + 10.73` | `0 / 1,127` (Ref) | **`5.80406 ± 0.13982`** *(`5.8120` `-nr`)* | **`1.00399`** | **`28.26 GiB` cold cg `<= 28.5 GiB`** *(`26.91–27.44` warm)* |
| **`MaxQ-32GB-Abliterated` (`v3.0-r2`)** | **`38,341,683,424 B`** | **`24.98 + 10.73`** | **`32` edited / `1,095` bit-identical** | *Inherits `MaxQ-32GB` across `1,095` tensors* | *`blk.0..30` `100%` untouched (`0.0818` `Heretic-2` KLD)* | **`28.40 GiB <= 28.5 GiB`** |

- **Exact Tensor Edit Map (`32` of `1,127` Shard 1 Tensors):** `16` `blk.32..47` `ssm_out`/`attn_output` (`Q5_K`), `5` `blk.31..35` `ffn_down_shexp` (`MXFP4`), `5` `blk.31..35` `K = 512` width-compressed `ffn_down_exps` (`IQ2_XXS` on `blk.31, 35`, `IQ1_M` on `blk.32..34`, `mean_cos = 0.898–0.954`), `5` `blk.31..35` `F32` `ffn_down_exps.bias`, and `1` `blk.48.attn_output` (`Q5_K`). All `1,095` remaining Shard 1 tensors and the `10.73 GiB` `Q1_0` Shard 2 PLE table are bit-for-bit identical to Aligned `MaxQ-32GB`.
- **`llama-modchip v4.2.0` (`v3.1.1+` min) Throughput & `28.5 GiB` Memory (`16` Zen 5 Cores, `0` GPUs):** Aligned `MaxQ-32GB` achieves `74.55 tok/s` `pp512` and **`11.45–14.29 tok/s` `tg128`** (`26.91–27.44 GiB` warm-cache gate; cold-cache `28.5 GiB` Cgroup v2 verified at **`28.26 GiB` peak (`0.24 GiB` headroom, `pgsteal=0`, `14.58 ± 0.32 tok/s` `RC2`)**; cold `rep 0` `Stockfish-PVS v2` refactoring fallback `12.82 tok/s`), with `blk.48` `NextN` MTP alignment keeping `draft-mtp` synchronized on uncensored outputs.
- **Edition Positioning:** For pure software engineering on 64 GB+ hosts, use Aligned **[`MaxQ-64GB`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-GGUF)**; on 32 GB hosts use Aligned **[`MaxQ-32GB`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF)** by default and `MaxQ-32GB-Abliterated` strictly for opt-in security research, reverse engineering, red-team auditing, and uncensored legal/policy analysis.

---

## Portable `llama-modchip v4.2.0` Linux `x86_64` Binaries (`GLIBC <= 2.30`)

Download statically linked `v4.2.0` binaries (`libstdc++` + `libgomp` static, zero external OpenMP `.so`) from the [GitHub `v4.2.0` Release](https://github.com/synchopate/llama-modchip/releases/tag/v4.2.0) and verify against `SHA256SUMS`:

```text
7037c09f963a510d772704ccce9c23e3613609cac515d812478f572992c13b94  llama-server-modchip-linux-x86_64-avx512
8aac427c55d86fd459eb3265480b330ad10ec9ecd57bca2b6cf7673ccf358900  llama-server-modchip-linux-x86_64-avx2
c42b5a7562310e43f38bc0da49ce717bcf9ba840980ce3aa79bb66c980633f71  llama-cli-modchip-linux-x86_64-avx512
f89d120b992baddc18b1fcd383aae3f46cdc5a82fea24b7a2c8f7888a973d8d3  llama-cli-modchip-linux-x86_64-avx2
9e3863eea061840b843ca96dff3b7c5a2a2fae525e72c67d0c9d97c6a2217d01  llama-modchip-v4.2.0.patch
```

<details>
<summary>Minimum-compatible archival <code>v3.1.1</code> Linux <code>x86_64</code> SHA-256 checksums</summary>

```text
b216b71a2f6939ff9396465a7ba2e8d220473d7a27050da0b87abd4a7bc430a4  llama-server-modchip-linux-x86_64-avx512
e1b90dc9d289aa91a2802db2b2694695663ea862205ab999fb22424d49a3cc47  llama-server-modchip-linux-x86_64-avx2
492b8084cf6cc11eea8317a07cb2f99b7323292036c108b02069a0bae81589ba  llama-cli-modchip-linux-x86_64-avx512
dee9ef216ef9ce106738b4ac78dcee45b1330982bf98eefd02f9258b017f3bfa  llama-cli-modchip-linux-x86_64-avx2
abc54c7960ca1cff00bcd9e0fd9b78f7400cc1f86629492127f8d481245d81b2  llama-modchip-v3.1.patch
```

</details>

- **Safety-Aligned 32 GB Edition:** **[`Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF)**
- **64 GB Universal Standard GGUF Uncensored Sibling:** **[`Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated-GGUF`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated-GGUF)**
- **Engine & CLI Repository:** **[`github.com/synchopate/llama-modchip`](https://github.com/synchopate/llama-modchip)** (`Apache-2.0`; model weights governed by [`qwen-community-1.0`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)).
