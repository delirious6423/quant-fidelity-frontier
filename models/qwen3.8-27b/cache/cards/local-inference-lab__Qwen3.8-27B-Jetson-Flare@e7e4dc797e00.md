---
base_model:
- prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- Qwen/Qwen3.8-27B
base_model_relation: quantized
license: apache-2.0
pipeline_tag: text-generation
tags:
- flare
- hyperflare
- jetson
- orin
- ga10b
- sm87
- ternary
- ptq1_0
- mtp
- speculative-decoding
- hybrid-attention
---

# Qwen3.8-27B Jetson Flare (`Ternary-Bonsai-2.5-27B`)

> **Experimental preview.** This repository provides an experimental prepared
> [Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios)
> runtime core for **NVIDIA Jetson Orin (`SM87` / `ga10b`)**. It bundles
> pre-packed weights, compiled SM87 CUDA kernels, and captured CUDA graphs for
> native Rust serving without Python or runtime compilation. These files require
> Flare and cannot be loaded directly by Transformers, vLLM, SGLang, or
> llama.cpp.

## Model provenance

1. **Base model — [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)**
   (Apache 2.0): 27B hybrid-attention causal language model combining 48 Gated
   DeltaNet (GDN) linear-attention layers and 16 grouped-query full-attention
   layers (248,320 vocabulary, 262,144 maximum context length).
2. **Ternary quantization & MTP draft head — [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)**
   (`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, Apache 2.0) by
   [Prism ML](https://prismml.com): quantizes the 27B trunk into exact ternary
   (`{-1, 0, +1}`) group-128 (`PTQ1_0`) weights in a blockwise 1024-wide
   Walsh–Hadamard basis (~1.76 effective bits/weight including FP16 scales),
   paired with a single-layer `Q4_0` Multi-Token Prediction (MTP) draft head
   (`blk.64`) for speculative decoding.
3. **Flare `ga10b` runtime core (this repository, `ga10b` revision)**:
   Prepared on Jetson AGX Orin (`SM87`) with the experimental recipe and custom
   SM87 CUDA kernels in
   [`local-inference-lab/hyperflare-jetson-recipes`](https://github.com/local-inference-lab/hyperflare-jetson-recipes).
   This core is **text-only** (vision tower omitted) and uses a two-plane packed
   FP8 E4M3 KV cache (`128` tokens/page, `4.25 MiB/page`), `64`-token prefill
   chunks, concurrency `1`, and adaptive MTP speculative verification up to 4
   draft tokens (`widths 1..5`).

## Prepared core specifications

| Property | Value |
|---|---|
| Target architecture / revision | NVIDIA Jetson Orin (`SM87` / `ga10b`), single GPU (`tp1`) |
| Served model name | `Ternary-Bonsai-2.5-27B` |
| Fixed loaded footprint | `~5.84 GiB` (weights, compiled kernels, captured CUDA graphs, workspaces) |
| KV cache geometry | Two-plane packed FP8 E4M3 (`trunk_kv` + `draft_kv`), `128` tokens/page (`4.25 MiB/page`) |
| GDN continuation state | `~79.3 MiB` (`80 MiB` VMM-aligned) per active row / borrowed snapshot |
| Max concurrency | `1` |
| Prefill chunk size | `64` tokens |
| Speculative decoding | MTP draft head, adaptive verification widths `1, 2, 3, 4, 5` (up to 4 drafts/round) |
| Sampling defaults | `temperature=1.0` (`0.7–1.0`), `top_p=0.95` (`0.8–0.95`), `top_k=20`, `presence_penalty=0.0` (`0–2`) |
| Tested hardware | Jetson AGX Orin 64 GB, Jetson Orin Nano Super 8 GB |

## 1. Install `flare` (`flare-linux-arm64.tgz`)

Download `flare-linux-arm64.tgz` (`v0.4.1` or later, which adds `ga10b` platform
detection, adaptive integrated-SoC executor parking, and reserve-free explicit
`--memory-limit`) from
[NVIDIA/hyperflare-inference Releases](https://github.com/NVIDIA/hyperflare-inference/releases):

```sh
# Install runtime library dependencies required by the arm64 release binary
sudo apt-get update
sudo apt-get install -y libibverbs1 ibverbs-providers

# Download and extract the latest arm64 Linux release
curl -fLO https://github.com/NVIDIA/hyperflare-inference/releases/latest/download/flare-linux-arm64.tgz
tar -xzf flare-linux-arm64.tgz

# Install the binary (or run ./flare/flare directly)
sudo install -m 0755 flare/flare /usr/local/bin/flare
flare --version
```

> **Note on Ubuntu 22.04 / JetPack 6 (`glibc 2.35`):** The GitHub release
> `flare-linux-arm64.tgz` archive is built on Ubuntu 24.04 (`glibc >= 2.39`).
> If `flare --version` reports a missing `GLIBC_2.39` symbol on a JetPack 6
> (Ubuntu 22.04) host, build `flare` from source on the Jetson (or another
> Ubuntu 22.04 `aarch64` host) from
> [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference)
> tag `v0.4.1` or later:
>
> ```sh
> cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare
> ```

## 2. Slim down memory on 8 GB Jetson Orin Nano

The loaded core occupies `~5.84 GiB` plus `160 MiB` for two GDN execution rows
before KV cache allocation. On an **8 GB Jetson Orin Nano Super**, a stock
JetPack desktop image does not leave enough free memory for practical KV cache
capacity, and Tegra's default `nvmap` kernel page pool silently retains up to
`~951 MiB` outside `/proc/meminfo`'s `MemAvailable` after a GPU process exits.

Follow the
**[Low-Memory Setup Guide for Jetson Orin (8 GB)](https://github.com/local-inference-lab/hyperflare-jetson-recipes/blob/main/docs/jetson-low-memory.md)**
to bring an 8 GB Jetson Orin Nano Super to `~7,330 MiB` (`7.16 GiB`) idle
`MemAvailable` (`7,668 MiB` `MemTotal`):

- Boot headless (`multi-user.target`) and trim background services / `journald`
- Disable and drain Tegra's `nvmap` page pool after boot via a systemd unit (`+~951 MiB` kept available across runs)
- Collapse JetPack's 6 per-CPU `zram` devices into a single `/dev/zram0` (`~19 MiB` saved under swap)
- Shrink `swiotlb` (`swiotlb=2048`, `+60.7 MiB` `MemTotal`) and bound `cma=48M` in `/boot/extlinux/extlinux.conf`
- Lock MAXN Super GPU/EMC clocks while keeping the CPU governor on `schedutil`

On **Jetson AGX Orin (32 GB / 64 GB)**, OS slimming is optional.

## 3. Download and run

On a Jetson Orin, `flare` automatically selects the `ga10b` revision:

### Jetson AGX Orin (32 GB / 64 GB)

```sh
flare run local-inference-lab/Qwen3.8-27B-Jetson-Flare \
  --host 127.0.0.1 \
  --port 8000 \
  --mtp-draft-tokens 4
```

### Jetson Orin Nano Super (8 GB)

Drop Linux page caches immediately before launch, then pass an explicit
`--memory-limit` (`--memory-limit -64M` for safety margin, or
`--memory-limit 1.0` to allocate up to the OS floor with cold OS pages spilling
to `/dev/zram0`):

```sh
sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null

flare run local-inference-lab/Qwen3.8-27B-Jetson-Flare \
  --revision ga10b \
  --host 127.0.0.1 \
  --port 8000 \
  --memory-limit 1.0 \
  --mtp-draft-tokens 4
```

On first run, Flare displays the publisher identity (`local-inference-lab`) and
prompts to accept execution. To pre-download without starting the server, run
`flare download local-inference-lab/Qwen3.8-27B-Jetson-Flare --revision ga10b`.

Once running, query the OpenAI-compatible API:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ternary-Bonsai-2.5-27B",
    "messages": [{"role": "user", "content": "Explain how CUDA graphs reduce launch overhead."}],
    "max_tokens": 256
  }'
```

Stop Flare with `Ctrl-C` or `SIGTERM` so in-flight CUDA graph replay drains
cleanly before releasing GPU memory.

## Reproduction and source

- **Runtime**: [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (`v0.4.1+`)
- **Experimental Jetson recipe & SM87 kernels**: [`local-inference-lab/hyperflare-jetson-recipes`](https://github.com/local-inference-lab/hyperflare-jetson-recipes)
- **8 GB Orin low-memory guide**: [`docs/jetson-low-memory.md`](https://github.com/local-inference-lab/hyperflare-jetson-recipes/blob/main/docs/jetson-low-memory.md)

## License

Apache License 2.0 (inherited from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)
and [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)).
