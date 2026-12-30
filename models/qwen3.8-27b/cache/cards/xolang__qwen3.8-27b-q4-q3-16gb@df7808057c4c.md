---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - xollm
  - xo
  - qwen3.8
  - qwen3.5
  - mlx
  - 3bit
  - 4bit
  - mtp
  - vulkan
  - metal
  - 16gb-vram
---

# Qwen3.8-27B-Q4-Q3-16GB (`12.52 GiB` Mixed `4-bit / 3-bit` MLX + Bundled MTP)

**`xolang/qwen3.8-27b-q4-q3-16gb`** is a **`12.52 GiB`** text-only, sensitivity-tiered mixed-precision (`4-bit / 3-bit`) MLX repack of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) with a bundled native 1-layer Multi-Token Prediction (`mtp.safetensors`, `K=2`) drafter, engineered to fit **100% inside 16 GB physical VRAM (`0 MiB` host RAM spill)** under Windows 11 / Linux Vulkan GPUs (e.g., RTX 3080 Ti 16GB / 4060 Ti 16GB / 4070 Ti Super / 4080 / 5070 Ti / 5080) and **16–24 GB Apple Silicon Macs**.

> **Runtime Requirement — Requires [`xollm`](https://github.com/xo-lang/llm):**  
> Because this checkpoint combines per-layer **`4-bit` + `3-bit` (`gs=64`) MLX tensors** with a **bundled native 1-layer `mtp.safetensors` (`K=2`) speculative verifier** for both Vulkan (Windows/Linux) and Metal (macOS), run it with **[`xollm`](https://github.com/xo-lang/llm)** rather than stock `llama.cpp` or `mlx-lm`.  
> - **Prebuilt zero-dependency binaries** (`xollm.exe` for Windows `x86_64` Vulkan and `xollm` for macOS `arm64` Metal) are bundled directly inside [`bin/`](bin/).  
> - **Open-source engine & build instructions:** [`https://github.com/xo-lang/llm`](https://github.com/xo-lang/llm)

## Why `12.52 GiB` Matters on `16 GB` Windows 11 GPUs

Standard 4-bit builds of `Qwen3.8-27B` (`15.0–16.4 GiB`) plus `MTP` and KV cache exceed Windows 11's usable `~13.8–14.3 GiB` WDDM VRAM budget, forcing `2–3.5 GiB` of dense layers across the PCIe bus on every token and cutting inference speed in half.

Built with pure-Xo `xollm q35-pack-16gb`, this edition keeps **100% of the model, MTP head, and KV cache locked in physical GDDR6 VRAM** while preserving **`14/15` benchmark accuracy (matching the full `15 GiB` 4-bit model)**:

1. **Vision Tower Stripped (`-878 MiB`):** Removes `model.visual.*` tensors for dedicated text, coding, and reasoning workloads.
2. **Sensitivity-Tiered Mixed Precision (`4-bit` Outer + Attention/GDN, `3-bit` Middle MLPs):**
   - **Full 4-bit MLX (`gs=64`):** Token embeddings, `lm_head`, all `64` GQA attention & Gated DeltaNet (`linear_attn`) layers, and outer MLP layers `0..1` and `62..63`.
   - **Min-MSE 3-bit MLX (`bits=3, gs=64`, `3.5 bpw`, `6 × uint32/group` + BF16 scale/bias):** `180` middle MLP tensors (`layers.2..61` `gate_proj`, `up_proj`, `down_proj`), quantized via per-group golden-section min-MSE search (`RMSE = 0.002084`).
3. **Bundled Native `mtp.safetensors` (`299 MiB`, `K=2`):** Auto-discovered by `xollm` for bit-exact lossless speculative decoding (`n=3` multi-row weight-reuse verify with Gated DeltaNet state checkpoint/rollback).

## Verified Results ([`bench/atlus-h2h`](https://github.com/xo-lang/llm/blob/main/bench/atlus-h2h/main.xo))

| Platform / Check | Result |
| :--- | :--- |
| **On-Disk Footprint** | **`12.52 GiB`** (`12,519 MiB` weights in 3 shards + `299 MiB` `mtp.safetensors`) |
| **Windows Vulkan (`--vram-budget 13.5 --ctx 2048`)** | **`vram = 13,337 MiB`, `host = 0 MiB`** (`100%` physical VRAM fit, `487 MiB` headroom under `13.5 GiB`) |
| **Windows Vulkan MTP (`K=2`) Lossless Parity** | **16/16 bit-exact greedy token parity** vs `XO_Q35_MTP_K=0` |
| **Apple M5 Ultra (`atlus-h2h` 15-Task Suite, 4096 max_tok)** | **`14/15`** (**Coding `5/6`**, **Math `5/5`**, **Facts `4/4`** — matches full `15 GiB` 4-bit!) |

### Benchmark Suite Details
Evaluated greedily (`temperature=0.0`, `max_tokens=4096`) against [`bench/atlus-h2h/main.xo`](https://github.com/xo-lang/llm/blob/main/bench/atlus-h2h/main.xo): `6` compiled & unit-tested Python/Go coding problems (concurrent `go test -race` ring buffer, expression parser, regex matcher, cycle-detecting topological sort, `O(1)` LRU cache, interval merge), `5` competition math problems, and `4` long-tail systems/science fact checks (RFC specs, Linux `io_uring`, TOV limit, Peace of Westphalia).

## Quick Start

### Download from Hugging Face
```bash
hf download xolang/qwen3.8-27b-q4-q3-16gb --local-dir ./qwen3.8-27b-q4-q3-16gb
```

### Windows / Linux (Vulkan, `16 GB` VRAM)
Unzip `qwen3.8-27b-q4-q3-16gb\bin\xollm-windows-amd64.zip` alongside the model folder and double-click `serve-qwen38-16gb.bat`, or run:
```cmd
xollm.exe serve qwen3.8-27b-q4-q3-16gb 0.0.0.0:8080 --vram-budget 13.5
```

### macOS (Apple Silicon, Metal)
```bash
tar -xzf ./qwen3.8-27b-q4-q3-16gb/bin/xollm-darwin-arm64.tar.gz
./darwin-arm64/xollm serve ./qwen3.8-27b-q4-q3-16gb 127.0.0.1:8080
```

Also see the **Xo-Atlas 95B** family on [`https://huggingface.co/xolang`](https://huggingface.co/xolang):
- [`xolang/xo-atlas-95b-a3b-mxfp4`](https://huggingface.co/xolang/xo-atlas-95b-a3b-mxfp4) — Flagship `~50 GiB` full `4-bit OCP MXFP4` (`15/15` @ `149–154 tok/s` on `96 GB` M5 Ultra)
- [`xolang/xo-atlas-95b-a3b-mxfp4-mx2`](https://huggingface.co/xolang/xo-atlas-95b-a3b-mxfp4-mx2) — Portable `35.4 GiB` edition for `48 GB` laptops and `16 GB` VRAM + `32 GB` RAM PCs (`6/6` coding)
- [`xolang/xo-atlas-engram-mx2`](https://huggingface.co/xolang/xo-atlas-engram-mx2) — Optional `51.5 GiB` NVMe-streamed Engram (`11/15 -> 13/15`, `0 MB` swap)

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Derived from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (via [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit)). Engine & benchmark source: [`https://github.com/xo-lang/llm`](https://github.com/xo-lang/llm).
