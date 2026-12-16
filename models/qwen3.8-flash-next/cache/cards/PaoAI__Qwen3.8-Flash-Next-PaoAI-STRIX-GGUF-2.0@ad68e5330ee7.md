---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
language:
- en
tags:
- gguf
- llama.cpp
- quantized
- imatrix
- strix-halo
- gfx1151
- qwen3
- moe
- mixture-of-experts
- speculative-decoding
pretty_name: Qwen3.8-Flash-Next PaoAI STRIX 2.0 (GGUF)
---

# Qwen3.8-Flash-Next-PaoAI-STRIX-GGUF-2.0

**Qwen3.8-Flash-Next 2.0 tuned for AMD Strix Halo (Ryzen AI Max+ 395 / `gfx1151`), ready to run in minutes.**

**`Q4-2.0` (`106.4 GB`)** + its compact shared draft head (**`shared-Q5_K`**, `1.88 GB`, `-54.5%` smaller than standalone `Q8_0`) on one sealed container engine (`podman pull`). Nothing to compile, automatic **NPU + GPU** acceleration (`1,531.8–1,583.7 t/s` prompt reading at `8K` warm, `1,429.0 t/s` at `245K`, up to **`61.6 t/s`** edits), and **`-72.2%` lower divergence** from the 16-bit model than `Q4-1.0` (**Mean KLD `0.0904`**, **`92.05%` same top word**).

- **Model:** `Qwen3.8-Flash-Next` (`180B` MoE / `512` experts, dynamic layer-by-layer precision)
- **Quantization:** **`Q4-2.0`** (`106.4 GB` / `99.13 GiB`) + **`shared-Q5_K`** draft head (`1.88 GB` / `1.75 GiB`) — full **`261,888`-token** context inside `128 GB` unified memory (`98.54 GiB` sustained soak peak) *(Looking for the smaller `78.3 GB` `Q2-1.0` release? See [PaoAI/Qwen3.8-Flash-Next-PaoAI-STRIX-GGUF](https://huggingface.co/PaoAI/Qwen3.8-Flash-Next-PaoAI-STRIX-GGUF).)*
- **Engine:** `ghcr.io/guevae2/paoai-engine:2.0.0` (also supported by `2.3.0`; built-in **NPU + GPU** prompt acceleration + automatic GPU-only fallback + lossless speculative decoding; **open-source MIT:** [github.com/guevae2/paoai-engine](https://github.com/guevae2/paoai-engine/tree/engine-fn2))
- **Brand: PaoAI** · community quant, not affiliated with the Qwen team.

> **Plain-English cheat sheet**
> - **Reading (`pp`):** how fast the model reads your prompt or codebase (tokens/second).
> - **Writing (`tg`):** how fast it streams the answer back to you (tokens/second).
> - **KLD & Same top word:** how close the compressed file stays to the original 16-bit BF16 model (`0` KLD = identical).
> - **Perplexity (`PPL`):** how cleanly the model predicts standard text (`0.0` excess over BF16 = untouched quality).

---

## Quality & Speed at a Glance

### How close is `Q4-2.0` to the original 16-bit model?

*Evaluated on our frozen 5-domain `4 × 4,096`-token BF16 reference suite (`parent-4k.kld`, BF16 `PPL = 2.0809 ± 0.0385`):*

| Check | Original BF16 | `Q4-1.0` *(1.0 reference)* | **`Q4-2.0` (`NPU+GPU` default)** | What this means for you |
|---|---:|---:|---:|---|
| **Mean KLD** (vs BF16) | `0` | `0.3256` | **`0.0904`** (`-72.2%` vs `Q4-1.0`) | Over `3.6×` closer to full precision than `Q4-1.0` *(GPU-only fallback: `0.0936`)* |
| **Perplexity** (`4 × 4,096`) | `2.081` | `2.402` (`+15.44%`) | **`2.134`** (`+2.54%`) | Near-native language & code prediction *(GPU-only fallback: `2.126` / `+2.15%`)* |
| **Same top next-word choice** | `100%` | `84.6%` | **`92.05%`** | Over `9` out of `10` greedy next tokens match 16-bit BF16 *(GPU-only fallback: `91.92%`)* |
| **Speculative sampler check** | — | — | **`0.000000` max drift** (`989` tokens) | Speculative speedup (`PAOAI_PD_VERIFY=1`) does not alter your sampling distribution |
| **Model + drafter footprint** | `329.7 GiB` | `102.8 GB` + `4.14 GB` | **`106.4 GB` + `1.88 GB`** | Fits full `261,888` context inside `128 GB` unified memory (`98.54 GiB` soak peak) |

### Measured Container Speed & Long-Context Scaling (`paoai-engine:2.0.0`, `NPU+GPU` default)

*Measured inside the sealed `paoai-engine:2.0.0-rc2` container on a `128 GB` Strix Halo PC (`iommu=pt`, `PAOAI_CTX=261888`, `Q4-2.0` + `shared-Q5_K`):*

| Test Slice (`261,888` ctx) | Reading (`pp`) | Writing (`tg`) | Draft Acceptance (`alpha`) | Verification |
|---|---:|---:|---:|---|
| **`8K` Coding** | **`1,541.3 t/s`** | **`48.1 t/s`** | `82.6%` | `2.0.0-rc2` Card Suite |
| **`8K` File Edits / Rewrites** | **`1,583.7 t/s`** | **`61.6 t/s`** | `88.5%` | `2.0.0-rc2` Card Suite |
| **`8K` Deep Reasoning (`Thinking-ON`)** | **`1,531.8 t/s`** | **`37.0 t/s`** | `56.1%` | `2.0.0-rc2` Card Suite |
| **`8K` Probabilistic (`temp=0.6`)** | **`1,555.3 t/s`** | `30.7 t/s` | `41.1%` | `0.000000` PD drift |
| **`8K` Prose** *(first cold NPU request)* | `1,113.3 t/s`* | **`38.4 t/s`** | `59.7%` | Includes one-time XRT/`144` weight init |
| **`64K` Exact Needle (`65,472` tok)** | **`1,553.7 t/s`** | **`46.3 t/s`** | `75.0%` | **`PASS`** (`+1.14%` pp vs `GPU-only`) |
| **`128K` Exact Needle (`131,003` tok)** | **`1,528.9 t/s`** | **`49.4 t/s`** | `81.3%` | **`PASS`** (`+3.14%` pp vs `GPU-only`) |
| **`245K` Exact Needle (`245,672` tok)** | **`1,429.0 t/s`** | **`49.2 t/s`** | `81.3%` | **`PASS`** (`+2.60%` pp vs `GPU-only`) |

*\*Startup note: The very first `>= 128`-token request after server boot (`8K Prose` above) pays a one-time XRT arena setup and `144`-weight format conversion (~`1.9 s`). Every subsequent `8K–245K` request reuses those prepared NPU slots at full speed.*

- **Multi-turn & agentic coding stability (`2.0.0-rc2`):** **`29K` `17`-tool call benchmark `16/16 PASS`**, **`2`-slot prefix rewind `PASS`**, exact deterministic math parity (`391*7 = 2737` exact match).
- **Sustained `120 W` 10-minute heat soak (`616.4 s`, `12` × `~65.4K` ctx):** **`1,471.1 t/s` reading**, **`40.0 t/s` writing**, **`0.9971` end/start stability**, peak system RAM **`98.54 GiB`** (`26.39 GiB` free), **`0` thermal throttles**.
- **Engine `2.0.0-rc2` multi-model compatibility (`all 2737 PASS`):** Also verified cleanly on `Qwen3.8-27B Q4-1.1` (`952.0 pp / 41.6 tg`, `NPU init ok`), `FN Q2-1.0` (`997.6 pp / 53.5 tg`), and `FN Q4-1.0` (`1,449.9 pp / 53.6 tg`).

---

## Quick Start: Copy & Paste Setup (`PaoAI Engine 2.0.0`)

One container image + two files in `~/paoai-models`. Follow Steps **0 → 5** once and you are ready to chat or connect your coding agents.

### What you need
- **Hardware:** AMD Strix Halo PC (Ryzen AI Max+ 395 / `gfx1151`) with **`128 GB`** unified memory. *(Using `64 GB` or `32 GB`? See our [Qwen3.8-27B PaoAI STRIX](https://huggingface.co/PaoAI/Qwen3.8-27B-PaoAI-STRIX-GGUF) model.)*
- **OS:** Linux (tested workflow targets **Fedora 44** and **Ubuntu 24.04+**; no Windows build).
- **Free disk:** about **`110 GB`** on a fast NVMe drive (`106.4 GB` model + `1.88 GB` draft head + `~1.1 GB` container image).

### Step 0 — Enable Strix Halo GPU + NPU memory (one time per PC)
Linux caps unified GPU memory and locks out the built-in NPU accelerator unless these 3 kernel settings are active. Check `cat /proc/cmdline` first; if all 3 are already shown and `/etc/security/limits.d/99-paoai-memlock.conf` exists, skip to Step 1.

**Fedora (`128 GB` PC):**
```bash
sudo grubby --update-kernel=ALL --remove-args="amd_iommu=off" \
  --args="iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856"
printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-paoai-memlock.conf
sudo reboot
```

**Ubuntu 24.04+ (`128 GB` PC):**
```bash
sudo apt-get -y install linux-generic-hwe-24.04
sudo mkdir -p /etc/default/grub.d
echo 'GRUB_CMDLINE_LINUX="$GRUB_CMDLINE_LINUX iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856"' | sudo tee /etc/default/grub.d/99-paoai-strix.cfg
printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-paoai-memlock.conf
sudo update-grub
sudo reboot
```

> **Upgrading from our Flash-Next `1.0.0` setup?** Switch `amd_iommu=off` → **`iommu=pt`** while keeping the same GTT/TTM numbers, add `99-paoai-memlock.conf`, and reboot so the container can use NPU + GPU acceleration. If you prefer not to change boot flags right now, the container automatically falls back to GPU-only mode without failing.

### Step 1 — Install Podman and the `hf` download tool (once)

**Fedora:**
```bash
sudo dnf install -y podman python3
```

**Ubuntu / Debian:**
```bash
sudo apt update && sudo apt install -y podman curl python3-venv
```

**Then on both:**
```bash
curl -LsSf https://hf.co/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
```

### Step 2 — Pull the engine (no login required)
```bash
podman pull ghcr.io/guevae2/paoai-engine:2.0.0
```

### Step 3 — Download `Q4-2.0` and the shared draft head (no login required)
```bash
hf download PaoAI/Qwen3.8-Flash-Next-PaoAI-STRIX-GGUF-2.0 \
  Qwen3.8-Flash-Next-PaoAI-STRIX-Q4-2.0.gguf \
  --local-dir ~/paoai-models

hf download PaoAI/Qwen3.8-Flash-Next-PaoAI-STRIX-GGUF-2.0 \
  mtp-Qwen3.8-Flash-Next-shared-Q5_K.gguf \
  --local-dir ~/paoai-models
```

### Step 4 — Start the server
```bash
podman run --rm -it \
  --device /dev/kfd --device /dev/dri --device /dev/accel \
  --group-add keep-groups --ipc=host --ulimit memlock=-1:-1 \
  -v ~/paoai-models:/models:ro,z \
  -p 127.0.0.1:8080:8080 \
  ghcr.io/guevae2/paoai-engine:2.0.0
```

<details markdown="1"><summary>What each flag does (plain English)</summary>

- `--device /dev/kfd --device /dev/dri` — passes the AMD Radeon `gfx1151` GPU into the container.
- `--device /dev/accel` — passes the Ryzen AI XDNA2 NPU into the container for faster prompt reading. *(Omit this flag if your kernel uses `amd_iommu=off`; the engine auto-detects and serves cleanly in GPU-only mode.)*
- `--group-add keep-groups` — keeps your host `video` / `render` device permissions inside rootless Podman.
- `--ipc=host --ulimit memlock=-1:-1` — shared-memory and pinned-buffer settings tested with Strix Halo NPU+GPU execution.
- `-v ~/paoai-models:/models:ro,z` — mounts your model directory read-only (`z` configures SELinux labels automatically on Fedora).
- `-p 127.0.0.1:8080:8080` — exposes the web chat UI and OpenAI API locally on this PC.

</details>

Wait ~40 seconds until the container logs `listening on http://0.0.0.0:8080`.
- **Browser Chat UI:** open **`http://localhost:8080`**
- **OpenAI-compatible API:** **`http://localhost:8080/v1`**
- Stop anytime with **`Ctrl+C`**.

### Step 5 — Quick 10-second sanity test (in a second terminal)
```bash
curl -s --compressed http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 391*7? Reply with only the number."}],"max_tokens":512}'
```
You should see **`2737`**. *(Always keep `--compressed` on `curl` calls — responses are gzip-compressed.)*

---

## Everyday Walkthroughs & Recommended Settings

### 1. Fast Mode (`Thinking-OFF`) vs Deep Mode (`Thinking-ON`)

Both modes work on the same running server with no reload needed. Switch per request or set your default in your client app:

| Mode | Best For | Recommended Sampling | Setting / Toggle |
|---|---|---|---|
| **Fast Default (`Thinking-OFF`)** | Daily chat, fast coding, file edits, tool calls | `temperature: 0.7`, `top_p: 0.8`, `top_k: 20` | Pass `"chat_template_kwargs": {"enable_thinking": false}` (or toggle *Reasoning* off in UI) |
| **Deep Mode (`Thinking-ON`)** | Hard debugging, architecture, multi-step reasoning | `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `min_p: 0.0` | Pass `"chat_template_kwargs": {"enable_thinking": true}` + set `max_tokens >= 32768` |

> **Important tip on `max_tokens`:** When Thinking-ON is active, the thinking trace shares the same `max_tokens` budget as the final answer. Hard prompts can stop mid-thought if your client caps replies at `2048` or `4096`. Set **`max_tokens` to `32,768`** in your app when using Thinking-ON.

### 2. Connect Your Tools in 30 Seconds

#### Open WebUI / AnythingLLM / LibreChat
- **API Type:** OpenAI-compatible
- **Base URL:** `http://127.0.0.1:8080/v1` *(if running Open WebUI inside its own container, use `http://host.containers.internal:8080/v1` or `--network=host`)*
- **API Key:** any non-empty placeholder like `paoai-local` *(or match `-e PAOAI_API_KEY=...`)*
- **Context Length:** `261888`

#### Coding Agents (Cline / Roo Code / Continue / OpenCode)
- **Provider:** OpenAI Compatible
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model ID:** `Qwen3.8-Flash-Next-PaoAI-STRIX-Q4-2.0`
- **Pro tip:** Verified `16/16` across `29K`-token `17`-tool call chains; coding and targeted file edits write at **`48.1–61.6 t/s`** with `~1,541–1,584 t/s` warm reading speed.

#### Python (`openai` SDK)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="paoai-local")

resp = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Write a tiny C++20 SPSC ring buffer."}],
    temperature=0.7,
    top_p=0.8,
    max_tokens=4096,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.content)
```

### 3. Container Environment Settings (`-e NAME=value` before the image name)

| Variable | Default | What it does |
|---|---|---|
| `PAOAI_CTX` | `261888` | Total context window (`prompt + reply`). Set `65536` or `131072` if sharing RAM with other apps |
| `PAOAI_FN2_NPU` | `1` *(`NPU+GPU` default)* | Enables `0x0F + skip-drain` XDNA2 NPU prefill assist; set `0` to force GPU-only mode |
| `PAOAI_GPU_ONLY` | `0` | Set `1` to skip NPU prompt acceleration; also auto-falls back when `/dev/accel`, `iommu=pt`, or `memlock=unlimited` is absent |
| `PAOAI_LOOP_GUARD` | `1` | Ends runaway repetitive thinking loops automatically (`0` disables) |
| `PAOAI_API_KEY` | *(none)* | Require a Bearer API key on `/v1/*` requests |
| `PAOAI_MODEL` | *(auto-detect)* | Filename inside `/models` to serve if you keep multiple `.gguf` files in `~/paoai-models` |
| `PAOAI_PORT` | `8080` | Port inside the container (update `-p 127.0.0.1:PORT:PORT` to match) |
| `PAOAI_CORS_ORIGINS` | `localhost` | Browser origin allowed to call `/v1/*` directly (`*` allows any origin — pair with `PAOAI_API_KEY`) |

### 4. Auto-Start on Boot (Optional `systemd` User Service)
Run `podman generate systemd` or create a user service unit in `~/.config/systemd/user/`, enable linger (`loginctl enable-linger $USER`), and enable the service so your local endpoint starts automatically across reboots.

---

## Health Check, Troubleshooting & Verification

### One-line `paoai doctor` self-check
```bash
podman run --rm \
  --device /dev/kfd --device /dev/dri --device /dev/accel \
  --group-add keep-groups --ulimit memlock=-1:-1 \
  -v ~/paoai-models:/models:ro,z \
  ghcr.io/guevae2/paoai-engine:2.0.0 doctor
```
Prints `PASS` / `WARN` / `FAIL` for your `gfx1151` GPU, unified GTT size, `/dev/accel` NPU + `iommu=pt`, memlock limit, GGUF model, and draft head.

### If something goes wrong

| What you see | How to fix it |
|---|---|
| `hf: command not found` | Run `export PATH="$HOME/.local/bin:$PATH"` or open a fresh terminal |
| `permission denied` on `/dev/kfd` or `/dev/accel` | Add yourself to hardware groups (`sudo usermod -aG render,video $USER`), then log out and back in |
| `FN2 NPU unavailable` or `memlock limit` warning | Expected if `/dev/accel`, `iommu=pt`, or `99-paoai-memlock.conf` is absent — serving falls back to GPU-only automatically, or complete **Step 0** and reboot for full NPU+GPU speed |
| Slow answer streaming (`tg`) on an old/full SSD | Keep `~/paoai-models` on a fast NVMe drive that is not nearly full — the model reads its lookup embedding table during generation via direct I/O |
| `no supported model in /models` | Check `ls ~/paoai-models` and verify the `sha256sum` below; re-run Step 3 if a partial download occurred |
| Plain `curl` returns HTTP `415` or garbled binary | Always add `--compressed` when calling the server with `curl` |

### Verify your downloads (`sha256sum`)
```bash
sha256sum ~/paoai-models/Qwen3.8-Flash-Next-PaoAI-STRIX-Q4-2.0.gguf
# Expected: dfad46a890d7e1a6f786265903344442e62b56930a61536e4a70d3374675f867

sha256sum ~/paoai-models/mtp-Qwen3.8-Flash-Next-shared-Q5_K.gguf
# Expected: ed199f9cb3737e75b2cdf63fc15bc37816bf41bdbbce2df279347fefa53e139c
```
*(Or run `podman run --rm -v ~/paoai-models:/models:ro,z ghcr.io/guevae2/paoai-engine:2.0.0 verify` to check inside the container.)*

### Tested on
- **Clean-room from-zero container verification (`2026-12-04`, `2.0.0-rc2` staging):** **PASS** on fresh rootless **Fedora 44** (`podman 5.8.9`) and **Ubuntu 24.04** (`podman 4.9.3`) executing `doctor`, NPU+GPU & no-`/dev/accel` fallback `--dry-run`, full `106 GB + 1.88 GB` `sha256sum` verification, live `2737` parity, `~861`-token `Q4-2.0` NPU prefill probe (`NPU init ok`, `0` stops, `pending_end 0`), and `Qwen3.8-27B Q4-1.1` NPU probe.
- **Full Container Card Suite & `120 W` Soak (`2.0.0-rc2`):** **`1,553.7 t/s` (`64K`)**, **`1,528.9 t/s` (`128K`)**, **`1,429.0 t/s` (`245K`)**, **`3/3` exact needles (`64K–245K`)**, **`16/16` `29K`-token `17`-tool calls**, **`2/2` prefix rewind**, **`0.000000` PD drift** across `989` tokens, and **`616.4 s` `120 W` soak (`0.9971` stability, `98.54 GiB` peak RAM, `0` throttles)**.

---

<details markdown="1"><summary><b>Inside the Quant (`Dynamic-v3.1`, read from file census)</b></summary>

`Q4-2.0` compresses the `180B` (`1,224`-tensor) BF16 parent using a 5-domain `49,152`-token BF16 importance matrix across all `48` layers:
- **Routed experts (`512` experts/layer):** boundary-protected sensitivity allocation — `ffn_down_exps`: `Q8_0 × 8`, `Q5_1 × 12`, `IQ4_NL × 28` (`0` K-quants, `640`-dim aligned); `ffn_{gate,up}_exps`: `Q5_K × 3`, `Q4_K × 13`, `IQ4_XS × 32`.
- **Attention, GDN, shared expert, embeddings & output head:** kept at `Q8_0` (`F32` on routing gates, norms, `ssm_{a,alpha,beta,conv1d}`, `hc_{attn,ffn}_inject`, `ple_conv1d`; `BF16` on `indexer.{k,q}_proj`).
- **PLE lookup table:** `IQ4_NL × 1`.
- **Shared MTP draft head (`shared-Q5_K`):** shares `token_embd` + `output` from `Q4-2.0` (`32` `blk.48.*` tensors instead of `34`, `-54.5%` smaller than standalone `Q8_0`).

</details>

## License & Notices

- **Base model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) — **Qwen Community License 1.0** (`license: other`, `qwen-community-1.0`, subject to its clause 2 terms), inherited by these quantized files (see `LICENSE`). Community quant by [PaoAI](https://huggingface.co/PaoAI), not affiliated with the Qwen team.
- **Engine:** PaoAI Engine `2.0.0` / `2.3.0` — **MIT open source** at [github.com/guevae2/paoai-engine](https://github.com/guevae2/paoai-engine) (branch [`engine-fn2`](https://github.com/guevae2/paoai-engine/tree/engine-fn2)). Built on `llama.cpp`, `halo-box/strix-llama.cpp`, and `Redline`-inspired retained PM4 dispatch; complete third-party notices included in the repository (`THIRD-PARTY-NOTICES.md`, `NOTICE`) and inside the container.
