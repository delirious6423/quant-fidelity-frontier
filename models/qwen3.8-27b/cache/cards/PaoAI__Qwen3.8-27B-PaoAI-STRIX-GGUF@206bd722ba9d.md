---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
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
- speculative-decoding
pretty_name: Qwen3.8-27B PaoAI STRIX (GGUF)
---

# Qwen3.8-27B-PaoAI-STRIX-GGUF

**Qwen3.8-27B tuned for AMD Strix Halo (Ryzen AI Max+ 395 / `gfx1151`), ready to run in minutes.**

One **`24.64 GB`** file on a single Strix Halo PC + one sealed container engine (`podman pull`). Nothing to compile, no extra draft-head file to hunt down, and the same weights stay faithful to the original 16-bit model (**Mean KLD `0.0825`**, **Perplexity `+0.60%`**).

- **Model:** `Qwen3.8-27B` (dense 27B, 4-bit Strix Halo build)
- **File size:** **`24.64 GB`** (`22.95 GiB`) — fits easily alongside a Linux desktop on `64 GB` or `128 GB` boxes, and even fits `32 GB` Strix Halo configs at everyday context lengths
- **Engine:** `ghcr.io/guevae2/paoai-engine:1.1.0` (also supported by `2.3.0`; built-in prompt acceleration + lossless speculative decoding out of the box; **open-source MIT:** [github.com/guevae2/paoai-engine](https://github.com/guevae2/paoai-engine/tree/engine-27b))
- **Brand: PaoAI** · community quant, not affiliated with the Qwen team.

> **Plain-English cheat sheet**
> - **Reading (`pp`):** how fast the model reads your prompt or codebase (tokens/second).
> - **Writing (`tg`):** how fast it streams the answer back to you (tokens/second).
> - **KLD & Same top word:** how close the compressed file stays to the original 16-bit model (`0` KLD = identical).
> - **Perplexity (`PPL`):** how well the model predicts standard English text (`wikitext-2`; lower is better).

---

## Quality & Speed at a Glance

### How close is it to the original model?

| Check | Original F16 | **Qwen3.8-27B PaoAI STRIX (`Q4`)** | What this means for you |
|---|---:|---:|---|
| **Mean KLD** (`32` chunks vs F16) | `0` | **`0.0825`** (`± 0.0018`) | Very small drift from full precision |
| **Perplexity** (`wikitext-2`, `32` chunks) | `6.407` | **`6.445`** (`+0.60%`) | Virtually untouched language quality |
| **Same top next-word choice** | `100%` | **`89.0%`** (`88.98%`) | Almost 9 out of 10 greedy next tokens match F16 |
| **Speculative sampler check** | — | **`0.000000` max drift** (`1,461` tokens) | Speculative speedup does not alter your sampling probabilities |
| **File size on disk** | `52.1 GiB` | **`24.64 GB`** (`22.95 GiB`) | Fits comfortably in unified memory with huge KV context room |

### Context Decay Curve (`4K` → `8K` → `32K` → `64K` → `128K`)

*Measured on one Strix Halo PC (`128 GB`, `iommu=pt`, `PAOAI_CTX=73728` for `4K–64K` and `139264` for `128K` inside `paoai-engine:1.1.0`, `temp=1.0`, Thinking-OFF; `NPU + GPU`). Coding and structured edits accelerate automatically out of the box.*

| Context Depth | Reading (`pp`, prompt) | Writing (`tg` — Prose) | Writing (`tg` — Coding) | Writing (`tg` — Edits / Rewrites) | Status |
|---|---:|---:|---:|---:|---|
| **`4K`** | **`1,003 t/s`** (`954–1,003`) | **`23.1 t/s`** | **`36.2 t/s`** | **`69.0 t/s`** | Measured (`1.1.0`) |
| **`8K`** | **`993 t/s`** (`976–993`) | **`23.3 t/s`** | **`38.4 t/s`** | **`53.5 t/s`** | Measured (`1.1.0`) |
| **`32K`** | **`854 t/s`** (`819–854`) | **`21.3 t/s`** | **`29.2 t/s`** | **`57.6 t/s`** | Measured (`1.1.0`) |
| **`64K`** | **`683 t/s`** (`680–683`) | **`17.3 t/s`** | **`28.1 t/s`** | **`51.8 t/s`** | Measured (`1.1.0`) |
| **`128K`** | **`524 t/s`** (`508–524`) | **`16.5 t/s`** | **`23.5 t/s`** | **`39.5 t/s`** | Measured (`1.1.0`) |

- **`64K` exact needle check (`63,841` prompt tokens, `temp=0`):** **`PASS`** (`685.5 t/s` reading, `28.2 t/s` writing).
- **`128K` exact needle check (`128,019` prompt tokens, `temp=0`):** **`PASS`** (`512.0 t/s` reading, `32.6 t/s` writing).
- **Dual-mode Thinking-ON check (`temp=1.0`):** **`27.4 t/s`** (`finish=stop` clean).
- **`Flash-Next 1.0` backward compatibility under `iommu=pt` (`1.1.0`):** `FN Q2-1.0` **`1,516 t/s` `pp` / `60.6 t/s` `tg`** (`8K` coding), `FN Q4-1.0` **`1,611 t/s` `pp` / `55.5 t/s` `tg`** (`FN` banner `draft head: yes` verified live, `0`-diff runtime args).

---

## Quick Start: Copy & Paste Setup (`PaoAI Engine 1.1.0`)

One container image + one model file. Follow Steps **0 → 5** once and you are ready to chat or connect your coding tools.

### What you need
- **Hardware:** AMD Strix Halo PC (Ryzen AI Max+ 395 / `gfx1151`), **`32 GB+`** unified memory (`64 GB` or `128 GB` recommended for `32K–256K` contexts).
- **OS:** Linux (tested workflow targets **Fedora 44** and **Ubuntu 24.04+**; no Windows build).
- **Free disk:** about **`27 GB`** (`24.64 GB` model + `~1.5 GB` container image).

### Step 0 — Enable Strix Halo GPU + NPU memory (one time per PC)

Linux caps unified GPU memory and locks out the built-in NPU accelerator unless these 3 kernel settings are active. Check `cat /proc/cmdline` first; if all 3 are already shown, skip to Step 1.

**Fedora (128 GB PC):**
```bash
sudo grubby --update-kernel=ALL --remove-args="amd_iommu=off" \
  --args="iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856"
printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-paoai-memlock.conf
sudo reboot
```

**Ubuntu 24.04+ (128 GB PC):**
```bash
sudo apt-get -y install linux-generic-hwe-24.04
sudo mkdir -p /etc/default/grub.d
echo 'GRUB_CMDLINE_LINUX="$GRUB_CMDLINE_LINUX iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856"' | sudo tee /etc/default/grub.d/99-paoai-strix.cfg
printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-paoai-memlock.conf
sudo update-grub
sudo reboot
```

*(The `99-paoai-memlock.conf` line lets rootless Podman unlock full NPU prompt acceleration; if skipped, the engine automatically falls back to GPU-only mode cleanly.)*

> **Upgrading from our Flash-Next `1.0.0` card?** Notice the change from `amd_iommu=off` → **`iommu=pt`**. Keep the same GTT/TTM numbers, switch that one flag to `iommu=pt`, and reboot — that turns on `/dev/accel/accel0` (the NPU) for `~950–1,050 t/s` prompt reading while staying compatible with `Flash-Next`. If you prefer not to change boot flags right now, the container still runs on GPU alone (see `PAOAI_GPU_ONLY=1` below).

<details markdown="1"><summary><b>Using a 64 GB or 32 GB Strix Halo PC?</b> (click for matching GTT / TTM numbers)</summary>

| Total System RAM | GPU Ceiling | `amdgpu.gttsize` | `ttm.pages_limit` | Recommended Max Context (`PAOAI_CTX`) |
|---|---:|---:|---:|---:|
| **`128 GB`** | `124 GiB` | `126976` | `32505856` | `65,536` – `262,144` |
| **`64 GB`** | `56 GiB` | `57344` | `14680064` | `32,768` – `131,072` |
| **`32 GB`** | `28 GiB` | `28672` | `7340032` | `8,192` – `16,384` *(add `-e PAOAI_GPU_ONLY=1` if NPU headroom is tight)* |

</details>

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
podman pull ghcr.io/guevae2/paoai-engine:1.1.0
```

### Step 3 — Download the model (one single file, no login required)
```bash
hf download PaoAI/Qwen3.8-27B-PaoAI-STRIX-GGUF \
  Qwen3.8-27B-PaoAI-STRIX-Q4-1.1.gguf \
  --local-dir ~/paoai-models
```
*(No separate draft-head download is needed — speculative drafting is already built into this file and the engine.)*

### Step 4 — Start the server
```bash
podman run --rm -it \
  --device /dev/kfd --device /dev/dri --device /dev/accel \
  --group-add keep-groups --ipc=host --ulimit memlock=-1:-1 \
  -v ~/paoai-models:/models:ro,z \
  -p 127.0.0.1:8080:8080 \
  ghcr.io/guevae2/paoai-engine:1.1.0
```

<details markdown="1"><summary>What each flag does (plain English)</summary>

- `--device /dev/kfd --device /dev/dri` — passes the AMD Radeon GPU into the container.
- `--device /dev/accel` — passes the Ryzen AI NPU into the container for fast prompt reading. *(If your kernel uses `amd_iommu=off` and `/dev/accel` does not exist yet, omit `--device /dev/accel` and add `-e PAOAI_GPU_ONLY=1` before the image name.)*
- `--group-add keep-groups` — keeps your host user's `video` / `render` device permissions inside rootless Podman.
- `--ipc=host --ulimit memlock=-1:-1` — shared memory and pinned-buffer limits tested with the Strix Halo runtime.
- `-v ~/paoai-models:/models:ro,z` — mounts your model folder read-only (`z` fixes SELinux labels automatically on Fedora).
- `-p 127.0.0.1:8080:8080` — exposes the web chat & OpenAI API only on this PC.

</details>

Wait ~15–30 seconds until you see `listening on http://0.0.0.0:8080`.
- **Browser Chat UI:** open **`http://localhost:8080`**
- **OpenAI-compatible API:** **`http://localhost:8080/v1`**
- Stop anytime with **`Ctrl+C`**.

### Step 5 — Quick 10-second sanity test (in a second terminal)
```bash
curl -s --compressed http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 391*7? Reply with only the number."}],"max_tokens":512}'
```
You should see **`2737`**. *(Always keep `--compressed` on `curl` tests — the server sends gzip-compressed replies.)*

---

## Everyday Walkthroughs & Recommended Settings

### 1. Fast Mode (Thinking-OFF) vs Deep Mode (Thinking-ON)

This single model supports **both** modes on the same running server — no reload needed. Switch per request or set your default in your client app:

| Mode | Best For | Recommended Sampling | Setting / Toggle |
|---|---|---|---|
| **Fast Default (`Thinking-OFF`)** | Daily chat, quick coding, file edits, low latency | `temperature: 0.7`, `top_p: 0.8`, `top_k: 20` | Pass `"chat_template_kwargs": {"enable_thinking": false}` (or turn *Reasoning* off in UI) |
| **Deep Mode (`Thinking-ON`)** | Hard debugging, architecture, multi-step math & planning | `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `min_p: 0.0` | Pass `"chat_template_kwargs": {"enable_thinking": true}` + set `max_tokens >= 16384` |

> **Important tip on `max_tokens`:** When Thinking-ON is active, the thinking trace shares the same `max_tokens` budget as the final answer. If your app defaults to `max_tokens: 2048` or `4096`, hard questions can stop mid-thought before printing an answer. Set **`max_tokens` to `16,384`–`32,768`** in your client when using Thinking-ON, or tune `-e PAOAI_REASONING_BUDGET=3000` (default engine cap is `1500`–`6000`).

### 2. Connect Your Tools in 30 Seconds

#### Open WebUI / AnythingLLM / LibreChat
- **API Type:** OpenAI-compatible
- **Base URL:** `http://127.0.0.1:8080/v1` (if Open WebUI runs inside its own container, use `http://host.containers.internal:8080/v1` or `--network=host`)
- **API Key:** any non-empty placeholder like `paoai-local` (or match `-e PAOAI_API_KEY=...`)
- **Context / Max Tokens:** set client context to match `PAOAI_CTX` (default `65536` or `131072`) and `max_tokens >= 16384`

#### Coding Agents (Cline / Roo Code / Continue / OpenCode)
- **Provider:** OpenAI Compatible
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model ID:** `Qwen3.8-27B-PaoAI-STRIX-Q4-1.1`
- **Pro tip:** Long-file edits and targeted diffs run **at `52–69 t/s` across `4K–64K` (and `39.5 t/s` at `128K`)** automatically with zero extra setup. Keep Thinking-OFF for snappy IDE edits and turn Thinking-ON only for hard root-cause debugging.

#### Python (`openai` SDK)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="paoai-local")

# Fast daily / coding mode (Thinking-OFF)
resp = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Write a tiny thread-safe ring buffer in Python."}],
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
| `PAOAI_CTX` | `65536` *(on 64–128 GB)* | Total context window (`prompt + reply`). Set `PAOAI_CTX=262144` on dedicated `128 GB` boxes, or `PAOAI_CTX=16384` on `32 GB` desktops |
| `PAOAI_REASONING_BUDGET` | `6000` *(or `-1` unlimited)* | Caps thinking tokens when Thinking-ON is requested so a hard prompt always wraps up with an answer |
| `PAOAI_GPU_ONLY` | `0` | Set `1` to disable NPU prompt acceleration (useful if your host boots `amd_iommu=off` without `/dev/accel`) |
| `PAOAI_API_KEY` | *(none)* | Require a Bearer API key on `/v1/*` requests |
| `PAOAI_MODEL` | *(auto-detect)* | Filename inside `/models` to serve if you keep more than one `.gguf` in `~/paoai-models` |
| `PAOAI_PORT` | `8080` | Port inside the container (update `-p 127.0.0.1:PORT:PORT` to match) |
| `PAOAI_CORS_ORIGINS` | `localhost` | Browser origin allowed to call `/v1/*` directly (`*` allows all origins — pair with `PAOAI_API_KEY` if you do) |

### 4. Auto-Start on Boot (Optional `systemd` User Service)
Want the model always ready on `localhost:8080` when you log in? Run `podman generate systemd` or create `~/.config/systemd/user/paoai-27b.service`, enable linger (`loginctl enable-linger $USER`), and start it — Podman restarts it cleanly on reboot without tying up your terminal.

---

## Health Check, Troubleshooting & Verification

### One-line `paoai doctor` self-check
```bash
podman run --rm \
  --device /dev/kfd --device /dev/dri --device /dev/accel \
  --group-add keep-groups \
  -v ~/paoai-models:/models:ro,z \
  ghcr.io/guevae2/paoai-engine:1.1.0 doctor
```
Prints `PASS` / `WARN` / `FAIL` for your `gfx1151` GPU, unified GTT size, `/dev/accel` NPU + `iommu=pt`, memlock limit, and GGUF file check.

### If something goes wrong

| What you see | How to fix it |
|---|---|
| `hf: command not found` | Run `export PATH="$HOME/.local/bin:$PATH"` or open a fresh terminal |
| `permission denied` on `/dev/kfd` or `/dev/accel` | Add yourself to hardware groups (`sudo usermod -aG render,video $USER`), then log out and back in |
| `statvfs /dev/accel: no such file` or `doctor` warns `amd_iommu=off` | Either follow **Step 0** to switch `amd_iommu=off` → `iommu=pt` and reboot, **or** drop `--device /dev/accel` and add `-e PAOAI_GPU_ONLY=1` |
| `no supported model in /models` | Check `ls ~/paoai-models` and verify the `sha256sum` below; re-run Step 3 if a partial download occurred |
| Download stopped halfway (`Killed` or dropped Wi-Fi) | Re-run Step 3; check `~/paoai-models/.cache/huggingface/download/` for leftover `.incomplete` files if disk looks full |
| Plain `curl` returns HTTP `415` or garbled binary | Always add `--compressed` when calling the server from `curl` |

### Verify your download (`sha256sum`)
```bash
sha256sum ~/paoai-models/Qwen3.8-27B-PaoAI-STRIX-Q4-1.1.gguf
# Expected: 2939b5741b04cf52a9feb570fff060f54ad30be8d48e4c4b10e9236f8d7aeecb
```
*(Or run `podman run ... ghcr.io/guevae2/paoai-engine:1.1.0 verify` to check inside the container.)*

### Tested on
- **Clean-room from-zero container test (`2026-12-03`):** **PASS** on fresh **Fedora 44** (`podman 5.8.9`) and **Ubuntu 24.04** (`podman 4.9.3`) executing Steps 1–5 verbatim against public `ghcr.io/guevae2/paoai-engine:1.1.0` (`NPU+GPU` `init ok`, `2737 PASS`, `paoai doctor` `no FAIL`, `sha256sum` verified).
- **Context decay & needle verification (`paoai-engine:1.1.0`):** Verified on Strix Halo (`128 GB`, `iommu=pt`) across `4K–128K` context decay + `64K` & `128K` exact needles (`PASS`) + `Flash-Next Q2-1.0`/`Q4-1.0` backward compat (`PASS`).

---

## License & Notices

- **Base model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — **Apache License 2.0** (`apache-2.0`), inherited by this quantized file (see `LICENSE`). Community quant by [PaoAI](https://huggingface.co/PaoAI), not affiliated with the Qwen team.
- **Engine:** PaoAI Engine `1.1.0` / `2.3.0` — **MIT open source** at [github.com/guevae2/paoai-engine](https://github.com/guevae2/paoai-engine) (branch [`engine-27b`](https://github.com/guevae2/paoai-engine/tree/engine-27b)). Built on `llama.cpp`, `halo-box/strix-llama.cpp`, and `ROCmFPX`; complete third-party notices included in the repository (`THIRD-PARTY-NOTICES.md`, `NOTICE`) and inside the container.
