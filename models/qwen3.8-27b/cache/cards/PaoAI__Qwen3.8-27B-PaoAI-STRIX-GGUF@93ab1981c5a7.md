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

**Qwen3.8-27B tuned for AMD Strix Halo (Ryzen AI Max+ 395 / `gfx1151`), ready to run in minutes on `paoai-engine:2.6.0`.**

One **`24.64 GB`** model file on a single Strix Halo PC + one sealed container engine (`podman pull ghcr.io/guevae2/paoai-engine:2.6.0`). Nothing to compile, lossless built-in MTP drafting out of the box (plus optional **`dspine-27b-iq4nl.gguf`** parallel drafter for up to **`118.5 t/s`** edits and **`+17–62%`** faster coding), opt-in **`PaoAI-RadixKV`** SSD KV-cache resume, an embedded **WebUI** at `http://127.0.0.1:8080`, and the same weights stay faithful to the original 16-bit model (**Mean KLD `0.0825`**, **Perplexity `+0.60%`**).

- **Model:** `Qwen3.8-27B` (dense 27B, 4-bit Strix Halo build)
- **File size:** **`24.64 GB`** (`22.95 GiB`) — fits easily alongside a Linux desktop on `64 GB` or `128 GB` boxes, and even fits `32 GB` Strix Halo configs at everyday context lengths
- **Optional Drafter (`2.6.0`):** **`dspine-27b-iq4nl.gguf`** (`1.57 GB` / `1.47 GiB`, Apache-2.0) — auto-detected by `paoai` for lossless `DSpine-b16` parallel speculative decoding (`+15.4%` 12-task geomean, `+35%–119%` on edits, `+17%–62%` on coding); omit it and `paoai` automatically uses the built-in `draft-mtp` head
- **Engine:** `ghcr.io/guevae2/paoai-engine:2.6.0` (built-in **NPU + GPU** prompt acceleration + automatic GPU-only fallback + lossless speculative decoding + opt-in **PaoAI-RadixKV** + embedded **WebUI** + out-of-the-box OpenAI/Hermes `reasoning_effort="high"`; **open-source MIT:** [github.com/guevae2/paoai-engine](https://github.com/guevae2/paoai-engine))
- **Brand: PaoAI** · community quant, not affiliated with the Qwen team.

> **Plain-English cheat sheet**
> - **Reading (`pp`):** how fast the model reads your prompt or codebase (tokens/second).
> - **Writing (`tg`):** how fast it streams the answer back to you (tokens/second).
> - **KLD & Same top word:** how close the compressed file stays to the original 16-bit model (`0` KLD = identical).
> - **Perplexity (`PPL`):** how well the model predicts standard English text (`wikitext-2`; lower is better).

---

## What's New in Engine `2.6.0`

- **Optional `DSpine-b16` Parallel Drafter (`dspine-27b-iq4nl.gguf`, `1.57 GB`):** Drop it into `~/paoai-models` alongside `Qwen3.8-27B-PaoAI-STRIX-Q4-1.1.gguf` and `paoai` activates it automatically (`PAOAI_DRAFTER=auto`, fallback to built-in `draft-mtp` if absent). Verified on public `Q4-1.1` at sustained `120 W` STAPM (`F16` KV, `0.000000` KLD drift, `100%` `PAOAI_PD_VERIFY=1` lossless): **`+15.41%` 12-task geomean** (`8K +31.02%`: code-edit `+92.28%` `101.1 t/s`, code-gen `+53.43%` `73.0 t/s`, math `+35.49%` `48.1 t/s`, prose-nothink `+13.44%` `35.7 t/s`; `64K +6.21%`, `128K +4.38%`), and up to **`118.5 t/s`** `4K` / **`117.0 t/s`** `8K` / **`63.3 t/s`** `128K` file edits (`temp=1.0`).
- **Opt-In `PaoAI-RadixKV` SSD KV-Cache Resume (`-v ~/paoai-cache:/cache:z`):** Persists `4K` KV pages and cutpoints to NVMe (`~2.11 GB/s` cold restore, `100%` SHA-256 parity), includes **`1.70×` cutpoint-only fast rollback** (`214.0 vs 364.9 ms`), 3-layer `DSpine-v1` restore sync, and automatically sets `--cache-ram 0` & `--ctx-checkpoints 4` when active (saving `~7–8 GiB` host RAM).
- **Embedded Built-In WebUI & OpenAI/Hermes Compatibility:** Native gzip WebUI served directly at **`http://127.0.0.1:8080`** with zero extra flags; OpenAI/Hermes **`reasoning_effort="high"`** automatically remaps `"high" → "xhigh"` on the Qwen3.8 chat template (`HTTP 200 OK` out of the box), and unsupported media cleanly returns `HTTP 400 invalid_request_error`.
- **NPU + GPU vs. GPU-Only:** Booting with `iommu=pt` + `--device /dev/accel` delivers **`+32–43%` faster prompt reading (`pp`)** on `27B` (`~954–1,003 t/s` at `4K–8K` and `683 t/s` at `64K` vs `~704–713 t/s` and `568 t/s` GPU-only) with **`0` writing (`tg`) penalty**. If you boot `amd_iommu=off` or omit `--device /dev/accel`, the engine falls back to GPU-only automatically. *(For comparison on `Flash-Next 2.0`, NPU adds `+1.3–3.1%` `pp` with `+0.45%` `tg`.)*

---

## Quality & Speed at a Glance

### How close is it to the original model?

| Check | Original F16 | **Qwen3.8-27B PaoAI STRIX (`Q4`)** | What this means for you |
|---|---:|---:|---|
| **Mean KLD** (`32` chunks vs F16) | `0` | **`0.0825`** (`± 0.0018`) | Very small drift from full precision (`0.000000` delta on `:2.6.0`) |
| **Perplexity** (`wikitext-2`, `32` chunks) | `6.407` | **`6.445`** (`+0.60%`) | Virtually untouched language quality |
| **Same top next-word choice** | `100%` | **`89.0%`** (`88.98%`) | Almost 9 out of 10 greedy next tokens match F16 |
| **Speculative sampler check** | — | **`0.000000` max drift** (`3,917/3,917` tokens) | Speculative speedup (`MTP` or `DSpine`) does not alter your sampling probabilities |
| **File size on disk** | `52.1 GiB` | **`24.64 GB`** (`22.95 GiB`) | Fits comfortably in unified memory with huge KV context room (`+1.57 GB` with optional `DSpine`) |

### Engine `2.6.0` + Optional `DSpine-b16` Context Curve (`4K → 128K`, Public `Q4-1.1`)

*Measured on `128 GB` Strix Halo (`gfx1151`, sustained `120 W` STAPM, `F16` KV, `temp=1.0` Thinking-OFF, GPU-only `pp` shown; adding `iommu=pt` + NPU lifts `pp` `+32–43%` with `0` `tg` penalty; `Δ` vs `:1.1.0` built-in MTP `n=5`):*

| Context Depth | Reading (`pp`, GPU-only) | Writing (`tg` — Prose) | Writing (`tg` — Coding) | Writing (`tg` — Edits / Rewrites) | `2.6.0` `DSpine` Gain vs `1.1.0` MTP |
|---|---:|---:|---:|---:|---|
| **`4K`** | `704–713 t/s` *(NPU: `~954–1,003`)* | `22.0 t/s` | `33.3 t/s` | **`118.5 t/s`** | **Edit `+71.8%`** |
| **`8K`** | `709–713 t/s` *(NPU: `~976–993`)* | `21.9 t/s` | **`45.1 t/s`** | **`117.0 t/s`** | **Edit `+118.6%` · Code `+17.3%`** |
| **`32K`** | `651 t/s` *(NPU: `~819–854`)* | `20.8 t/s` | **`47.2 t/s`** | **`80.8 t/s`** | **Code `+61.6%` · Edit `+40.2%`** |
| **`64K`** | `568 t/s` *(NPU: `~680–683`)* | **`19.6 t/s`** | **`34.7 t/s`** | **`69.9 t/s`** | **Edit `+35.0%` · Code `+23.6%` · Prose `+13.4%`** |
| **`128K`** | `449 t/s` *(NPU: `~508–524`)* | `15.6 t/s` | **`37.1 t/s`** | **`63.3 t/s`** | **Edit `+60.2%` · Code `+57.9%`** |

- **`8K` interactive (`temp=0.8`, `DSpine-b16`):** Code **`53.4 t/s`**, Edit **`111.2 t/s`**, Thinking **`31.0 t/s`**.
- **Exact needles (`temp=0`, `DSpine-b16`):** `64K` **`35.1 t/s`** (`+24.4%` vs `:1.1.0`), `128K` **`32.5 t/s`**, dual-mode Thinking-ON **`30.0 t/s`**, `PAOAI_PD_VERIFY=1` **`500/500`** `0.000000` error, `2737` exact parity, `-np 2` coherent.

### Baseline Context Decay Curve (`4K → 128K`, Built-In MTP Only, `NPU + GPU`)

*Measured on `128 GB` Strix Halo (`iommu=pt`, `PAOAI_CTX=73728` for `4K–64K` and `139264` for `128K` inside `paoai-engine:1.1.0`, `temp=1.0`, Thinking-OFF; `NPU + GPU`, zero extra draft file; `:2.6.0` retains `±0.07%` bit-exact zero-regression parity on built-in MTP):*

| Context Depth | Reading (`pp`, `NPU+GPU`) | Writing (`tg` — Prose) | Writing (`tg` — Coding) | Writing (`tg` — Edits / Rewrites) | Status |
|---|---:|---:|---:|---:|---|
| **`4K`** | **`1,003 t/s`** (`954–1,003`) | **`23.1 t/s`** | **`36.2 t/s`** | **`69.0 t/s`** | Measured (`1.1.0` MTP) |
| **`8K`** | **`993 t/s`** (`976–993`) | **`23.3 t/s`** | **`38.4 t/s`** | **`53.5 t/s`** | Measured (`1.1.0` MTP) |
| **`32K`** | **`854 t/s`** (`819–854`) | **`21.3 t/s`** | **`29.2 t/s`** | **`57.6 t/s`** | Measured (`1.1.0` MTP) |
| **`64K`** | **`683 t/s`** (`680–683`) | **`17.3 t/s`** | **`28.1 t/s`** | **`51.8 t/s`** | Measured (`1.1.0` MTP) |
| **`128K`** | **`524 t/s`** (`508–524`) | **`16.5 t/s`** | **`23.5 t/s`** | **`39.5 t/s`** | Measured (`1.1.0` MTP) |

- **`64K` exact needle check (`63,841` prompt tokens, `temp=0`):** **`PASS`** (`685.5 t/s` reading, `28.2 t/s` writing).
- **`128K` exact needle check (`128,019` prompt tokens, `temp=0`):** **`PASS`** (`512.0 t/s` reading, `32.6 t/s` writing).

---

## Quick Start: Copy & Paste Setup (`PaoAI Engine 2.6.0`)

One container image + one model file (+ optional `dspine-27b-iq4nl.gguf` drafter). Follow Steps **0 → 5** once and you are ready to chat or connect your coding tools.

### What you need
- **Hardware:** AMD Strix Halo PC (Ryzen AI Max+ 395 / `gfx1151`), **`32 GB+`** unified memory (`64 GB` or `128 GB` recommended for `32K–256K` contexts).
- **OS:** Linux (tested workflow targets **Fedora 44** and **Ubuntu 24.04+**; no Windows build).
- **Free disk:** about **`27 GB`** (`24.64 GB` model + `~1.5 GB` container image; add `1.57 GB` for optional `DSpine` and optional SSD space for `PaoAI-RadixKV`).

### Step 0 — Enable Strix Halo GPU + NPU memory (one time per PC)

Linux caps unified GPU memory and locks out the built-in NPU accelerator unless these kernel settings are active. Check `cat /proc/cmdline` first; if `iommu=pt` and `ttm.pages_limit=...` are already shown and `/etc/security/limits.d/99-paoai-memlock.conf` exists, skip to Step 1.

**Fedora (128 GB PC):**
```bash
sudo grubby --update-kernel=ALL --remove-args="amd_iommu=off amdgpu.gttsize" \
  --args="iommu=pt ttm.pages_limit=32505856"
printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-paoai-memlock.conf
sudo reboot
```

**Ubuntu 24.04+ (128 GB PC):**
```bash
sudo apt-get -y install linux-generic-hwe-24.04
sudo mkdir -p /etc/default/grub.d
echo 'GRUB_CMDLINE_LINUX="$GRUB_CMDLINE_LINUX iommu=pt ttm.pages_limit=32505856"' | sudo tee /etc/default/grub.d/99-paoai-strix.cfg
printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-paoai-memlock.conf
sudo update-grub
sudo reboot
```

*(The `99-paoai-memlock.conf` line lets rootless Podman unlock full NPU prompt acceleration; if skipped or if your host boots `amd_iommu=off`, the engine automatically falls back to GPU-only mode cleanly.)*

<details markdown="1"><summary><b>Using a 64 GB or 32 GB Strix Halo PC?</b> (click for matching TTM numbers)</summary>

| Total System RAM | GPU Ceiling | `ttm.pages_limit` | Recommended Max Context (`PAOAI_CTX`) |
|---|---:|---:|---:|
| **`128 GB`** | `124 GiB` | `32505856` | `65,536` – `262,144` |
| **`64 GB`** | `56 GiB` | `14680064` | `32,768` – `131,072` |
| **`32 GB`** | `28 GiB` | `7340032` | `8,192` – `16,384` *(add `-e PAOAI_GPU_ONLY=1` if NPU headroom is tight)* |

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
podman pull ghcr.io/guevae2/paoai-engine:2.6.0
```

### Step 3 — Download the model (and optional `DSpine-b16` drafter, no login required)
```bash
# Required base model (built-in MTP works with zero extra download):
hf download PaoAI/Qwen3.8-27B-PaoAI-STRIX-GGUF \
  Qwen3.8-27B-PaoAI-STRIX-Q4-1.1.gguf \
  --local-dir ~/paoai-models

# Optional (recommended on 64–128 GB): DSpine-b16 parallel drafter (+1.57 GB, auto-detected by paoai):
hf download PaoAI/Qwen3.8-27B-PaoAI-STRIX-GGUF \
  dspine-27b-iq4nl.gguf \
  --local-dir ~/paoai-models
```
*(If you skip `dspine-27b-iq4nl.gguf`, `paoai` automatically falls back to the built-in `draft-mtp` head with zero extra flags.)*

### Step 4 — Start the server
```bash
mkdir -p ~/paoai-cache

podman run --rm -it \
  --device /dev/kfd --device /dev/dri --device /dev/accel \
  --group-add keep-groups --ipc=host --ulimit memlock=-1:-1 \
  -v ~/paoai-models:/models:ro,z \
  -v ~/paoai-cache:/cache:z \
  -p 127.0.0.1:8080:8080 \
  ghcr.io/guevae2/paoai-engine:2.6.0
```

<details markdown="1"><summary>What each flag does (plain English)</summary>

- `--device /dev/kfd --device /dev/dri` — passes the AMD Radeon GPU into the container.
- `--device /dev/accel` — passes the Ryzen AI NPU into the container for `+32–43%` faster prompt reading with `0` `tg` penalty. *(If your kernel uses `amd_iommu=off` and `/dev/accel` does not exist, omit `--device /dev/accel` and add `-e PAOAI_GPU_ONLY=1`.)*
- `--group-add keep-groups` — keeps your host user's `video` / `render` device permissions inside rootless Podman.
- `--ipc=host --ulimit memlock=-1:-1` — shared memory and pinned-buffer limits tested with the Strix Halo runtime.
- `-v ~/paoai-models:/models:ro,z` — mounts your model folder read-only (`z` fixes SELinux labels automatically on Fedora).
- `-v ~/paoai-cache:/cache:z` — **opt-in `PaoAI-RadixKV`** SSD KV-cache resume (`64 GB` default cap via `PAOAI_RADIX_MAX_GB`; omit this mount or pass `-e PAOAI_RADIX_CACHE=0` to disable). When active, the engine automatically sets `--cache-ram 0` and `--ctx-checkpoints 4` to save `~7–8 GiB` host RAM.
- `-p 127.0.0.1:8080:8080` — exposes the built-in WebUI and OpenAI API only on this PC.

</details>

Wait ~15–30 seconds until you see `listening on http://0.0.0.0:8080`.
- **Built-in WebUI:** open **`http://127.0.0.1:8080`** (embedded gzip WebUI, zero extra setup)
- **OpenAI-compatible API:** **`http://127.0.0.1:8080/v1`**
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
| **Deep Mode (`Thinking-ON`)** | Hard debugging, architecture, multi-step math & planning | `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `min_p: 0.0` | Pass `"reasoning_effort": "high"` (auto-maps to `"xhigh"` in `:2.6.0`) or `"chat_template_kwargs": {"enable_thinking": true}` + `max_tokens >= 16384` |

> **Important tip on `max_tokens`:** When Thinking-ON is active, the thinking trace shares the same `max_tokens` budget as the final answer. If your app defaults to `max_tokens: 2048` or `4096`, hard questions can stop mid-thought before printing an answer. Set **`max_tokens` to `16,384`–`32,768`** in your client when using Thinking-ON, or tune `-e PAOAI_REASONING_BUDGET=3000` (default engine cap is `1500`–`6000`).

### 2. Connect Your Tools in 30 Seconds

#### Open WebUI / AnythingLLM / LibreChat / Hermes
- **API Type:** OpenAI-compatible
- **Base URL:** `http://127.0.0.1:8080/v1` (if Open WebUI runs inside its own container, use `http://host.containers.internal:8080/v1` or `--network=host`)
- **API Key:** any non-empty placeholder like `paoai-local` (or match `-e PAOAI_API_KEY=...`)
- **Reasoning Effort:** Standard OpenAI/Hermes `"reasoning_effort": "high"` works out of the box on `:2.6.0` (automatically maps `"high" → "xhigh"` on Qwen3.8 templates with `HTTP 200 OK`).
- **Context / Max Tokens:** set client context to match `PAOAI_CTX` (default `65536` or `131072`) and `max_tokens >= 16384`.

#### Coding Agents (Cline / Roo Code / Continue / OpenCode)
- **Provider:** OpenAI Compatible
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model ID:** `Qwen3.8-27B-PaoAI-STRIX-Q4-1.1`
- **Pro tip:** With optional `dspine-27b-iq4nl.gguf`, file edits run up to **`117–118.5 t/s` at `4K–8K`** and **`63.3–80.8 t/s` at `32K–128K`**, while mounting `-v ~/paoai-cache:/cache:z` resumes long repo prefixes directly from NVMe SSD across restarts.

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
| `PAOAI_DRAFTER` | `auto` | Auto-uses `dspine-27b-iq4nl.gguf` if present, else built-in `draft-mtp`; override with `dspine`, `mtp`, or `none` |
| `PAOAI_RADIX_CACHE` | `auto` *(on when `/cache` is writable)* | Opt-in `PaoAI-RadixKV` SSD KV-cache resume (`-v ~/paoai-cache:/cache:z`); set `0` to disable |
| `PAOAI_RADIX_MAX_GB` | `64` | Maximum SSD budget in GiB for `PaoAI-RadixKV` |
| `PAOAI_CTX` | `65536` *(on 64–128 GB)* | Total context window (`prompt + reply`). Set `PAOAI_CTX=262144` on dedicated `128 GB` boxes, or `PAOAI_CTX=16384` on `32 GB` desktops |
| `PAOAI_REASONING_BUDGET` | `6000` *(or `-1` unlimited)* | Caps thinking tokens when Thinking-ON is requested so a hard prompt always wraps up with an answer |
| `PAOAI_GPU_ONLY` | `0` | Set `1` to disable NPU prompt acceleration (useful if your host boots `amd_iommu=off` without `/dev/accel`) |
| `PAOAI_API_KEY` | *(none)* | Require a Bearer API key on `/v1/*` requests |
| `PAOAI_MODEL` | *(auto-detect)* | Filename inside `/models` to serve if you keep more than one `.gguf` in `~/paoai-models` |
| `PAOAI_PORT` | `8080` | Port inside the container (update `-p 127.0.0.1:PORT:PORT` to match) |
| `PAOAI_CORS_ORIGINS` | `localhost` | Browser origin allowed to call `/v1/*` directly (`*` allows all origins — pair with `PAOAI_API_KEY` if you do) |

### 4. Auto-Start on Boot (Optional `systemd` User Service)
Want the model always ready on `http://127.0.0.1:8080` when you log in? Run `podman generate systemd` or create `~/.config/systemd/user/paoai-27b.service`, enable linger (`loginctl enable-linger $USER`), and start it — Podman restarts it cleanly on reboot without tying up your terminal.

---

## Health Check, Troubleshooting & Verification

### One-line `paoai doctor` self-check
```bash
podman run --rm \
  --device /dev/kfd --device /dev/dri --device /dev/accel \
  --group-add keep-groups \
  -v ~/paoai-models:/models:ro,z \
  -v ~/paoai-cache:/cache:z \
  ghcr.io/guevae2/paoai-engine:2.6.0 doctor
```
Prints `PASS` / `WARN` / `FAIL` for your `gfx1151` GPU, unified memory limit, `/dev/accel` NPU + `iommu=pt`, memlock limit, `PaoAI-RadixKV` `/cache` readiness, and GGUF file check.

### If something goes wrong

| What you see | How to fix it |
|---|---|
| `hf: command not found` | Run `export PATH="$HOME/.local/bin:$PATH"` or open a fresh terminal |
| `permission denied` on `/dev/kfd` or `/dev/accel` | Add yourself to hardware groups (`sudo usermod -aG render,video $USER`), then log out and back in |
| `statvfs /dev/accel: no such file` or `doctor` warns `amd_iommu=off` | Either follow **Step 0** to switch `amd_iommu=off` → `iommu=pt` and reboot, **or** drop `--device /dev/accel` and add `-e PAOAI_GPU_ONLY=1` |
| `no supported model in /models` | Check `ls ~/paoai-models` and verify the `sha256sum` below; re-run Step 3 if a partial download occurred |
| Download stopped halfway (`Killed` or dropped Wi-Fi) | Re-run Step 3; check `~/paoai-models/.cache/huggingface/download/` for leftover `.incomplete` files if disk looks full |
| Plain `curl` returns HTTP `415` or garbled binary | Always add `--compressed` when calling the server from `curl` |

### Verify your downloads (`sha256sum` / `paoai verify`)

| File | Bytes | Expected `sha256` |
|---|---:|---|
| `Qwen3.8-27B-PaoAI-STRIX-Q4-1.1.gguf` | `24,639,907,552` | `2939b5741b04cf52a9feb570fff060f54ad30be8d48e4c4b10e9236f8d7aeecb` |
| `dspine-27b-iq4nl.gguf` *(optional drafter)* | `1,574,758,560` | `ce0161cba42278bcdebd82b39f50a3c7dd4659d85dc361bfc6250f3023399342` |

```bash
sha256sum ~/paoai-models/Qwen3.8-27B-PaoAI-STRIX-Q4-1.1.gguf
# Expected: 2939b5741b04cf52a9feb570fff060f54ad30be8d48e4c4b10e9236f8d7aeecb

sha256sum ~/paoai-models/dspine-27b-iq4nl.gguf
# Expected: ce0161cba42278bcdebd82b39f50a3c7dd4659d85dc361bfc6250f3023399342
```
*(Or run `podman run --rm -v ~/paoai-models:/models:ro,z ghcr.io/guevae2/paoai-engine:2.6.0 verify` to check inside the container.)*

---

## License & Notices

- **Base model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — **Apache License 2.0** (`apache-2.0`), inherited by this quantized file (see [LICENSE](LICENSE)). Community quant by [PaoAI](https://huggingface.co/PaoAI), not affiliated with the Qwen team.
- **Optional `DSpine-b16` drafter:** `dspine-27b-iq4nl.gguf` (`1,574,758,560 B`, `sha256: ce0161cba42278bcdebd82b39f50a3c7dd4659d85dc361bfc6250f3023399342`) is a GGUF conversion of [tencent/Qwen3.8-27B-DSpine-b16](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) licensed under the **Apache License 2.0** (see [DSPINE_LICENSE](DSPINE_LICENSE) and [DSPINE_NOTICE](DSPINE_NOTICE)).
- **Engine:** PaoAI Engine `2.6.0` — **MIT open source** at [github.com/guevae2/paoai-engine](https://github.com/guevae2/paoai-engine) (branch [`engine-27b`](https://github.com/guevae2/paoai-engine/tree/engine-27b)). Built on `llama.cpp`, `halo-box/strix-llama.cpp`, and `ROCmFPX`; complete third-party notices included in the repository (`THIRD-PARTY-NOTICES.md`, `NOTICE`) and inside the container.
