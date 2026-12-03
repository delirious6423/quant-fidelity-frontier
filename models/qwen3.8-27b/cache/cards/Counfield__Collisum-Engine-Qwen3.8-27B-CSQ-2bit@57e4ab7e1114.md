---
language:
  - en
  - tr
license: other
license_name: base-model-license
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - qwen
  - qwen3
  - quantized
  - csq
  - collisum-shell-quantization
  - collisum-engine
  - 2-bit
  - 8gb-vram
  - edge-ai
  - rust
  - cuda
  - turkish
  - english
model-index:
  - name: Collisum-Engine-Qwen3.8-27B-CSQ-2bit
    results:
      - task:
          type: multiple-choice
          name: 1:1 Fair Benchmark (MMLU-200)
        dataset:
          type: custom
          name: MMLU-200 Stratified 1:1 Suite (BF16 vs CSQ)
        metrics:
          - type: accuracy
            name: Accuracy (CSQ)
            value: 78.5
          - type: accuracy
            name: Retention vs Original BF16 (82.50%)
            value: 95.15
      - task:
          type: multiple-choice
          name: 1:1 Fair Benchmark (ARC-Challenge-200)
        dataset:
          type: custom
          name: ARC-Challenge-200 1:1 Suite (BF16 vs CSQ)
        metrics:
          - type: accuracy
            name: Accuracy (CSQ)
            value: 94.5
          - type: accuracy
            name: Retention vs Original BF16 (96.50%)
            value: 97.93
      - task:
          type: multiple-choice
          name: 1:1 Fair Benchmark (Combined MC-400)
        dataset:
          type: custom
          name: Combined MC-400 1:1 Suite (MMLU-200 + ARC-Challenge-200)
        metrics:
          - type: accuracy
            name: Accuracy (CSQ)
            value: 86.5
          - type: accuracy
            name: Retention vs Original BF16 (89.50%)
            value: 96.65
      - task:
          type: text-generation
          name: Held-Out Language Modeling (16x512)
        dataset:
          type: custom
          name: Held-Out Bilingual TR/EN Evaluation (16x512)
        metrics:
          - type: perplexity
            name: Turkish Held-Out Perplexity (8x512)
            value: 5.4643
          - type: perplexity
            name: English Held-Out Perplexity (8x512)
            value: 11.0417
          - type: perplexity
            name: Combined Held-Out Perplexity (16x512)
            value: 7.7676
---

# Counfield/Collisum-Engine-Qwen3.8-27B-CSQ-2bit

**A 27.78-Billion-Parameter Foundation Model Compressed with CSQ (`Collisum Shell Quantization`) for Single 8 GB GPUs (`5.54–6.21 GiB` Peak VRAM, `96.65%` Combined MC-400 Retention vs Original BF16) — Now with a Zero-PyTorch Rust + NVRTC/CUDA Inference Engine & OpenAI SSE Server**

Compressed from **`Qwen/Qwen3.8-27B`** (`55.56 GB BF16`) using **CSQ (`Collisum Shell Quantization`)**, the proprietary low-bit compression method of **[Collisum Engine](https://counfield.com)** by **Counfield**.

| Property | Value | Notes |
| :--- | :--- | :--- |
| **Model Repository** | **`Counfield/Collisum-Engine-Qwen3.8-27B-CSQ-2bit`** | Official Counfield release |
| **Base Model** | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | `27.78B` parameters · `64` layers (`48` linear attention + `16` full attention) |
| **Quantization Method** | **`CSQ` (`Collisum Shell Quantization`)** | Proprietary low-bit compression by Collisum Engine |
| **Original Footprint (`BF16`)** | `55.56 GB` (`51.74 GiB`) | `18` safetensors shards |
| **Quantized Checkpoint Size** | **`9.79 GB` (`9.12 GiB`, `~2.82 bpw` total)** | `2.0-bit` CSQ core linear weights + higher-precision full-attention (`Q3`), `lm_head` (`Q4`), and `FP16` embeddings on disk (`~5.7×` smaller than `BF16`) |
| **Measured Peak GPU VRAM** | **`5.54–6.21 GiB`** | `5.54 GiB` eval · `5.69–6.21 GiB` in Rust+CUDA `csq-infer` (`RTX 2060 SUPER 8 GB`) |
| **Cold Load Time** | **`6.3–7.3 s`** | VRAM-aware loader on a single `8 GB` GPU (zero OOM) |
| **Combined MC-400 Retention** | **`96.65%`** (`86.50%` vs `89.50%`) | `92.0%` exact choice agreement (`368 / 400`) with original `BF16`; held-out PPL `+22.5%` (`6.34 → 7.77`) |
| **Rust+CUDA `csq-infer` Speed** | **`1.9–3.05 tok/s`** (`PCIe 3.0 ×4` w/ desktop) | **`61.3 ms/tok`** pure GPU-layer compute (`~16 tok/s` GPU compute ceiling; `25–33 tok/s` prefill) |
| **Bounded $O(1)$ KV-Cache** | **`65.1 MiB` fixed (`--kv-window 2048`)** | StreamingLLM `Attention Sink (4) + Sliding Window (2048)` INT8 ring buffer — bounded VRAM (recall limited to 4 sink + 2048 recent tokens, **not** unlimited-context recall) |

---

## Quickstart 1 — Zero-PyTorch Rust + NVRTC/CUDA Engine (`rust_infer/`, Recommended)

This repository includes **`rust_infer/`**, a standalone, **100% read-only decode-only Rust + NVRTC/CUDA inference engine** (`libcuda.so` + `libnvrtc.so`, zero PyTorch, zero Python runtime, zero CUDA Toolkit headers required):

- **Fused SM75+ CUDA C++ Kernels (compiled via NVRTC at startup):**
  - Block-256 Walsh-Hadamard `rht_h256_f16`, native `HFMA2` `csq_matvec_f16` / `csq_matmul_f16` with shared LUT and branchless sign-bit flips, `q3_matvec_f16` (full-attention), `q4_matvec_f16_to_f32` (`lm_head`), fused `conv1d_silu_f16` + `gated_deltanet_f32` (`1.4 ms` total across all 48 linear-attention layers!), and fused `sdpa_gated_i8`.
- **Bounded $O(1)$ Streaming KV-Cache (`--kv-window 2048`):**
  - Fixed **`Attention Sink (first 4 tokens) + Sliding Window (last 2048 tokens)`** symmetric INT8 ring buffer with exact cache-position RoPE (`65.1 MiB` constant VRAM across all 16 full-attention layers). This prevents KV-cache OOM during long sessions; note that full-attention recall is strictly bounded to the 4 sink tokens + 2048 recent tokens (standard StreamingLLM window, **not** unlimited-context recall).
- **VRAM-Aware Placement & Async Double-Buffering:**
  - Automatically pins as many layers as free VRAM permits (`up to 64/64 + lm_head` on a clean 8 GB GPU; `57–62/64` alongside an active desktop compositor) and overlaps pinned-host streaming on a dedicated CUDA copy stream.
- **Built-in OpenAI-Compatible HTTP + SSE Streaming Server (`--serve`):**
  - Ready for **OpenCode**, `curl`, and standard OpenAI SDK clients (`/v1/models`, `/v1/chat/completions` with `stream: true`).

### Build & Run (`csq-infer`)

```bash
# 1. Download the repository locally
hf download Counfield/Collisum-Engine-Qwen3.8-27B-CSQ-2bit --local-dir ./Collisum-Engine-Qwen3.8-27B-CSQ-2bit
cd Collisum-Engine-Qwen3.8-27B-CSQ-2bit

# 2. Build the zero-PyTorch native binary (~3.9 MB)
cd rust_infer && cargo build --release && cd ..

# 3. Single-shot prompt (deterministic temp=0.0)
./rust_infer/target/release/csq-infer \
  --model-dir . --temp 0.0 --max-tokens 128 \
  --prompt "Write a clean Python function to detect a cycle in a directed graph using DFS."

# 4. Interactive terminal chat (O(1) Sink-4 + 2048 sliding KV window)
./rust_infer/target/release/csq-infer --model-dir . --kv-window 2048

# 5. OpenAI-compatible SSE streaming server (OpenCode-ready)
./rust_infer/target/release/csq-infer --model-dir . --serve 127.0.0.1:8088
```

> **Runtime Note:** `csq-infer` loads `libcuda.so.1` from the NVIDIA driver and dynamically searches for `libnvrtc.so.13` / `libnvrtc.so.12` / `libnvrtc.so` in standard CUDA paths, `LD_LIBRARY_PATH`, or `$NVRTC_PATH`.

### OpenCode / OpenAI Client Integration (`--serve 127.0.0.1:8088`)

Test live SSE streaming with `curl`:

```bash
curl -N http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Collisum-Engine-Qwen3.8-27B-CSQ-2bit",
    "stream": true,
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Fotosentez nedir? Kısaca açıkla."}]
  }'
```

Configure **OpenCode** (`opencode.json` / provider config) against the local server:

```json
{
  "provider": {
    "csq-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Collisum CSQ Local (RTX 8GB)",
      "options": {
        "baseURL": "http://127.0.0.1:8088/v1",
        "apiKey": "local"
      },
      "models": {
        "Collisum-Engine-Qwen3.8-27B-CSQ-2bit": {
          "name": "Qwen3.8-27B CSQ-2bit (Rust+CUDA)"
        }
      }
    }
  }
}
```

### Measured Rust+CUDA Performance (`RTX 2060 SUPER 8 GB`)

| Engine | GPU Layers (w/ Desktop) | KV-Cache Memory | Prefill | Decode Throughput | Peak Alloc VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Python + PyTorch + Triton (`chat_qwen27b_csq.py`) | `58 / 64` | Growing FP16 | `~36 tok/s` | `1.43 tok/s` | `6.09 GiB` |
| **Rust + NVRTC/CUDA (`rust_infer/`, `PCIe 3.0 ×4`)** | **`57–62 / 64`** | **`65.1 MiB` fixed $O(1)$ (`Sink-4+Win-2048`)** | **`25–33.5 tok/s`** | **`1.9–3.05 tok/s`** *(up to `~16 tok/s` pure GPU compute)* | **`5.69–6.21 GiB`** |

---

## Quickstart 2 — Standalone Python Read-Only Runner

The repository also includes the original self-contained Python **read-only decode/inference runner** (`chat_qwen27b_csq.py` + `csq_infer_kernels.py`). No proprietary Collisum Engine source code or compression tooling is included.

```bash
pip install torch triton safetensors tokenizers

# Interactive terminal chat on a single 8 GB GPU
python3 chat_qwen27b_csq.py --model-dir .

# Single-shot prompt
python3 chat_qwen27b_csq.py --model-dir . --prompt "Fotosentez nedir ve canlılar için neden önemlidir? Kısaca Türkçe açıkla."
```

---

## Official 1:1 Benchmark Comparison (`Original BF16` vs `CSQ`)

Evaluated under protocol `1:1_fair_eval_v1` using identical prompts, identical choice tokens (`" A"`, `" B"`, `" C"`, `" D"`), and identical held-out bilingual sequences against bit-exact original **`Qwen/Qwen3.8-27B` (`BF16`, `55.56 GB`)**.

| Benchmark | Original `BF16` (`55.56 GB`) | `Collisum-Engine-Qwen3.8-27B-CSQ-2bit` (`5.54–6.09 GiB` VRAM) | Retention / Comparison | Exact Agreement |
| :--- | :---: | :---: | :---: | :---: |
| **`MMLU-200`** | `82.50%` (`165 / 200`) | **`78.50%`** (`157 / 200`) | **`95.15%` retention** (`-4.0 pp`) | `88.0%` (`176 / 200`) |
| **`ARC-Challenge-200`** | `96.50%` (`193 / 200`) | **`94.50%`** (`189 / 200`) | **`97.93%` retention** (`-2.0 pp`) | `96.0%` (`192 / 200`) |
| **`Combined MC-400`** | **`89.50%`** (`358 / 400`) | **`86.50%`** (`346 / 400`) | **`96.65%` retention** (`-3.0 pp`) | **`92.0%`** (`368 / 400`) |
| **Held-Out PPL — TR (`8×512`)** | `4.62` (`4.6157`) | **`5.46`** (`5.4643`) | `4.62 → 5.46` | — |
| **Held-Out PPL — EN (`8×512`)** | `8.71` (`8.7148`) | **`11.04`** (`11.0417`) | `8.71 → 11.04` | — |
| **Held-Out PPL — Combined (`16×512`)** | `6.34` (`6.3423`) | **`7.77`** (`7.7676`) | `6.34 → 7.77` | — |
| **Memory Envelope** | `55.56 GB` (`BF16`) | **`5.54–6.21 GiB` VRAM** (`9.79 GB` disk) | **`~9.0–10.0×` VRAM reduction** | — |

### `MMLU-200` Category Breakdown (`1:1`)

| Category (`n = 50` each) | Original `BF16` | `Qwen3.8-27B-CSQ-2bit` | Retention | Exact Agreement |
| :--- | :---: | :---: | :---: | :---: |
| **STEM** | `76.00%` (`38 / 50`) | `70.00%` (`35 / 50`) | `92.11%` | `82.0%` (`41 / 50`) |
| **Humanities** | `86.00%` (`43 / 50`) | `84.00%` (`42 / 50`) | `97.67%` | `92.0%` (`46 / 50`) |
| **Social Sciences** | `88.00%` (`44 / 50`) | `84.00%` (`42 / 50`) | `95.45%` | `92.0%` (`46 / 50`) |
| **Other** | `80.00%` (`40 / 50`) | `76.00%` (`38 / 50`) | `95.00%` | `86.0%` (`43 / 50`) |

> **Audit Provenance (`1:1_fair_eval_v1`):**
> - Evaluation suite SHA-256: `1025153aade1ce1e0f115541dc1d386dc84e9f9c162f285b76db004b24b58ccf`
> - Held-out perplexity suite SHA-256: `ad0dd28c33a1e77202e6b5341719a4e5b4d4be2b6efaa589d2992e1adb35e0e7`

### Limitations & Ongoing Benchmarks

- **Effective Bitrate (`~2.82 bpw` on disk):** Core linear-attention blocks use `2.0-bit` CSQ weights, while full-attention projections (`Q3`), `lm_head` (`Q4`), norms, and `FP16` token embeddings remain at higher precision, resulting in a `9.12 GiB` (`~2.82 bpw`) checkpoint on disk (`5.54–6.21 GiB` active VRAM on an 8 GB GPU).
- **Perplexity Degradation:** Held-out perplexity increases by `+18.4%` (TR: `4.62 → 5.46`), `+26.7%` (EN: `8.71 → 11.04`), and `+22.5%` combined (`6.34 → 7.77`) relative to `BF16`.
- **KV-Cache Scope:** The `--kv-window 2048` mode uses StreamingLLM (`Attention Sink 4 + Sliding Window 2048`) to keep KV-cache VRAM strictly constant at `65.1 MiB` without OOM. **This is NOT unlimited-context recall** — full-attention layers only attend to the 4 sink tokens and the most recent 2048 tokens (while the 48 linear-attention `GatedDeltaNet` layers maintain recurrent state).
- **Upcoming 1:1 Quant & Reasoning Comparisons:** The current evaluation compares against original `BF16` on multiple-choice (`MMLU-200`, `ARC-Challenge-200`) and held-out perplexity. Direct 1:1 comparisons against `llama.cpp` `IQ2_XS` / `Q2_K` / `Q4_K_M`, `Qwen 9B Q5`, and multi-step reasoning benchmarks (`GSM8K`, `HumanEval`) are currently in progress and will be published here once verified.

---

## Compression & Deployment Envelope

`Counfield/Collisum-Engine-Qwen3.8-27B-CSQ-2bit` uses **CSQ (`Collisum Shell Quantization`)** with sensitivity-aware mixed precision across layers and projections to keep a `27.78B`-parameter model inside an `8 GB` consumer GPU budget:

- **Core Transformer Blocks:** Compressed with **CSQ (`Collisum Shell Quantization`)** for minimal quantization distortion at extreme low bitrates.
- **Sensitivity-Preserving Mixed Precision:** Higher-precision allocations on full-attention projections (`16 / 64` layers), output head (`lm_head`), and CPU memory-mapped `FP16` token embeddings preserve long-range reasoning and token fidelity while staying strictly under `8 GB` VRAM.
- **VRAM-Aware Smart Loader + $O(1)$ Streaming KV-Cache:** Automatically places up to `62–64 / 64` layers on GPU within an `8 GB` VRAM budget, holds full-attention KV memory strictly constant at `65.1 MiB` (`Attention Sink 4 + Sliding Window 2048`), and streams remaining weights cleanly from pinned host RAM with zero out-of-memory failures.

---

## Hardware Requirements

| Resource | Minimum Requirement | Verified Reference System |
| :--- | :--- | :--- |
| **GPU** | `8 GB VRAM` CUDA-compatible GPU (SM75+) | `NVIDIA GeForce RTX 2060 SUPER (8 GB)` |
| **Peak VRAM Used** | `5.54–6.21 GiB` | `5.54 GiB` (eval) · `5.69–6.21 GiB` (`csq-infer` Rust+CUDA) |
| **System RAM** | `16 GB` recommended | `16+ GB` (hosts `FP16` embeddings & overflow layers) |
| **Disk Space** | `10 GB` free | `9.79 GB` (`9.12 GiB`) quantized checkpoint |
| **Software (Rust+CUDA)** | Rust `cargo`, NVIDIA driver (`libcuda.so.1`), `libnvrtc.so` | Included `rust_infer/` (zero PyTorch, OpenAI SSE server) |
| **Software (Python)** | Python `3.10+`, PyTorch (CUDA), `triton`, `safetensors`, `tokenizers` | Included `chat_qwen27b_csq.py` + `csq_infer_kernels.py` |

---

## Deterministic Sanity Checks (`temp = 0.0`, Non-Benchmark)

> **Note:** The following are basic deterministic generation smoke tests (`temp = 0.0`, `1.00` `unique_trigram_ratio`, zero repetition collapse) used to verify checkpoint integrity on a single `RTX 2060 SUPER (8 GB)` — **not** reasoning benchmarks. See the `1:1` evaluation section above for quantitative metrics.

| # | Sanity Check Category | Prompt Tokens | Generated Tokens | Prefill | Throughput (PyTorch) | Result |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **A** | Turkish Scientific Explanation | `57` | `141` | `1.54 s` | `1.41 tok/s` | **PASS** |
| **B** | Executable Python Code (`is_prime`) | `60` | `60` | `1.48 s` | `1.43 tok/s` | **PASS (`exec` verified)** |
| **C** | Turkish 3-to-1 Summarization | `168` | `69` | `2.59 s` | `1.44 tok/s` | **PASS** |
| **D** | Two-Turn Secret Memory Recall | `93` / `28` | `8` / `24` | `1.80 s` / `1.23 s` | `1.43` / `1.44 tok/s` | **PASS** |

### Verbatim Sanity-Check Outputs

<details>
<summary><strong>Check A — Turkish Scientific Explanation (141 tokens, PASS)</strong></summary>

**Prompt:** `Fotosentez nedir ve canlılar için neden önemlidir? Kısaca Türkçe açıkla.`

**Model Output:**
> Fotosentez, bitkilerin ve bazı diğer canlıların, güneş ışığını kullanarak su ve karbondan besin (şeker) üretmesi ve bu süreçte oksijen açığa çıkarmasıdır.
>
> Canlılar için önemi:
> * **Besin kaynağı:** Fotosentezle üretilen besinler, bitkilerden beslenen tüm canlıların (hayvanlar dahil) temel gıda kaynağıdır.
> * **Oksijen kaynağı:** Fotosentez sırasında açığa çıkan oksijen, soluyan tüm canlıların (insanlar dahil) hayatta kalması için gereklidir.

</details>

<details>
<summary><strong>Check B — Python Code Generation (60 tokens, Live Python Execution PASS)</strong></summary>

**Prompt:** `Bir sayının asal olup olmadığını kontrol eden is_prime(n) adlı temiz bir Python fonksiyonu yaz.`

**Model Output:**
```python
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True
```

</details>

<details>
<summary><strong>Check C — Turkish 3-to-1 Sentence Summarization (69 tokens, PASS)</strong></summary>

**Prompt:** `Aşağıdaki 3 cümleyi tek bir Türkçe cümleyle özetle:` *(3 sentences on solar photovoltaic panels, falling costs over the past decade, and battery storage for night/cloudy weather)*

**Model Output:**
> Güneş enerjisi, fotovoltaik panellerle elektriğe dönüştürülen ve son on yılda maliyet düşüşüyle en ucuz kaynağa dönüşen, ancak gece ve bulutlu havalarda batarya depolaması gerektiren yenilenebilir bir enerji kaynağıdır.

</details>

<details>
<summary><strong>Check D — Two-Turn Memory Recall (PASS)</strong></summary>

- **Turn 1 Prompt:** `Sana bir gizli bilgi veriyorum, lütfen aklında tut: Gizli proje adı 'Kuzey Yıldızı' ve güvenlik kodu 4829. Sadece 'Anladım, kaydettim.' diye cevap ver.`
- **Turn 1 Output:** `Anladım, kaydettim.`
- **Turn 2 Prompt:** `Az önce verdiğim gizli proje adı ve güvenlik kodu neydi?`
- **Turn 2 Output:** `Gizli proje adı 'Kuzey Yıldızı' ve güvenlik kodu 4829'dur.`

</details>

---

## Attribution & Licensing

- **Compression Technology:** Quantized using **CSQ (`Collisum Shell Quantization`)**, part of the closed-source commercial **[Collisum Engine](https://counfield.com)** platform developed by **Counfield**. No proprietary Collisum Engine source code or internal compression algorithms are included in this repository.
- **Base Model:** Derived from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B). Use of these quantized weights remains subject to the license terms of the original `Qwen/Qwen3.8-27B` base model.

---

## Türkçe Özet

**`Counfield/Collisum-Engine-Qwen3.8-27B-CSQ-2bit`**, `55.56 GB` (`BF16`) boyutundaki **`Qwen/Qwen3.8-27B`** (`27.78B` parametre) temel modelinin **Counfield** tarafından geliştirilen kapalı-kaynak **[Collisum Engine](https://counfield.com)** içindeki **CSQ (`Collisum Shell Quantization`)** yöntemiyle sıkıştırılmış ve tek bir **`8 GB VRAM`** ekran kartında canlı çalışabilen resmi sürümüdür.

- **Sıfır-PyTorch Rust + NVRTC/CUDA Motoru (`rust_infer/`):** `cd rust_infer && cargo build --release` → `./target/release/csq-infer --model-dir .. --serve 127.0.0.1:8088` (**OpenAI SSE streaming — doğrudan OpenCode'a hazır!**), **`65.1 MiB` sabit $O(1)$ KV-Cache (`Attention Sink 4 + Sliding Window 2048`, `--kv-window 2048`)** ile OOM önleyen sabit bellekli pencere (*tam sınırsız bağlam hatırlama değildir; son 2048 token + 4 sink penceresi*), `RTX 2060 SUPER` üzerinde **`1.9–3.05 tok/s`** (`PCIe 3.0 ×4` + masaüstü açıkken; saf GPU katman hesabı `61.3 ms/tok` ≈ `~16 tok/s`).
- **Disk & Bitrate Şeffaflığı:** Çekirdek lineer katmanlar `2.0-bit` CSQ, tam-dikkat katmanları `Q3`, `lm_head` `Q4` ve embeddingler `FP16` tutulduğu için toplam disk boyutu **`9.12 GiB` (`~2.82 bpw`)**, `RTX 2060 SUPER` aktif VRAM kullanımı **`5.54–6.21 GiB`**'dir.
- **Devam Eden Kıyaslar:** `llama.cpp` `IQ2_XS / Q2_K / Q4_K_M`, `Qwen 9B Q5` ve çok-adımlı akıl yürütme (`GSM8K`, `HumanEval`) 1:1 kıyasları hazırlanmaktadır.
- **Python Hızlı Başlangıç:** `python3 chat_qwen27b_csq.py --model-dir .`
- **1:1 Resmi Karşılaştırma (`BF16` vs `CSQ`):**
  - **`MMLU-200`:** `82.50%` → **`78.50%`** (**`%95.15` koruma**, `%88.0` birebir seçenek uyumu)
  - **`ARC-Challenge-200`:** `96.50%` → **`94.50%`** (**`%97.93` koruma**, `%96.0` birebir seçenek uyumu)
  - **`Combined MC-400`:** `89.50%` → **`86.50%`** (**`%96.65` koruma**, `%92.0` birebir seçenek uyumu)
  - **`Held-Out PPL`:** `TR 4.62 → 5.46`, `EN 8.71 → 11.04`, `Birleşik 6.34 → 7.77`
- **Donanım & Bellek:** `NVIDIA GeForce RTX 2060 SUPER (8 GB)` üzerinde **`5.54–6.21 GiB` pik VRAM** (`9.79 GB` disk boyutu, `6.3–7.3s` soğuk yükleme) ile sıfır OOM.
- **Kurumsal Lisans & Sıkıştırma API'si:** Özel CSQ model sıkıştırma ve `Collisum Engine` kurumsal erişimi için **`https://counfield.com`**.
