---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
tags:
  - qwen
  - qwen3.8
  - flash-next
  - moe
  - gguf
  - imatrix
  - quantized
  - llama.cpp
  - strata
---

# Qwen3.8-Flash-Next — EXL3-Style Mixed-Precision GGUF (`3.82 bpw` & `4.13 bpw IQ3_S_XL`)

EXL3-inspired, layer-wise mixed-precision GGUF quantizations of [**Qwen/Qwen3.8-Flash-Next**](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), quantized directly from the original BF16 weights with a 4,000-chunk importance matrix (`imatrix`) and **lossless original `BF16` Hyper-Connection (`hc_*`) & `blk.1.ple_key/value` weights**.

Inspired by the per-layer/per-role bit allocation strategy of `turboderp/Qwen3.8-Flash-Next-exl3` (`3.18bpw_h6_ng8`), adapted specifically for GGUF and high-speed MoE engines such as **Strata** and **llama.cpp**. Both variants include the standalone **`Q8_0` PLE shard (Shard 3)** and **`mmproj` F16 vision encoder** — ready to download and run out of the box.

---

## Available Variants

| Variant | Body (Shards 1+2) | Avg bpw | Middle 40L `gate`/`up` | Edge 8L `gate`/`up` (`L00–03`, `L44–47`) | All 48L `down` | Total (3 Shards) |
|---|---:|---:|---|---|---|---:|
| **`Qwen3.8-Flash-Next-3.82bpw-IQ3_S`** (`q382`) | **55.94 GiB** | **3.821** | `IQ3_XXS` (3.06) | `IQ3_S` (3.44) | `IQ4_NL` (4.50) | 106.60 GiB |
| **`Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL`** (`q413`) | **60.53 GiB** | **4.135** | **`IQ3_S`** (3.44) | **`IQ4_NL`** (4.50) | `IQ4_NL` (4.50) | 111.19 GiB |

> **Tip**: Shard 1 (`26.64 GiB`, backbone + `BF16 hc_*` + `IQ4_NL ffn_down_exps`) and Shard 3 (`50.66 GiB`, `Q8_0` PLE table) are **byte-identical** between `3.82bpw` and `4.13bpw-IQ3_S_XL`. If you already have `3.82bpw`, you only need to download `Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL-00002-of-00003.gguf` (`33.89 GiB`) and symlink/rename Shards 1 and 3.

---

## Key Design Highlights

1. **Zero 2-bit Bottleneck Layers (No `IQ2_S`)**
   - Many compact ~52–56 GiB Qwen3.8-Flash-Next GGUFs drop 36+ middle `gate`/`up` layers to `IQ2_S` (2.50 bpw), which introduces noticeable reasoning and coding degradation.
   - `3.82bpw` sets the floor at **`IQ3_XXS` (3.06 bpw)** across the 40 middle layers (`L04–L43`).
   - `4.13bpw-IQ3_S_XL` raises the entire 40-layer middle floor to **`IQ3_S` (3.44 bpw)** (+4.59 GiB) for even stronger coding and reasoning fidelity.
2. **Symmetric Edge-Layer Reinforcement (`L00–L03` & `L44–L47`)**
   - The first 4 layers (`L00–L03`, initial representation & routing) and last 4 layers (`L44–L47`, final reasoning convergence & logit refinement) are upgraded to **`IQ3_S`** (`3.82bpw`) or **`IQ4_NL`** (`4.13bpw-IQ3_S_XL`).
3. **Lossless `BF16` Hyper-Connection (`hc_*`, 290 Tensors) + High-Precision Backbone**
   - **All 290 Hyper-Connection (`hc_*` / Gated Residual) weights + `blk.1.ple_key` / `ple_value`**: kept in **exact original `BF16`** (matching EXL3's unquantized `hc_*` design, reducing Strata `compat-bf16` max error 14× from `0.0267` to `0.00191` with **zero VRAM or decode speed penalty**).
   - **All 48 Attention (36 GDN + 12 QSA) & Shared Expert layers**: **`Q8_0`**
   - **All 48 Routed Expert `ffn_down_exps` layers**: **`IQ4_NL` (4.50 bpw)** — protects the outlier-sensitive residual-stream projection and satisfies the `640` row-length block-32 constraint.
   - **`token_embd.weight` / `output.weight` (`lm_head`)**: **`Q8_0`** / **`Q6_K`**
4. **4,000-Chunk Importance Matrix (`imatrix`)**
   - Quantized using the public 4,000-chunk `imatrix.gguf` from [AtomicChat/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF), maximizing `IQ3_XXS` / `IQ3_S` / `IQ4_NL` codebook accuracy.

---

## Benchmark Results

**MultiPL-E 85-problem coding suite** (`MBPP` 41 + `HumanEval-C++` 44, 5 runs per problem, `temp = 1.0`, `max_tokens = 32768`):

> *Note: The coding scores below were measured on the `q376` baseline (identical routed experts & backbone to `3.82bpw`, before upgrading `hc_*` to lossless `BF16`). Both `3.82bpw` (`q382`) and `4.13bpw-IQ3_S_XL` (`q413`) add lossless `BF16` `hc_*` on top.*

| Model | Max Tokens | MBPP (%) | HE-C++ (%) | Overall (%) | Avg Tokens | Avg Time (Median) |
|---|---:|---:|---:|---:|---:|---:|
| **`q376` baseline (pre-BF16 `hc_*`, 3.76 bpw)** | 32,768 | **76.6** | **94.1** | **85.6** | 7,400 | **109.9s (48.8s)** |
| Previous build ([`AD-404bpw` / `at530hc`](https://huggingface.co/janghaneul/Qwen3.8-Flash-Next-AD-gateup-GGUF)) | 32,768 | 69.8 | 84.5 | 77.4 | 7,392 | 120.2s (62.7s) |
| Qwen Cloud Original (`xhigh`) | 32,768 | 66.3 | 80.5 | 73.6 | 8,002 | 134.0s (54.7s) |

**Problem-level paired bootstrap (10,000 resamples, 95% CI):**
- **`q376` baseline vs Previous `at530hc` (`AD-404bpw`)**: **+8.2 pp `[+4.0, +12.5]`** — statistically significant win
- **`q376` baseline vs Qwen Cloud Original (`xhigh`)**: **+12.0 pp `[+6.1, +18.1]`** — statistically significant win
- `at530hc` vs Qwen Cloud Original (`xhigh`): +3.8 pp `[-0.9, +8.7]` — statistically tied

### Voxel Pagoda Showcase (1-Shot HTML/WebGL)

![Voxel Pagoda Garden generated by q376](imgs/pagoda-q376.png)

- **Scene stats**: `1,303,583` voxels · `614,964` faces · `250` trees · pagoda, torii, stone lanterns, bridge, shrine, basin & waterfall · `60 FPS` (`163 ms` build time)
- **Interactive HTML**: [`demos/voxel-pagoda-q376.html`](demos/voxel-pagoda-q376.html) (`72 KB` standalone file)

---

## Quantization Specification

| Component | Layers / Scope | `3.82bpw-IQ3_S` | `4.13bpw-IQ3_S_XL` |
|---|---|---|---|
| Routed Experts `gate` / `up` (Middle 40L) | `blk.4` – `blk.43` | **`IQ3_XXS`** (3.06 bpw) | **`IQ3_S`** (3.44 bpw) |
| Routed Experts `gate` / `up` (Edge 8L) | `blk.0–3`, `blk.44–47` | **`IQ3_S`** (3.44 bpw) | **`IQ4_NL`** (4.50 bpw) |
| Routed Experts `down` (All 48L) | `blk.0` – `blk.47` | **`IQ4_NL`** (4.50 bpw) | **`IQ4_NL`** (4.50 bpw) |
| Attention (GDN 36L + QSA 12L) | `attn_q/k/v/qkv/output/gate`, `ssm_*` | **`Q8_0`** (8.50 bpw) | **`Q8_0`** (8.50 bpw) |
| Shared Experts (All 48L) | `ffn_gate/up/down_shexp` | **`Q8_0`** (8.50 bpw) | **`Q8_0`** (8.50 bpw) |
| Hyper-Connection / Gated Residual (290 tensors) | `hc_attn_*`, `hc_ffn_*`, `output_hc_*` | **Original `BF16`** | **Original `BF16`** |
| PLE Key / Value Projections | `blk.1.ple_key`, `blk.1.ple_value` | **Original `BF16`** | **Original `BF16`** |
| Token Embedding / LM Head | `token_embd.weight` / `output.weight` | **`Q8_0`** / **`Q6_K`** | **`Q8_0`** / **`Q6_K`** |
| Norms / Router Gates / Indexer | `*_norm`, `ffn_gate_inp`, `indexer.*` | Original (`F32` / `BF16`) | Original (`F32` / `BF16`) |
| PLE N-gram Table (Shard 3) | `per_layer_token_embd.weight` | **`Q8_0`** (50.66 GiB) | **`Q8_0`** (50.66 GiB) |

---

## Files (Complete Ready-to-Run 3-Shard Sets)

### `3.82bpw-IQ3_S` (`q382` — 55.94 GiB body)
- `Qwen3.8-Flash-Next-3.82bpw-IQ3_S-00001-of-00003.gguf` (**26.64 GiB**): Metadata, Attention, Shared Experts, **BF16 `hc_*` & `blk.1.ple_key`/`ple_value`**, Embeddings, LM Head (`Q6_K`), and all 48 `ffn_down_exps` (`IQ4_NL`)
- `Qwen3.8-Flash-Next-3.82bpw-IQ3_S-00002-of-00003.gguf` (**29.30 GiB**): All 48 `ffn_gate_exps` and `ffn_up_exps` (40L `IQ3_XXS` + 8L edge `IQ3_S`)
- `Qwen3.8-Flash-Next-3.82bpw-IQ3_S-00003-of-00003.gguf` (**50.66 GiB**): Standalone `Q8_0` PLE n-gram table (stays on SSD via `--ple-io direct`, does not consume RAM/VRAM)

### `4.13bpw-IQ3_S_XL` (`q413` — 60.53 GiB body)
- `Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL-00001-of-00003.gguf` (**26.64 GiB**): Identical Shard 1 backbone (`BF16 hc_*`, `Q8_0` attn/shared, `IQ4_NL` `ffn_down_exps`)
- `Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL-00002-of-00003.gguf` (**33.89 GiB**): All 48 `ffn_gate_exps` and `ffn_up_exps` (40L `IQ3_S` + 8L edge `IQ4_NL`)
- `Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL-00003-of-00003.gguf` (**50.66 GiB**): Identical standalone `Q8_0` PLE n-gram table

### Optional Add-ons
- `ple-bf16/Qwen3.8-Flash-Next-PLE-BF16-00003-of-00003.gguf` (**95.38 GiB**): **Lossless original `BF16` PLE n-gram table** (optional replacement for the `50.66 GiB` `Q8_0` Shard 3 if you have extra SSD space and want unquantized n-gram embeddings — pass via `--ple-gguf` in Strata or replace `...-00003-of-00003.gguf`)
- `mmproj-Qwen3.8-Flash-Next-F16.gguf` (**0.84 GiB**): Vision projector (for multimodal image input)

Download all 3 shards of your chosen variant and point **Strata** or **llama.cpp** directly at its `...-00001-of-00003.gguf` file — no symlinking or conversion needed.

---

## Recommended Hardware & Sampling

- **Hardware**: 24 GB VRAM GPU (e.g., RX 7900 XTX, RTX 3090/4090) + 64–96 GB RAM + NVMe SSD
- **Engines**: [Strata](https://github.com/Niko1221/Strata) (`--native` + `--ple-io direct`) or `llama.cpp` with `qwen4exp` support
- **Recommended Sampling**:
  - `temperature`: `1.0`
  - `top_p`: `0.95`
  - `top_k`: `20`
  - `min_p`: `0.05`
  - `reasoning_effort`: `high`

---

## Credits & License

- **Base Model**: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`qwen-community-1.0`)
- **Importance Matrix**: [AtomicChat/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF) (`imatrix.gguf`, 4,000 chunks)
- **Bit-Allocation Inspiration**: [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) (`3.18bpw_h6_ng8`)

---

## 한국어 안내 (전문)

[**Qwen/Qwen3.8-Flash-Next**](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 원본 BF16 가중치에서 4,000-chunk Importance Matrix(`imatrix`)를 적용하고, **Hyper-Connection(`hc_*`) 290개 텐서와 `blk.1.ple_key/value`를 원본 `BF16` 무손실로 유지**해 양자화한 **EXL3 스타일 레이어별 혼합 양자화(Mixed-Precision) GGUF**입니다.

`turboderp/Qwen3.8-Flash-Next-exl3`(`3.18bpw_h6_ng8`)의 레이어·역할별 비트 배분 전략에서 영감을 받아, **Strata** 및 **llama.cpp** 같은 고속 MoE 추론 엔진에 맞게 GGUF 포맷으로 이식했습니다. 두 버전 모두 단독 **`Q8_0` PLE 샤드(3번 샤드)**와 **`mmproj` F16 비전 프로젝터**까지 포함되어 있어 다운로드 후 바로 실행할 수 있습니다.

---

### 제공 버전 비교

| 버전 | 본체 (1+2번 샤드) | 평균 bpw | 중간 40층 `gate`/`up` | 양끝 8층 `gate`/`up` (`L00–03`, `L44–47`) | 48층 `down` | 전체 (3샤드) |
|---|---:|---:|---|---|---|---:|
| **`Qwen3.8-Flash-Next-3.82bpw-IQ3_S`** (`q382`) | **55.94 GiB** | **3.821** | `IQ3_XXS` (3.06) | `IQ3_S` (3.44) | `IQ4_NL` (4.50) | 106.60 GiB |
| **`Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL`** (`q413`) | **60.53 GiB** | **4.135** | **`IQ3_S`** (3.44) | **`IQ4_NL`** (4.50) | `IQ4_NL` (4.50) | 111.19 GiB |

> **팁**: 1번 샤드(`26.64 GiB`, 백본 + `BF16 hc_*` + `IQ4_NL ffn_down_exps`)와 3번 샤드(`50.66 GiB`, `Q8_0` PLE 테이블)는 `3.82bpw`와 `4.13bpw-IQ3_S_XL` 간에 **바이트 단위로 완전히 동일**합니다. 이미 `3.82bpw`를 내려받으신 경우 `Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL-00002-of-00003.gguf`(`33.89 GiB`)만 추가로 받고 1·3번 샤드를 심볼릭 링크/이름 변경해 바로 쓰실 수 있습니다.

---

### 핵심 설계 특징

1. **2비트대 병목 층(`IQ2_S`) 완전 제거**
   - 기존의 52~56 GiB급 Qwen3.8-Flash-Next GGUF 중 상당수는 중간 `gate`/`up` 36개 층 이상을 `IQ2_S`(2.50 bpw)로 낮추어 추론·코딩 성능 저하가 발생합니다.
   - `3.82bpw`는 중간 40개 층(`L04~L43`)의 바닥을 **`IQ3_XXS`(3.06 bpw)**로 방어했고, `4.13bpw-IQ3_S_XL`은 중간 40개 층 전체를 **`IQ3_S`(3.44 bpw)**로 한 단계 더 끌어올렸습니다 (+4.59 GiB).
2. **양끝 민감 레이어 8개 층 대칭 보강 (`L00~L03` & `L44~L47`)**
   - 입력 표현과 초기 라우팅을 결정하는 **앞 4층(`L00~L03`)**과 최종 추론 수렴·로짓 직전 정제를 담당하는 **뒤 4층(`L44~L47`)**의 `gate`/`up`을 `3.82bpw`에서는 **`IQ3_S`**, `4.13bpw-IQ3_S_XL`에서는 **`IQ4_NL`**로 보강했습니다.
3. **Hyper-Connection (`hc_*`, 290개 텐서) 원본 `BF16` 무손실 + 고정밀 백본**
   - **Hyper-Connection(`hc_*` / Gated Residual) 290개 텐서 + `blk.1.ple_key` / `ple_value`**: EXL3 설계와 동일하게 **원본 `BF16` 무손실 유지** (Strata `compat-bf16` 최대 오차 `0.0267 → 0.00191`로 14배 감소, **VRAM·디코드 속도 손해 0%**).
   - **Attention(GDN 36층 + QSA 12층) 및 Shared Expert 48층 전체**: **`Q8_0`**
   - **Routed Expert `ffn_down_exps` 48층 전체**: **`IQ4_NL`(4.50 bpw)** — 아웃라이어에 가장 민감한 residual stream 투영을 보호하며, `640` 행 길이의 32-블록 제약도 깔끔하게 만족합니다.
   - **`token_embd.weight` / `output.weight` (`lm_head`)**: **`Q8_0`** / **`Q6_K`**
4. **4,000-chunk Importance Matrix (`imatrix`) 적용**
   - [AtomicChat/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF)에 공개된 4,000-chunk `imatrix.gguf`를 적용해 `IQ3_XXS` / `IQ3_S` / `IQ4_NL` 코드북 정밀도를 극대화했습니다.

---

### 벤치마크 결과

**MultiPL-E 85셋 코딩 평가** (`MBPP` 41문항 + `HumanEval-C++` 44문항, 문항당 5회 반복, `temp = 1.0`, `max_tokens = 32768`):

> *참고: 아래 코딩 점수는 `hc_*`를 BF16으로 올리기 전 베이스라인인 `q376`(Routed Experts 및 백본은 `3.82bpw`와 동일) 기준 실측치입니다. `3.82bpw`(`q382`)와 `4.13bpw-IQ3_S_XL`(`q413`)은 여기에 `hc_*` 원본 `BF16` 복원이 추가된 버전입니다.*

| 모델 | 토큰 캡 | MBPP (%) | HE-C++ (%) | 종합 (%) | 평균 토큰 | 평균 시간 (중앙값) |
|---|---:|---:|---:|---:|---:|---:|
| **`q376` 베이스라인 (`hc_*` BF16 적용 전, 3.76 bpw)** | 32,768 | **76.6** | **94.1** | **85.6** | 7,400 | **109.9s (48.8s)** |
| 기존 업로드 ([`AD-404bpw` / `at530hc`](https://huggingface.co/janghaneul/Qwen3.8-Flash-Next-AD-gateup-GGUF)) | 32,768 | 69.8 | 84.5 | 77.4 | 7,392 | 120.2s (62.7s) |
| Qwen Cloud 원본 (`xhigh`) | 32,768 | 66.3 | 80.5 | 73.6 | 8,002 | 134.0s (54.7s) |

**문항 단위 Paired Bootstrap (10,000회, 95% 신뢰구간):**
- **`q376` 베이스라인 vs 기존 `at530hc` (`AD-404bpw`)**: **+8.2%p `[+4.0, +12.5]`** — 통계적으로 유의미한 승
- **`q376` 베이스라인 vs Qwen Cloud 원본 (`xhigh`)**: **+12.0%p `[+6.1, +18.1]`** — 통계적으로 유의미한 승
- `at530hc` vs Qwen Cloud 원본 (`xhigh`): +3.8%p `[-0.9, +8.7]` — 통계적 동급

### 복셀 파고다 쇼케이스 (원샷 HTML/WebGL)

![q376 생성 복셀 파고다 가든](imgs/pagoda-q376.png)

- **씬 스펙**: `1,303,583` 복셀 · `614,964` 면 · 나무 `250`그루 · 5층 탑·도리이·석등·다리·신사·수반·폭포 · `60 FPS` (빌드 `163 ms`)
- **인터랙티브 HTML**: [`demos/voxel-pagoda-q376.html`](demos/voxel-pagoda-q376.html) (`72 KB` 단독 파일)

---

### 파일 구성 (다운로드 후 바로 실행 가능한 3-샤드 완전판)

#### `3.82bpw-IQ3_S` (`q382` — 본체 55.94 GiB)
- `Qwen3.8-Flash-Next-3.82bpw-IQ3_S-00001-of-00003.gguf` (**26.64 GiB**): 메타데이터, Attention, Shared Experts, **BF16 `hc_*` 및 `blk.1.ple_key`/`ple_value`**, Embedding, LM Head (`Q6_K`) 및 48층 전체 `ffn_down_exps`(`IQ4_NL`)
- `Qwen3.8-Flash-Next-3.82bpw-IQ3_S-00002-of-00003.gguf` (**29.30 GiB**): 48층 전체 `ffn_gate_exps` 및 `ffn_up_exps`(중간 40층 `IQ3_XXS` + 양끝 8층 `IQ3_S`)
- `Qwen3.8-Flash-Next-3.82bpw-IQ3_S-00003-of-00003.gguf` (**50.66 GiB**): 단독 `Q8_0` PLE n-gram 테이블 (`--ple-io direct`로 SSD에서 직접 스트리밍되며 RAM/VRAM을 차지하지 않음)

#### `4.13bpw-IQ3_S_XL` (`q413` — 본체 60.53 GiB)
- `Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL-00001-of-00003.gguf` (**26.64 GiB**): 동일한 1번 샤드 백본 (`BF16 hc_*`, `Q8_0` attn/shared, `IQ4_NL` `ffn_down_exps`)
- `Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL-00002-of-00003.gguf` (**33.89 GiB**): 48층 전체 `ffn_gate_exps` 및 `ffn_up_exps`(중간 40층 `IQ3_S` + 양끝 8층 `IQ4_NL`)
- `Qwen3.8-Flash-Next-4.13bpw-IQ3_S_XL-00003-of-00003.gguf` (**50.66 GiB**): 동일한 단독 `Q8_0` PLE n-gram 테이블

#### 선택 추가 파일
- `ple-bf16/Qwen3.8-Flash-Next-PLE-BF16-00003-of-00003.gguf` (**95.38 GiB**): **원본 무손실 `BF16` PLE n-gram 테이블** (SSD 용량이 넉넉하고 무손실 n-gram 임베딩을 원하실 때 기본 `50.66 GiB` `Q8_0` 3번 샤드 대신 사용 가능 — Strata의 `--ple-gguf`로 지정하거나 `...-00003-of-00003.gguf`를 교체해 사용)
- `mmproj-Qwen3.8-Flash-Next-F16.gguf` (**0.84 GiB**): 비전 프로젝터 (멀티모달 이미지 입력용)

원하는 버전의 3개 샤드를 모두 내려받은 뒤 **Strata** 또는 **llama.cpp**에서 해당 버전의 `...-00001-of-00003.gguf`만 지정하면 별도 심볼릭 링크나 변환 없이 바로 실행됩니다.

---

### 권장 하드웨어 및 샘플링 설정

- **권장 하드웨어**: 24 GB VRAM GPU (예: RX 7900 XTX, RTX 3090/4090) + 64–96 GB RAM + NVMe SSD
- **지원 엔진**: [Strata](https://github.com/Niko1221/Strata) (`--native` + `--ple-io direct`) 또는 `qwen4exp`를 지원하는 최신 `llama.cpp`
- **권장 샘플링 파라미터**:
  - `temperature`: `1.0`
  - `top_p`: `0.95`
  - `top_k`: `20`
  - `min_p`: `0.05`
  - `reasoning_effort`: `high`

---

### 크레딧 및 라이선스

- **원본 모델**: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`qwen-community-1.0`)
- **Importance Matrix**: [AtomicChat/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF) (`imatrix.gguf`, 4,000 chunks)
- **양자화 배분 영감**: [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) (`3.18bpw_h6_ng8`)
