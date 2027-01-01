---
base_model: google/gemma-4-26B-A4B-it
library_name: hd_sm86
tags:
- gemma4
- fitq2
- mtp
- sm86
- rtx3090
- quantized
---

# Gemma-4 26B-A4B FITQ 2.0 (3.80 bpw)

## 한국어

향단엔진(`HD_SM86`) `v1.1.0` 통합 기준 양자화 모델입니다. 단일 RTX 3090 24GB에서 `max_ctx=262144`를 풀 상주(`15.90 GiB`)하며, Google 공식 MTP 드래프터(`drafter/`, `202 MB`, 고정 `K=4`)가 이미 동봉되어 별도 다운로드 없이 바로 가동됩니다.

- 엔진: https://github.com/Felix-lee86/HD_SM86 (릴리스 [`v1.1.0`](https://github.com/Felix-lee86/HD_SM86/releases/tag/v1.1.0))
- 대상 모델: `google/gemma-4-26B-A4B-it`
- 본체 용량: `12.34 GiB`
- 드래프터: Google 공식 MTP, FITQ 2.0 `fq4` (`drafter/`, `202 MB` = `211,353,600` bytes, 기본 `K=4`, 추가 KV `+0 B`), SHA-256 `f40b1f74497c9027acc8d1ebd637759d55365ab7d8499420ef876c4c4db06a0d`

### Gemma-4 3종 패밀리

| 모델 | bpw | 본체 용량 | 256K VRAM | 기본 K | 저장소 |
|---|---:|---:|---:|---:|---|
| Gemma-4 12B | `4.00` | `7.00 GiB` | `9.46 GiB` | `4` | [Gemma-4-12B-it-FITQ2-4.00bpw](https://huggingface.co/felix86lee/Gemma-4-12B-it-FITQ2-4.00bpw) |
| **Gemma-4 26B-A4B** | `3.80` | `12.34 GiB` | `15.90 GiB` | `4` | **현재 페이지** |
| Gemma-4 31B | `3.40` | `14.53 GiB` | `22.21 GiB` | `6` | [Gemma-4-31B-it-FITQ2-3.40bpw](https://huggingface.co/felix86lee/Gemma-4-31B-it-FITQ2-3.40bpw) |

### 1차 실측 요약 (`v1.1.0`, `max_ctx=262144`, Google 공식 MTP 포함)

| 항목 | 측정값 |
|---|---|
| 256K VRAM | `15.90 GiB` |
| SpeedBench 8분야 | `218.0 ~ 309.8 tok/s` |
| Hard 131K | `286.8 tok/s` (PF `8,432 tok/s`) |
| 한국어 SSE | `212.9 ~ 226.0 tok/s` |
| fixed-12 | `11/12` |
| NIAH 128K / 256K | `3/3` / `3/3` |
| 100턴 연속·병렬 툴콜링 | `100/100` (`5/5 ALL PASS`, `leak=0`, `bad_json=0`, `watchdog=0`) |
| AR == MTP 출력 ID 일치 | `100%` |

### 실행 예시

`drafter/` 폴더에 Google 공식 MTP가 동봉되어 있으므로 별도 드래프터 다운로드가 필요 없습니다.

```bash
ds-server --model-path <model_dir> --drafter-path <model_dir>/drafter
```

## English

Quantized model for the Hyangdan engine (`HD_SM86`) `v1.1.0`. On a single RTX 3090 24GB it keeps `max_ctx=262144` fully resident (`15.90 GiB`). The Google official MTP drafter is bundled in `drafter/` (`202 MB`, fixed `K=4`), so no separate drafter download is needed.

- Engine: https://github.com/Felix-lee86/HD_SM86 (release [`v1.1.0`](https://github.com/Felix-lee86/HD_SM86/releases/tag/v1.1.0))
- Base model: `google/gemma-4-26B-A4B-it`
- Body size: `12.34 GiB`
- Drafter: Google official MTP, FITQ 2.0 `fq4` (`drafter/`, `202 MB` = `211,353,600` bytes, default `K=4`, extra KV `+0 B`), SHA-256 `f40b1f74497c9027acc8d1ebd637759d55365ab7d8499420ef876c4c4db06a0d`

### Gemma-4 family (3 models)

| Model | bpw | Body size | 256K VRAM | Default K | Repository |
|---|---:|---:|---:|---:|---|
| Gemma-4 12B | `4.00` | `7.00 GiB` | `9.46 GiB` | `4` | [Gemma-4-12B-it-FITQ2-4.00bpw](https://huggingface.co/felix86lee/Gemma-4-12B-it-FITQ2-4.00bpw) |
| **Gemma-4 26B-A4B** | `3.80` | `12.34 GiB` | `15.90 GiB` | `4` | **This page** |
| Gemma-4 31B | `3.40` | `14.53 GiB` | `22.21 GiB` | `6` | [Gemma-4-31B-it-FITQ2-3.40bpw](https://huggingface.co/felix86lee/Gemma-4-31B-it-FITQ2-3.40bpw) |

### Measured summary (`v1.1.0`, `max_ctx=262144`, Google official MTP)

| Metric | Result |
|---|---|
| 256K VRAM | `15.90 GiB` |
| SpeedBench 8 categories | `218.0 ~ 309.8 tok/s` |
| Hard 131K | `286.8 tok/s` (PF `8,432 tok/s`) |
| Korean SSE | `212.9 ~ 226.0 tok/s` |
| fixed-12 | `11/12` |
| NIAH 128K / 256K | `3/3` / `3/3` |
| 100-turn continuous + parallel tool calling | `100/100` (`5/5 ALL PASS`, `leak=0`, `bad_json=0`, `watchdog=0`) |
| AR == MTP output ID match | `100%` |

### Usage

The Google official MTP drafter is already bundled in `drafter/`; no extra download is required.

```bash
ds-server --model-path <model_dir> --drafter-path <model_dir>/drafter
```
