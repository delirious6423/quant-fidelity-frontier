---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
language:
  - en
  - ja
tags:
  - shelf
  - exl3
  - exl3-int8
  - dflash2
  - speculative-decoding
  - rocm
  - quantized
---

# Qwen3.8-27B · EXL3-INT8 & DFlash2 Unified Repository

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 向けの [shelf](https://github.com/kusuriya-labs/shelf) 用 EXL3-INT8 本体量子化重み、および投機デコード用 DFlash2 drafter（[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) 由来）を Git ブランチ（`--revision`）で統合公開するリポジトリです。`main` ブランチにはモデルカード・利用手順・ライセンスのみを配置しています。

> **English summary:** Unified HuggingFace repository for [shelf](https://github.com/kusuriya-labs/shelf) quantized weights of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and companion DFlash2 speculative draft models. `main` contains documentation and metadata only; select each artifact with `--revision`. These EXL3-INT8 (`mul1 = 0x00DCD12D`) checkpoints are intended for `shelf` and are **not** loadable by standard Transformers, vLLM, or upstream ExLlamaV3.

## ブランチ一覧 / Branch Matrix

| Branch (`--revision`) | 種別 / Type | サイズ / Size | 量子化形式 / Quantization Format | 精度・性能ハイライト / Accuracy & Perf Highlights |
|---|---|---:|---|---|
| `main` | Guide / Docs | — | — | モデルカード・ブランチ一覧・`LICENSE`・`SOURCE_MODEL_CARD.md` |
| `4bpw` | Main Weight (Body) | 14.29 GiB | EXL3-INT8 (`mul1 = 0x00DCD12D`), 4.0 bpw 本体 + LM head 6-bit / Vision 6-bit / MTP 4-bit, `embed_tokens` `Int8W32` | R9700 cases-v1 mean KL `0.0212`・top-1 一致 `94.76%`。非投機 `31.78 tok/s` / `dflash2-4bpw` 併用平均 `93.98 tok/s` |
| `3.05bpw` | Main Weight (Body) | 11.60 GiB | EXL3-INT8 (`mul1 = 0x00DCD12D`), 3.05 bpw 本体 + LM head 5-bit / Vision 5-bit, `embed_tokens` `Int8W32` | 16 GiB 級 VRAM 向け軽量版。mean KL `0.0595`・top-1 一致 `91.15%`。`dflash2-4bpw` 併用平均 `104.66 tok/s` / `dflash2-fp8` 併用 `114.10 tok/s` |
| `dflash2-4bpw` | Drafter (DFlash2) | 1.06 GiB | EXL3-INT8 4.0 bpw (36 linears) + `Int8W32` `candidate_selector` codebooks + BF16 norms/convs | R9700 + `4bpw` 本体時: 平均受理 `2.884` (`98.3%` of BF16), greedy 生成 `16/16` 完全一致 |
| `dflash2-fp8` | Drafter (DFlash2) | 1.97 GiB | FP8 E4M3 (`128×128` block BF16 scale, 36 linears) + BF16 norms/convs/selector | R9700 + `4bpw` 本体時: 平均受理 `2.939` (`100.2%` of BF16), greedy 生成 `16/16` 完全一致 |

## ダウンロード手順 / Download Commands

本体モデルと DFlash2 drafter は **別々のディレクトリ**（`$MODEL_DIR` と `$DFLASH2_DIR`）にダウンロードし、起動時に `--model-dir` と `--dflash2-model-dir` へそれぞれ指定してください。

```bash
MODEL_DIR=./Qwen3.8-27B-EXL3-INT8-4bpw
DFLASH2_DIR=./Qwen3.8-27B-DFlash2-EXL3-INT8-4bpw

# 1. 本体モデルをダウンロード（4bpw または 3.05bpw）
hf download kusuriya-labs/Qwen3.8-27B-EXL3-INT8   --revision 4bpw   --local-dir "$MODEL_DIR"

# 2. (任意) 投機デコード用 DFlash2 drafter を別ディレクトリへダウンロード（dflash2-4bpw または dflash2-fp8）
hf download kusuriya-labs/Qwen3.8-27B-EXL3-INT8   --revision dflash2-4bpw   --local-dir "$DFLASH2_DIR"
```

## 検証・起動 / Verification & Launch with `shelf`

```bash
# DFlash2 投機デコード有効で shelf-server を起動する例
# https://github.com/kusuriya-labs/shelf
./build/shelf-server   --model-dir "$MODEL_DIR"   --dflash2-model-dir "$DFLASH2_DIR"   --dflash2-drafts 7   --max-seq-len 8192 --kv-cache-dtype bf16 --port 8080
```

- 構築・量子化・サービング詳細は [kusuriya-labs/shelf](https://github.com/kusuriya-labs/shelf) を参照してください。
- 原モデルのモデルカードは [`SOURCE_MODEL_CARD.md`](SOURCE_MODEL_CARD.md)、ライセンスは [`LICENSE`](LICENSE)（Apache 2.0）を確認してください。
