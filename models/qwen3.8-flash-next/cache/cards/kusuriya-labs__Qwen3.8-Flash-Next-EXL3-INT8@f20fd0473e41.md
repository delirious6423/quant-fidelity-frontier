---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
language:
  - en
  - ja
tags:
  - shelf
  - exl3
  - exl3-int8
  - ple
  - ngram4
  - rocm
  - quantized
---

# Qwen3.8-Flash-Next · EXL3-INT8 & PLE Ngram4 Unified Repository

[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 向けの [shelf](https://github.com/kusuriya-labs/shelf) 用 EXL3-INT8 本体量子化重み（`4bpw` / `3.05bpw`）および PLE（Per-Layer Embedding / N-gram）テーブル（`ple-ngram4`）を、Git ブランチ（`--revision`）で統合公開するリポジトリです。`main` ブランチにはモデルカード・利用手順・ライセンスのみを配置しています。

> **English summary:** Unified HuggingFace repository for [shelf](https://github.com/kusuriya-labs/shelf) quantized weights (`4bpw`, `3.05bpw`) and companion `ple-ngram4` PLE table of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). The `main` branch contains documentation and metadata only; select each artifact via `--revision`. These weights use EXL3-INT8 (`mul1 = 0x00DCD12D`) / `ngram-q` formats for `shelf` and are **not** loadable by standard Transformers, vLLM, or upstream ExLlamaV3.

## ブランチ一覧 / Branch Matrix

| Branch (`--revision`) | 種別 / Type | サイズ / Size | 量子化形式 / Quantization Format | 精度・特徴 / Accuracy & Highlights |
|---|---|---:|---|---|
| `main` | Guide / Docs | — | — | モデルカード・ブランチ一覧・`LICENSE`・`SOURCE_MODEL_CARD.md` |
| `4bpw` | Main Weight (Body) | 62.58 GiB | EXL3-INT8 (`mul1 = 0x00DCD12D`), 4.01 bpw 主幹（`self_attn` / `shared_expert` / `mtp.self_attn` / `mtp.shared_expert` 5-bit 保護）+ LM head 6-bit / Vision 6-bit / MTP 4-bit, `embed_tokens` `Int8W32` | 本体のみ（旧 `ngram_embedding.safetensors` 削除済み）。`ple-ngram4` を同一ディレクトリへ追加展開して使用 |
| `3.05bpw` | Main Weight (Body) | 48.41 GiB | EXL3-INT8 (`mul1 = 0x00DCD12D`), 3.05 bpw 主幹（`self_attn` / `shared_expert` / `mtp.self_attn` / `mtp.shared_expert` 5-bit 保護）+ LM head 5-bit / Vision 5-bit / MTP 3-bit, `embed_tokens` `Int8W32` | 省メモリ版本体（`--moe-host-experts` 併用で R9700 単体動作可、5-bit 保護により旧版比 PPL `-0.093%` 改善）。`ple-ngram4` を同一ディレクトリへ追加展開して使用 |
| `ple-ngram4` | PLE Table (Companion) | 24.44 GiB | `ngram-q` v1 (`profile: ngram4`, `codec: lloyd-row-f16`, 4-bit Lloyd–Max + 行単位 FP16 scale, 16 heads × 160 dim, 320,001,446 rows) | 標本相対 L2 誤差 平均 `0.0923`・最大 `0.0926`。チェックサム: `SHA256SUMS.ngram4.txt` |

## ダウンロード手順 / Download Commands

Qwen3.8-Flash-Next では、本体重みと `ple-ngram4` テーブルを **同一の `$MODEL_DIR` に展開** します。`ple-ngram4` ブランチは `SHA256SUMS.ngram4.txt` を使用するため、本体側のファイルと競合しません。

```bash
MODEL_DIR=./Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw

# 1. 本体モデルをダウンロード（4bpw または 3.05bpw）
hf download kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8   --revision 3.05bpw   --local-dir "$MODEL_DIR"

# 2. 必須の PLE-Ngram4 テーブルを同じ $MODEL_DIR へ展開
hf download kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8   --revision ple-ngram4   --include "ngram_manifest.json"   --include "table_*.safetensors"   --include "SHA256SUMS.ngram4.txt"   --local-dir "$MODEL_DIR"
```

## 検証・起動 / Verification & Launch with `shelf`

```bash
# PLE テーブルの SHA-256 検証
(cd "$MODEL_DIR" && sha256sum -c SHA256SUMS.ngram4.txt)

# shelf C++ 形式検査 & 起動手順（詳細は https://github.com/kusuriya-labs/shelf を参照）
python3 tools/quantize/ngram_quantize.py verify "$MODEL_DIR"
./build/shelf-server --model-dir "$MODEL_DIR" --moe-host-experts 384 --port 8080
```

- ライセンスは Qwen Community License 1.0（[`LICENSE`](LICENSE)）が適用されます。原モデルカードは [`SOURCE_MODEL_CARD.md`](SOURCE_MODEL_CARD.md) を参照してください。
