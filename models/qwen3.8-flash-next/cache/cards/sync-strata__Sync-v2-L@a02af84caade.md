---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/sync-strata/Sync-v2-L/blob/main/LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: sync-strata
tags:
- sync-strata
- fitq-v2
- moe
- local-llm
- sync-v2
- qwen3.8-flash-next
---

# Qwen3.8-Flash-Next Sync-v2-L (FITQ v2.0.0)

> **Important / ご注意:** 本リポジトリは **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) v0.3.0 以降**（[Strata](https://github.com/Niko1221/Strata) のフォーク）専用の **FITQ v2.0.0** 量子化エキスパートパックです。**スタンドアロン GGUF ではないため、`llama.cpp` や上流 Strata では読み込めません。**  
> This is a **FITQ v2.0.0** (`3.00 bpw`) quantized expert pack of **Qwen3.8-Flash-Next (~128B-A6B)** built exclusively for **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) v0.3.0+**. **This is not a standalone GGUF: it does not load in `llama.cpp` or upstream Strata.**

## 概要 / Overview

- **日本語:** **Qwen3.8-Flash-Next**（**約 128B-A6B**、`48 層 × 512 エキスパート × D=2560 × ff=640 × top-10`、ルーテッドエキスパート 120.8B パラメータ）を **FITQ v2.0.0**（`3.00 bpw`・FP32 `s_row`・A8 block 128）で量子化したパックです。64 GB RAM / 12 GB+ VRAM 向けの高品質 3.00 bpw Sync v2 ティアです（PVG-FITQ2 修復済みパック `e54c29de4e9b`）。本体 **51.04 GB**（28.80 GB スリム PLE 除く）で 1,400 ウィンドウ `eval_v4` **`kl_renorm = 0.11040`・Top-1 `89.36%`・PPL `4.842`** を達成し、Unsloth UD-IQ3_XXS（0.1157 / 54.82 GB）および GSQ-RCO IQ3_S（0.1439 / 54.81 GB）を `-3.78 GB` 小容量のまま上回ります。
- **English:** High-fidelity 3.00 bpw Sync v2 tier for 64 GB+ RAM / 12 GB+ VRAM PCs (PVG-FITQ2 healed pack `e54c29de4e9b`): achieves `kl_renorm = 0.11040`, `Top-1 = 89.36%`, `PPL = 4.842` across 1,400-window `eval_v4` (1,432,200 positions) at 51.04 GB body (excl. slim 28.80 GB PLE), beating Unsloth UD-IQ3_XXS (0.1157 @ 54.82 GB) and GSQ-RCO IQ3_S (0.1439 @ 54.81 GB).

### モデル仕様 / Specifications

| Item | Value |
|---|---|
| Base Model | [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (**~128B-A6B**, `48L × 512E × D=2560 × ff=640 × top-10`, 120.8B routed experts) |
| Quantization | **FITQ v2.0.0** (`fitq2-v200`, `3.00 bpw`, `srow_dtype=fp32`, `a8_block_size=128`) |
| SyncStrata Compatibility | **Sync-Strata v0.3.0 or later** (`sync settings set model sync-v2-l`) |
| Pack Revision (`models.dist.json`) | `e54c29de4e9b` |
| Pack Payload Size | **47.59 GB (44.32 GiB)** (`experts.v3.bin`: 42.19 GiB / `45,298,243,584` B) |
| Body Size *(Trunk + Dense + Experts, excl. PLE)* | **51.04 GB** *(Trunk 3.45 GB + Pack 47.59 GB、28.80 GB スリム PLE 除く)* |
| Required Shared Repo | [`sync-strata/Sync-v2-shared`](https://huggingface.co/sync-strata/Sync-v2-shared) (33.99 GB (31.65 GiB): `sync-v2-trunk-mix4-safe4p5.gguf` 3.45 GB, slim 0-bit-identical `ple/sync-v2-ple-iq4nl.gguf` 28.80 GB [-3.63 GiB vs legacy common GGUF], `mtp-rt/`, `tokenizer/`, optional 0.91 GB vision `mmproj`; downloaded once and reused across S/M/L/XL) |
| Local Folder Names | Pack: `sync-v2-l` / Shared: `sync-v2-shared` |
| License | **Qwen Community License 1.0** ([`LICENSE`](LICENSE)) |

## 推奨ハードウェア / Recommended Hardware

- **推奨 RAM / VRAM:** 64 GB 以上 / VRAM 12 GB 以上（48 GB+ RAM 環境では VRAM 制約緩和；32 GB + NVMe ハイブリッド動作可）
- **対応 OS / バックエンド:** Windows 10/11・64-bit Linux（AVX2 対応 CPU 必須）
  - **NVIDIA CUDA 12 / 13**（RTX 30 / 40 / 50 シリーズ）
  - **AMD Radeon HIP**（Linux ROCm、RDNA 2 / 3 / 4、RX 9060 XT / R9700 の native `gfx12-generic` + `C26` プリフィル最適化対応）
  - **Vulkan**（Windows / Linux）
- **ストレージ:** 本パック（47.59 GB）+ 共有パーツ（33.99 GB、計約 81.6 GB）。NVMe SSD を推奨します。

## 使い方 / Usage with Sync-Strata v0.3.0+

Sync-Strata アプリのモデル選択画面から **Sync-v2-L** を選ぶと、本パックと [`sync-strata/Sync-v2-shared`](https://huggingface.co/sync-strata/Sync-v2-shared) が自動でダウンロードされます。CLI からは以下で起動できます：

```bash
sync settings set model sync-v2-l
sync up
```

手動配置する場合は、`settings.json` の `models_dir` 配下に本リポジトリの内容を `sync-v2-l/`、共有リポジトリの内容を `sync-v2-shared/` として配置してください。

## 品質ベンチマーク / Quality (`eval_v4` 1,400-Window KLD)

本番 `eval_v4`（8 ドメイン・1,400 ウィンドウ・1,432,200 評価トークン位置、教師モデル: Q8_0 GGUF、主指標 `kl_renorm`、低いほど高品質）による評価結果です。

| Model | Exp BPW | Body GB *(excl. PLE)* | **`kl_renorm` [95% CI]** | p99 KL | Top-1 | PPL |
|---|---:|---:|---|---:|---:|---:|
| Sync-v2-XL | 4.00 | 66.14 | `0.07586` [0.07222, 0.07950] | 1.2400 | 91.28% | 4.913 |
| **Sync-v2-L *(PVG-FITQ2)*** | 3.00 | **51.04** | **`0.11040`** [0.10578, 0.11503] | 1.7377 | **89.36%** | **4.842** |
| Sync-v2-M *(PVG-FITQ2)* | 2.25 | 39.71 | `0.17728` [0.17085, 0.18371] | 2.6203 | 86.27% | 4.934 |
| Sync-v2-S *(PVG-FITQ2)* | 1.75 | 32.16 | `0.26028` [0.25258, 0.26798] | 3.4297 | 82.79% | 5.017 |

**Sync-v2-L 8 ドメイン別 `kl_renorm`** *(raw `kl_mean = 0.106573`, `kl_renorm_mean = 0.110403`, Top-1 `89.363%`, PPL `4.8422`)*:

| `agent` | `code` | `docs` | `english` | `ja_chat` | `ja_docs` | `ja_lit` | `multilingual` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.19616 | 0.06590 | 0.08632 | 0.09950 | 0.05718 | 0.06003 | 0.07027 | 0.07635 |

<details>
<summary>同基準（<code>eval_v4</code> 1,400w・同一教師）における他量子化リファレンス / Reference Baselines on identical <code>eval_v4</code></summary>

| Reference Quantization (Qwen3.8-Flash-Next) | Body GB *(excl. PLE)* | `kl_renorm` | Notes |
|---|---:|---:|---|
| Unsloth UD-Q4_K_XL | 82.52 | `0.0513` | — |
| Basalt NVFP4-DQ6_K | 72.66 | `0.0700` | Top-1 `91.74%`; RTX 50 series only |
| Unsloth UD-IQ4_XS | 64.86 | `0.0872` | — |
| Sync-Strata v0.2.0 Sync-L (legacy) | 49.09 | `0.1025` | Previous generation |
| Unsloth UD-IQ3_XXS | 54.82 | `0.1157` | Top-1 `89.03%` |
| GSQ-RCO IQ3_S | 54.81 | `0.1439` | — |
| Sync-Strata v0.2.0 Sync-M (legacy) | 36.08 | `0.1642` | Previous generation |
| Upstream Strata Gyro-M v1 | 37.55 | `0.2251` | Upstream 0.2.29 default |
| Sync-Strata v0.2.0 Sync-S (legacy) | 29.64 | `0.2268` | Previous generation |
| Upstream Strata Gyro-S v1 | 29.68 | `0.3429` | Upstream 0.2.29 default |

</details>

> *Note:* `Sync v2`（Qwen3.8-Flash-Next）・`Balt v2`（Mistral-5-Nano）・`Melc v2`（Qwen4-35B-A3B）はそれぞれベースモデル・評価セットが異なるため、ファミリー間をまたいで KL 値を直接比較することはできません。

## 速度ベンチマーク / Speed (`jbench`)

| Hardware / OS | Backend / Build | Rnds | **Decode Gmean (tok/s)** | `en / ja / code / json / copy` | **Prefill `4k / 32k / 120k / 220k` (tok/s)** |
|---|---|---:|---:|---|---|
| NVIDIA RTX 3080 12 GB + 32 GB DDR5 (Win 11, ~19 GiB avail RAM*) | CUDA 13 (`915b87570cba`, healed, 30/30 PASS, acc 85.9%) | 3R | **57.35** | 51.7 / 52.4 / 47.5 / 62.1 / 77.5 | 807 / 2,301 / — / — |
| NVIDIA RTX 5090 32 GB (Linux) | CUDA 13 (`9a3cfb6`, identical `byte_delta=0` 3.00 bpw layout) | 3R | **307.25** | 253.2 / 205.8 / 308.9 / 356.5 / 476.9 | 5,699 / 9,524 / 9,953 / 9,366 |

- `*` **RAM 空き容量注記:** 上記 Windows RTX 3080 3R（`57.35 tok/s`・MTP 受理率 `85.88%`・`30/30` PASS）は夕方測定時の空き RAM 約 `18.5–20.5 GiB`（自動割当 `--resident-budget-gib 15.25–16.0`）での実測値です。同一 `byte_delta=0` 3.00 bpw 構造の深夜クリーン環境（空き RAM 約 `24 GiB`・`--resident-budget-gib 19.75`）参考値では **`68.82 tok/s`**（PF `1,027 / 2,548 / 2,392 / 2,437`）を記録しています。

**測定条件 / Benchmark Protocol:**
- 公式 `jbench`（5 タスク `prose-en` / `prose-ja` / `code` / `json` / `copy` × 温度 `t=0, 0.7` の 10 項目幾何平均、`max_tokens=512`、`seed=1`、3 ラウンド中央値；プリフィルは `cache_n=0` の 4 長 `4k / 32k / 120k / 220k`）。
- 全条件 **R10（`--tail-skip 10` / `default_tail_skip=0`・フル精度）**、`--refusal-reduction off`。（※アプリ既定の `default_r` は 7 ですが、公式ベンチマークはフル精度 R10 で統一しています。）
- RTX 3080 Windows 環境: NVIDIA GeForce RTX 3080 12 GB + AMD Ryzen 7 7800X3D + 32 GiB DDR5 + NVMe SSD（Windows 11）。速度は RAM 容量・ストレージ・バックグラウンド負荷に強く依存します。

## ファイル一覧 / Files & Checksums

パック総容量 / Total payload: **47.59 GB (44.32 GiB)** (`47,592,398,812` bytes)。完全なチェックサムは [`SHA256SUMS.txt`](SHA256SUMS.txt) に同梱されています。

| File | Size | SHA-256 (prefix) | Description |
|---|---:|---|---|
| `LICENSE` | 3,235 B | `a0dc422560841fd6` | ライセンス本文 / Upstream license text |
| `MANIFEST.json` | 1,510 B | `1f18bf9c63ef69f3` | パック構成マニフェスト / Pack manifest (file names, byte sizes, SHA-256) |
| `compat-bf16.json` | 36,116 B | `02efffb529190f12` | エンジン読込用 BF16 互換テーブル / BF16 compatibility layout table |
| `dense.bin` | 1,538,035,200 B (1.43 GiB) | `23f06527ca2ebd2d` | 密層ウェイト本体 / Dense weights read by the engine from the pack |
| `dense_nq.bin` | 755,548,160 B (720.55 MiB) | `26c68e7391f15fae` | 補助密層ウェイト（非量子化部）/ Supplementary non-quantized dense weights |
| `dense_nq.txt` | 2,013 B | `486b6ad57421e2d3` | 補助密層メタデータ / Supplementary dense weights metadata |
| `experts.v3.bin` | 45,298,243,584 B (42.19 GiB) | `859d07bcfeb44cbb` | FITQ v2.0.0 量子化 MoE エキスパート本体 / FITQ v2.0.0 routed experts (FP32 s_row, A8 block 128) |
| `experts_k.txt` | 382,912 B | `6c77df15dd4b9a22` | エキスパート別ビット幅・符号帳テーブル / Per-expert bit-width and codebook table |
| `fitq_pack_meta.json` | 18,011 B | `3cf856385eb7b273` | FITQ v2.0.0 コーデック・検証メタデータ / FITQ v2.0.0 codec and verification metadata |
| `hadamard.txt` | 32,756 B | `407511a0cff8ef8d` | Hadamard 回転テーブル / Hadamard rotation table |
| `index.txt` | 93,669 B | `a2150ca2d15ba59f` | テンソルインデックス / Tensor index table |
| `native_experts.txt` | 1,646 B | `ed1849b9c1fe67e0` | ネイティブパックヘッダ / Native expert pack header metadata |
| `SHA256SUMS.txt` | — | — | 全ファイル SHA-256 チェックサム / Full SHA-256 checksums |

## キャリブレーション / Calibration

量子化のキャリブレーションには公開テキスト（コード・ドキュメント・百科事典・多言語・エージェント軌跡等）および作成者自身のチャットログから作成したテキストを使用しています。キャリブレーション用テキスト自体は配布していません。

## クレジット・ライセンス / Credits & License

- **Base Model:** [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team.
- **Engine:** [`Sync-Strata`](https://github.com/hiruhiru2005/sync-strata), forked from [`Strata`](https://github.com/Niko1221/Strata) by Niko1221 and contributors (MIT).
- **Shared Assets:** [`agentionai/Qwen3.8-Flash-Next-Gyro-GGUF`](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) / [`ISTA-DASLab`](https://huggingface.co/ISTA-DASLab) (slim PLE table and optional BF16 `mmproj` in `sync-strata/Sync-v2-shared`).
- **References:** QTIP (Tseng et al., 2024); [`llama.cpp / ggml`](https://github.com/ggml-org/llama.cpp) (MIT).
- **License:** 本リポジトリのファイルは Qwen3.8-Flash-Next からの派生物であり、**Qwen Community License 1.0**（[`LICENSE`](LICENSE), Copyright (c) 2026 Qwen）の下で提供されます。すべての複製物に `LICENSE` を保持してください。月間アクティブユーザー 1 億人超または月間収益 2,000 万米ドル超の商用製品にはモデル名の表示が必要であり、Model-as-a-Service または AI ワークアシスタント事業の商用利用には Qwen からの別途ライセンスが必要です。詳細は `LICENSE` 全文をご確認ください。

### 任意のご支援 / Support (Optional)

Sync-Strata および本モデルは無料です。開発への任意のご支援は [Ko-fi](https://ko-fi.com/hiruhiru2005) にて受け付けています（見返り・特典・優先サポート等はなく、ライセンス条件にも影響しません）。
