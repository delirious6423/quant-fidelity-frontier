---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/sync-strata/Sync-v2-S/blob/main/LICENSE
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

# Qwen3.8-Flash-Next Sync-v2-S (FITQ v2.0.0)

> **Important / ご注意:** 本リポジトリは **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) v0.3.0 以降**（[Strata](https://github.com/Niko1221/Strata) のフォーク）専用の **FITQ v2.0.0** 量子化エキスパートパックです。**スタンドアロン GGUF ではないため、`llama.cpp` や上流 Strata では読み込めません。**  
> This is a **FITQ v2.0.0** (`1.75 bpw`) quantized expert pack of **Qwen3.8-Flash-Next (~128B-A6B)** built exclusively for **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) v0.3.0+**. **This is not a standalone GGUF: it does not load in `llama.cpp` or upstream Strata.**

## 概要 / Overview

- **日本語:** **Qwen3.8-Flash-Next**（**約 128B-A6B**、`48 層 × 512 エキスパート × D=2560 × ff=640 × top-10`、ルーテッドエキスパート 120.8B パラメータ）を **FITQ v2.0.0**（`1.75 bpw`・FP32 `s_row`・A8 block 128）で量子化したパックです。32 GB RAM / 12 GB+ VRAM（または 48 GB+ RAM）向けの最軽量・最速 Sync v2 ティアです（PVG-FITQ2 修復済みパック `979d9d9deef1`）。本体 **32.16 GB**（28.80 GB スリム PLE 除く）で 1,400 ウィンドウ `eval_v4` **`kl_renorm = 0.26028`・Top-1 `82.79%`・PPL `5.017`** を達成し、上流 Strata Gyro-S v1（0.3429）・Gyro-S v2（0.2918）および GSQ-RCO IQ2_XS（0.3217 / 39.21 GB）を大きく上回ります。Windows RTX 3080 3R で **`155.7 tok/s`（v0.2.0 `Sync-S` 比 +49%・30/30 PASS・Vulkan RC2 `45.2 tok/s`）**、RTX 5090 32 GB 3R で **`446.5 tok/s`（30/30 PERFECT）** を記録しています。
- **English:** Lightest and fastest Sync v2 tier for 32 GB+ RAM / 12 GB+ VRAM PCs (PVG-FITQ2 healed pack `979d9d9deef1`): achieves `kl_renorm = 0.26028`, `Top-1 = 82.79%`, `PPL = 5.017` across 1,400-window `eval_v4` at 32.16 GB body (excl. slim 28.80 GB PLE), decisively beating Upstream Strata Gyro-S v1 (0.3429), Gyro-S v2 (0.2918), and GSQ-RCO IQ2_XS (0.3217 @ 39.21 GB). Hits 155.7 tok/s (+49% vs v0.2.0 Sync-S, 30/30 PASS; Vulkan RC2 45.2 tok/s) on Windows RTX 3080 12 GB + 32 GB RAM and 446.5 tok/s (30/30 PERFECT) on RTX 5090 32 GB.

### モデル仕様 / Specifications

| Item | Value |
|---|---|
| Base Model | [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (**~128B-A6B**, `48L × 512E × D=2560 × ff=640 × top-10`, 120.8B routed experts) |
| Quantization | **FITQ v2.0.0** (`fitq2-v200`, `1.75 bpw`, `srow_dtype=fp32`, `a8_block_size=128`) |
| SyncStrata Compatibility | **Sync-Strata v0.3.0 or later** (`sync settings set model sync-v2-s`) |
| Pack Revision (`models.dist.json`) | `979d9d9deef1` |
| Pack Payload Size | **28.72 GB (26.75 GiB)** (`experts.v3.bin`: 24.61 GiB / `26,424,080,384` B) |
| Body Size *(Trunk + Dense + Experts, excl. PLE)* | **32.16 GB** *(Trunk 3.45 GB + Pack 28.72 GB、28.80 GB スリム PLE 除く)* |
| Required Shared Repo | [`sync-strata/Sync-v2-shared`](https://huggingface.co/sync-strata/Sync-v2-shared) (33.99 GB (31.65 GiB): `sync-v2-trunk-mix4-safe4p5.gguf` 3.45 GB, slim 0-bit-identical `ple/sync-v2-ple-iq4nl.gguf` 28.80 GB [-3.63 GiB vs legacy common GGUF], `mtp-rt/`, `tokenizer/`, optional 0.91 GB vision `mmproj`; downloaded once and reused across S/M/L/XL) |
| Local Folder Names | Pack: `sync-v2-s` / Shared: `sync-v2-shared` |
| License | **Qwen Community License 1.0** ([`LICENSE`](LICENSE)) |

## 推奨ハードウェア / Recommended Hardware

- **推奨 RAM / VRAM:** 32 GB 以上 / VRAM 12 GB 以上（48 GB+ RAM 環境では VRAM 制約緩和）
- **対応 OS / バックエンド:** Windows 10/11・64-bit Linux（AVX2 対応 CPU 必須）
  - **NVIDIA CUDA 12 / 13**（RTX 30 / 40 / 50 シリーズ）
  - **AMD Radeon HIP**（Linux ROCm、RDNA 2 / 3 / 4、RX 9060 XT / R9700 の native `gfx12-generic` + `C26` プリフィル最適化対応）
  - **Vulkan**（Windows / Linux）
- **ストレージ:** 本パック（28.72 GB）+ 共有パーツ（33.99 GB、計約 62.7 GB）。NVMe SSD を推奨します。

## 使い方 / Usage with Sync-Strata v0.3.0+

Sync-Strata アプリのモデル選択画面から **Sync-v2-S** を選ぶと、本パックと [`sync-strata/Sync-v2-shared`](https://huggingface.co/sync-strata/Sync-v2-shared) が自動でダウンロードされます。CLI からは以下で起動できます：

```bash
sync settings set model sync-v2-s
sync up
```

手動配置する場合は、`settings.json` の `models_dir` 配下に本リポジトリの内容を `sync-v2-s/`、共有リポジトリの内容を `sync-v2-shared/` として配置してください。

## 品質ベンチマーク / Quality (`eval_v4` 1,400-Window KLD)

本番 `eval_v4`（8 ドメイン・1,400 ウィンドウ・1,432,200 評価トークン位置、教師モデル: Q8_0 GGUF、主指標 `kl_renorm`、低いほど高品質）による評価結果です。

| Model | Exp BPW | Body GB *(excl. PLE)* | **`kl_renorm` [95% CI]** | p99 KL | Top-1 | PPL |
|---|---:|---:|---|---:|---:|---:|
| Sync-v2-XL | 4.00 | 66.14 | `0.07586` [0.07222, 0.07950] | 1.2400 | 91.28% | 4.913 |
| Sync-v2-L *(PVG-FITQ2)* | 3.00 | 51.04 | `0.11040` [0.10578, 0.11503] | 1.7377 | 89.36% | 4.842 |
| Sync-v2-M *(PVG-FITQ2)* | 2.25 | 39.71 | `0.17728` [0.17085, 0.18371] | 2.6203 | 86.27% | 4.934 |
| **Sync-v2-S *(PVG-FITQ2)*** | 1.75 | **32.16** | **`0.26028`** [0.25258, 0.26798] | 3.4297 | **82.79%** | **5.017** |

**Sync-v2-S 8 ドメイン別 `kl_renorm`** *(raw `kl_mean = 0.254325`, `kl_renorm_mean = 0.260279`, Top-1 `82.790%`, PPL `5.0172`)*:

| `agent` | `code` | `docs` | `english` | `ja_chat` | `ja_docs` | `ja_lit` | `multilingual` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.36465 | 0.16820 | 0.22513 | 0.28893 | 0.17686 | 0.18724 | 0.21086 | 0.25162 |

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
| NVIDIA RTX 3080 12 GB + 32 GB DDR5 (Win 11) | CUDA 13 (`915b87570cba`, healed, 30/30 PASS, acc 76.6%) | 3R | **155.70** *(R2: 160.82)* | 117.4 / 114.3 / 151.9 / 181.6 / 247.3 | 1,882 / 2,723 / — / — |
| NVIDIA RTX 3080 12 GB + 32 GB DDR5 (Win 11) | Vulkan RC2 (`cb5e838b11da`, healed, 30/30 PASS, acc 84.4%) | 3R | **45.23** *(R3: 45.70)* | 34.5 / 36.2 / 39.3 / 42.8 / 90.0 | 107 / 514 / — / — |
| NVIDIA RTX 5090 32 GB (Linux) | CUDA 13 (`9a3cfb6`, healed, **30/30 PERFECT**) | 3R | **446.48** | 321.9 / 275.1 / 453.6 / 544.4 / 811.3 | 6,905 / 9,434 / 10,057 / 9,445 |
| AMD Radeon RX 9060 XT 16 GB (Ubuntu, ROCm 10.2, native `gfx12-generic`) | HIP `C26` (`dd40295`, pre-heal 1.75 bpw arch check) | 1R | *62.2* *(15 GiB RAM)* / *75.2* *(30.7 GiB RAM)* | Pre-heal 1.75 bpw C26 prefill A/B (`0` NaN) | **720 / 889** / — / — |

- Windows RTX 3080 CUDA 13 3R（クリーン RAM `22.5 GiB` 空き・`--resident-budget-gib 17.75–18.0`・`30/30` PASS・`foreign=0`）は **`155.70 tok/s`**（R1 `151.61` / R2 **`160.82`** / R3 `155.99`・MTP 受理率 `76.57%` [+0.82 pp]・PF 4k `1,881.5` [+11.5%] / 32k `2,722.7` [+4.2%]）を達成し、v0.2.0 `Sync-S`（`104.4 tok/s`）比 **+49%** 高速化しました。
- **AMD RX 9060 XT 16 GB (`gfx1200`) `C26-HIP-PREFILL` A/B（修復前 1.75 bpw 同一アーキテクチャ検証）:** native `gfx12-generic`（`HSA_OVERRIDE_GFX_VERSION` 不要）で PF 4K `649.6 -> 720.1 tok/s` (**+10.9%**)、PF 32K `806.5 -> 889.3 tok/s` (**+10.3%**)、`--refusal-reduction on × --script-guard auto` 完走（`foreign=0`）を確認済みです。

**測定条件 / Benchmark Protocol:**
- 公式 `jbench`（5 タスク `prose-en` / `prose-ja` / `code` / `json` / `copy` × 温度 `t=0, 0.7` の 10 項目幾何平均、`max_tokens=512`、`seed=1`、3 ラウンド中央値；プリフィルは `cache_n=0` の 4 長 `4k / 32k / 120k / 220k`）。
- 全条件 **R10（`--tail-skip 10` / `default_tail_skip=0`・フル精度）**、`--refusal-reduction off`。（※アプリ既定の `default_r` は 7 ですが、公式ベンチマークはフル精度 R10 で統一しています。）
- RTX 3080 Windows 環境: NVIDIA GeForce RTX 3080 12 GB + AMD Ryzen 7 7800X3D + 32 GiB DDR5 + NVMe SSD（Windows 11）。速度は RAM 容量・ストレージ・バックグラウンド負荷に強く依存します。

## ファイル一覧 / Files & Checksums

パック総容量 / Total payload: **28.72 GB (26.75 GiB)** (`28,718,208,721` bytes)。完全なチェックサムは [`SHA256SUMS.txt`](SHA256SUMS.txt) に同梱されています。

| File | Size | SHA-256 (prefix) | Description |
|---|---:|---|---|
| `LICENSE` | 3,235 B | `a0dc422560841fd6` | ライセンス本文 / Upstream license text |
| `MANIFEST.json` | 1,616 B | `5573e5d2d7fee975` | パック構成マニフェスト / Pack manifest (file names, byte sizes, SHA-256) |
| `compat-bf16.json` | 36,116 B | `02efffb529190f12` | エンジン読込用 BF16 互換テーブル / BF16 compatibility layout table |
| `dense.bin` | 1,538,035,200 B (1.43 GiB) | `23f06527ca2ebd2d` | 密層ウェイト本体 / Dense weights read by the engine from the pack |
| `dense_nq.bin` | 755,548,160 B (720.55 MiB) | `26c68e7391f15fae` | 補助密層ウェイト（非量子化部）/ Supplementary non-quantized dense weights |
| `dense_nq.txt` | 2,013 B | `486b6ad57421e2d3` | 補助密層メタデータ / Supplementary dense weights metadata |
| `experts.v3.bin` | 26,424,080,384 B (24.61 GiB) | `81eaca20efebf403` | FITQ v2.0.0 量子化 MoE エキスパート本体 / FITQ v2.0.0 routed experts (FP32 s_row, A8 block 128) |
| `experts_k.txt` | 358,335 B | `a64141cbe7ad8c0e` | エキスパート別ビット幅・符号帳テーブル / Per-expert bit-width and codebook table |
| `fitq_pack_meta.json` | 15,746 B | `35e49f5060828036` | FITQ v2.0.0 コーデック・検証メタデータ / FITQ v2.0.0 codec and verification metadata |
| `hadamard.txt` | 32,657 B | `ccbaca0a5a88a724` | Hadamard 回転テーブル / Hadamard rotation table |
| `index.txt` | 93,669 B | `a2150ca2d15ba59f` | テンソルインデックス / Tensor index table |
| `native_experts.txt` | 1,590 B | `1d307cfe4e15e1e7` | ネイティブパックヘッダ / Native expert pack header metadata |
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
