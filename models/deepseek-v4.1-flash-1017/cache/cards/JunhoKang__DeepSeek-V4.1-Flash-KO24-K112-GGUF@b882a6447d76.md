---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
language:
- ko
- en
- zh
library_name: gguf
pipeline_tag: text-generation
tags:
- deepseek
- deepseek-v4
- moe
- pruning
- reap
- imatrix
- gguf
- llama.cpp
- korean
---

# DeepSeek-V4.1-Flash-KO24-K112-GGUF  (Korean-preserving 112-expert prune)

**EN** · [한국어는 아래 ↓](#한국어-korean)

A **112-of-384-expert** prune of DeepSeek-V4.1-Flash-1017 (ISTA-DASLab *GSQ-RCO IQ2_XXS* GGUF) whose expert selection explicitly **protects the experts that Korean text routes to**. The 41.51 GiB backbone (shard 1) is uploaded here together with the complete, reproducible recipe (Korean imatrix, per-layer expert list, pruning script, benchmark JSON). The 103 GiB Engram table (shard 2) is **not** re-uploaded — see [Shard 2 / Engram](#shard-2--engram-103-gib-not-uploaded-here).

> Internal name: `DS41-EVO-ULTRA-KO24-K112` (built on 2026-12-13).

## 1. Problem this solves

Public expert statistics for DeepSeek-V4.1-Flash pruning contain no Korean calibration data: [`cliecy/DeepSeek-V4.1-Flash-1017-pruning-eval`](https://huggingface.co/datasets/cliecy/DeepSeek-V4.1-Flash-1017-pruning-eval) is tagged zh/en/ja + code, and [`jackmaxwil/DeepSeek-V4.1-Flash-REAP-stats`](https://huggingface.co/datasets/jackmaxwil/DeepSeek-V4.1-Flash-REAP-stats) is English/agentic/code. A prune ranked only on those statistics can drop experts that Korean tokens rely on.

We saw exactly that on our own previous build (`DS41-EVO-ULTRA-K112`, selected from those two statistics only): Korean prompts were often answered in **Japanese or Chinese** or with broken grammar. (That earlier build is not part of this repo; we make no claim about other people's prunes.) This build adds a Korean routing statistic to the selection, and Korean prompts are answered in Korean **without any `logit_bias` hack**.

## 2. Method

1. **Korean imatrix on the full 384-expert source.** `llama-imatrix` (build b13024) on the ISTA IQ2_XXS 384-expert model, **30 chunks × 512 tokens = 15,360 tokens** of Korean text (mostly encyclopedic prose; provenance of the text is not recorded here, so it is not redistributed). Output: `recipe/ko-imatrix-384.gguf` (per-expert routing counts and activation energy for every layer). 
   ```
   llama-imatrix -m <ISTA IQ2_XXS 00001-of-00006.gguf> -f calib-ko.txt -o ko-imatrix-384.gguf -c 512 -b 512 -ub 128 --chunks 30 --no-ppl -ngl 99 --n-cpu-moe 99 --fit off -fa on -lm mmap --lazy-mode on
   ```
2. **Korean score per expert** = (tokens routed to the expert) × (RMS of its down-projection input), computed from the imatrix. The **top-24 Korean experts of every layer are locked (kept)**.
3. **Guard locks**: top-16 experts per layer by cliecy-REAP and by jackmaxwil-REAP are also locked (so coding/agentic experts are protected as in our earlier "Astra Ultra" selection).
4. **Max-min selection**: the remaining slots (K = 112 per layer, uniform) are filled by maximising the *minimum* retained share across **five metrics** — cliecy routing, jackmaxwil routing, cliecy REAP, jackmaxwil REAP and Korean routing — layer by layer (exact solver in `recipe/reference/optimize_experts.py` + `ko24sel.py`).
5. **Prune**: `recipe/prune_ds41_v2_skipengram.py` copies the chosen experts **bit-exact** (no re-quantisation) from the ISTA IQ2_XXS shards; router rows and expert biases are sliced to match and `expert_count` is rewritten to 112. Compared with our previous ULTRA-K112 selection, on average **≈14.5 of 112 experts per layer were swapped** (mean overlap 97.525 of 112 as recorded in `ko24-comparison.json` = 87.1 %).

Result: 40 layers × 112 experts, 1,042 tensors in shard 1 (41.51 GiB = 44,575,483,744 bytes), per-layer expert sizes mixed IQ1_M / IQ2_XS / IQ2_XXS as in the source.

## 3. Retained-share metrics (mean over 40 layers, %)

Source: `benchmarks/ko24-comparison.json` (Korean imatrix: 30 chunks × 512 = 15,360 tokens).

| Metric | Previous ULTRA-K112 | **KO24-K112 (this repo)** |
|---|---:|---:|
| Korean routing retention, mean | 34.69 | **72.55** |
| Korean routing retention, worst layer | 13.06 (layer 35) | **61.46** (layer 13) |
| Korean weighted score (count × activation), mean | 37.11 | **74.23** |
| Korean weighted score, worst layer | 14.09 | **64.69** |
| Multilingual/general routing (cliecy) | 44.57 | 43.48 |
| Coding/agentic routing (jackmaxwil) | 44.57 | 43.48 |
| Multilingual REAP (cliecy) | 44.57 | 43.48 |
| Coding/agentic REAP (jackmaxwil) | 61.29 | 60.52 |

Korean retention more than doubles; the other four metrics drop by about 0.8–1.1 percentage points. These are *retained-share* statistics of the router/REAP calibration data, **not** task accuracy benchmarks.

## 4. Live verification (llama-server, no logit_bias)

Raw results: `benchmarks/verify-ko24.json`. Settings: temperature 0, seed 1, max_tokens 500, `--reasoning off --jinja`, `-c 2048 --n-cpu-moe 99`, build b13024 on an AMD Ryzen AI Max+ 395 (Radeon 8060S) system with 64 GB unified memory (Windows reported 31.6 GB as system RAM) while two other model servers were resident.

| Prompt | Result | Han / Kana chars | Speed |
|---|---|---|---|
| A. Explain attention to a beginner, in Korean | 334 tokens, fluent Korean (336 Hangul chars) | 0 / 0 | 4.15 tok/s gen |
| B. Greet in Korean, say you don't know the weather | 20 tokens: "안녕하세요. 오늘 서울 날씨는 제가 알 수 없습니다." | 0 / 0 | 4.86 tok/s gen |
| C. "Write only a clean, efficient Python function is_prime(n)." | 294 tokens | – | 2.84 tok/s gen |

**Honest caveats**
- Prompt C: the final `math.isqrt` code is correct, but the model **did not obey "code only"**: it first wrote a flawed version (a bad odd-number skip), then said it was flawed and wrote a corrected version plus explanation. This was run with `--reasoning off`.
- Only **3 prompts** were run. There is no perplexity, MMLU/KMMLU, HumanEval or long-context evaluation. Treat this as a smoke test, not a benchmark.
- The model is IQ1_M/IQ2-class quantisation *and* 70 % of experts removed; expect noticeably lower quality than the full model. Speeds above are for the 99-layers-CPU-MoE low-memory setup.
- GGUF metadata is inherited from the source: `general.size_label` still says "384x212B", but `deepseek41.expert_count` is 112.

## 5. Files

| File | Size | Notes |
|---|---:|---|
| `DS41-EVO-ULTRA-KO24-K112-00001-of-00002.gguf` | 44,575,483,744 B (41.51 GiB) | shard 1: backbone + 112 experts/layer (split.no 0, split.count 2, 1,043 tensors total) |
| `recipe/ko-imatrix-384.gguf` | 1,578,144,640 B (1.47 GiB) | Korean imatrix on the 384-expert source |
| `recipe/optimal-experts-ko24-k112.json` | ≈40 KB | kept original expert IDs (0..383) for each of the 40 layers + metrics |
| `recipe/prune_ds41_v2_skipengram.py` | ≈14 KB | pruner (sanitised copy; tested with `gguf` 0.19.0 and `numpy` 2.5.5) |
| `recipe/reference/optimize_experts.py`, `ko24sel.py` | – | selection solver and the script that produced the JSON; **unsanitised reference** — paths are from our workstation and they need the public cliecy/jackmaxwil statistics downloaded locally |
| `benchmarks/ko24-comparison.json` | – | table in `3 |
| `benchmarks/verify-ko24.json` | – | raw outputs of `4 |
| `benchmarks/DS41-EVO-ULTRA-KO24-K112.prune-report.json` | – | kept IDs per layer, per-matrix byte sizes (local paths removed) |
| **Shard 2** `DS41-EVO-ULTRA-KO24-K112-00002-of-00002.gguf` | **110,595,290,624 B (103.0 GiB)** | **not in this repo**; SHA-256 `7f864e8450795f7efffcd74c7427dbb51c560fcbaeb82bb9eabf9635d17362d9` |

### Shard 2 / Engram (103 GiB, not uploaded here)

Shard 2 contains the single huge Engram tensor (`per_layer_token_embd.weight`). It is **independent of K and of the expert selection**: it is the Engram table of the ISTA source, re-headered as shard 2 of 2 (`split.no=1, split.count=2, split.tensors.count=1043`). The source file is 110,595,290,816 B and shard 2 is 110,595,290,624 B (header-only difference).

To obtain it:

1. Download from [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (MIT) the five files `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000{1..5}-of-00006.gguf` (≈138 GB) and `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110,595,290,816 B). Make a hard link or copy of the Engram file named `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00006-of-00006.gguf` in the same folder (this is how the pruner finds the 6th shard).
2. Run the pruner **without** `SKIP_ENGRAM` (this regenerates shard 1 *and* shard 2; use a new prefix so nothing is overwritten):
   ```
   python recipe/prune_ds41_v2_skipengram.py --src <dir>/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf --keep 112 --expert-json recipe/optimal-experts-ko24-k112.json --out ./regen
   ```
3. Rename `regen-00002-of-00002.gguf` to `DS41-EVO-ULTRA-KO24-K112-00002-of-00002.gguf`, put it next to shard 1 from this repo and check the size/SHA-256 above. (Or simply use the regenerated `regen-0000{1,2}-of-00002.gguf` pair.) You need ≈150 GiB free disk space for the whole procedure.

How we built ours: our KO24 run used `SKIP_ENGRAM=1` and shard 2 is an NTFS hard link to the shard 2 that the same script wrote for our earlier ULTRA-K112 build. We did not re-run step 2 from a clean machine for this upload, so if the byte size or hash differs, please open a discussion.

## 6. Re-pruning any 384-expert DeepSeek-V4.1-Flash quant (≈ minutes)

The pruner copies expert slices bit-exactly, so it works on any 6-shard, 384-expert DeepSeek-V4.1-Flash GGUF of the same layout (`IQ2_XXS`, other ISTA quants, …); we have **only tested the ISTA IQ2_XXS source**.

```
pip install numpy gguf   # tested: gguf 0.19.0, numpy 2.5.5
# backbone only (skip the 103 GiB shard 2):
SKIP_ENGRAM=1 python recipe/prune_ds41_v2_skipengram.py --src <first shard of any 6-shard 384-expert build> --keep 112 --expert-json recipe/optimal-experts-ko24-k112.json --out ./MyKO24-K112
```

(On Windows PowerShell use `$env:SKIP_ENGRAM=1`.) `--dry-run` prints the output sizes without writing. Size ≈ 6.16 GB + 0.3439 GB × K for the ISTA IQ2_XXS source. For another K, re-run the selection with `recipe/ko-imatrix-384.gguf` via `recipe/reference/ko24sel.py` (edit `KO`/`K` and paths) and pass the new JSON with a matching `--keep`.

## 7. Running

Tested with llama.cpp **b13024** (server fingerprint `b13024-2ed8d0971`). Both shards must sit in the same folder; llama.cpp loads shard 2 automatically.

```
llama-server -m DS41-EVO-ULTRA-KO24-K112-00001-of-00002.gguf -ngl 99 --n-cpu-moe 99 --fit off -fa on --cache-type-k f16 --cache-type-v f16 -lm mmap --lazy-mode on -b 256 -ub 64 -t 8 -tb 8 -c 2048 -np 1 --cache-ram 0 --moe-cache-mib 0 --no-repack --no-warmup --jinja --reasoning off --host 127.0.0.1 --port 8286
```

These are the exact flags of our test on a 64 GB unified-memory machine; `--lazy-mode` and `--moe-cache-mib` may be specific to our build — drop any flag your build does not recognise. `-lm mmap` / lazy reading matters so the Engram table is paged from disk rather than loaded.

## 8. Credits and licences

- Base model: [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) — MIT.
- Source quantisation and Engram table: [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) — MIT (kept experts are copied bit-exact from it).
- Pruning tool lineage and mixed-language statistics: [cliecy/DeepSeek-V4.1-Flash-1017-pruning-eval](https://huggingface.co/datasets/cliecy/DeepSeek-V4.1-Flash-1017-pruning-eval) — MIT; `prune_ds41_v2_skipengram.py` is based on cliecy's `prune_experts.py`.
- Agentic/coding REAP statistics: [jackmaxwil/DeepSeek-V4.1-Flash-REAP-stats](https://huggingface.co/datasets/jackmaxwil/DeepSeek-V4.1-Flash-REAP-stats) — licence tag "other (mixed-source-licenses)"; we only used the derived statistics and redistribute none of its files.
- This repository (recipe, selection JSON, Korean imatrix, scripts, benchmark files): MIT, provided as-is with no warranty. The model weights inherit the MIT licence of the sources above.

Independent community work, not affiliated with DeepSeek, ISTA-DASLab, cliecy or jackmaxwil.

---

# 한국어 (Korean)

**DeepSeek-V4.1-Flash-1017(ISTA-DASLab GSQ-RCO IQ2_XXS GGUF)에서 레이어당 384개 전문가 중 112개만 남기되, 한국어 토큰이 라우팅되는 전문가를 우선 보호한 프루닝 모델**입니다. 41.51 GiB 백본(샤드 1)과 재현 레시피 전체(한국어 imatrix, 레이어별 전문가 목록, 프루닝 스크립트, 벤치마크 JSON)를 올렸습니다. 103 GiB Engram 테이블(샤드 2)은 중복 업로드하지 않았으며, 받는 방법은 아래에 있습니다.

## 해결하려는 문제
공개된 프루닝용 통계(cliecy: 중·영·일+코드, jackmaxwil: 영어·에이전트·코드)에는 한국어 보정 데이터가 없습니다. 이 통계만으로 고른 저희의 이전 빌드(ULTRA-K112)는 한국어 질문에 **일본어·중국어로 답하거나 문법이 무너지는** 경우가 있었습니다(다른 사람이 만든 프루닝 모델에 대해서는 주장하지 않습니다). 이번 빌드는 선택 기준에 한국어 라우팅 통계를 추가했고, `logit_bias` 없이도 한국어 질문에 한국어로 답합니다.

## 방법
1. 384전문가 원본(ISTA IQ2_XXS)으로 **한국어 imatrix** 생성: 30청크 × 512토큰 = **15,360토큰**.
2. 전문가별 한국어 점수 = (라우팅 횟수) × (down 입력 RMS). **레이어별 한국어 상위 24개 전문가를 보호(고정)**.
3. cliecy·jackmaxwil REAP 상위 16개씩도 보호(코딩·에이전트 전문가 보호).
4. 나머지 슬롯은 5개 지표(cliecy 라우팅, jackmaxwil 라우팅, cliecy REAP, jackmaxwil REAP, 한국어 라우팅)의 **최솟값을 최대화(max-min)** 하도록 K=112로 채움.
5. 선택된 전문가를 **재양자화 없이 비트 단위로 복사**. 이전 ULTRA-K112 대비 레이어당 평균 약 14.5개(112개 중) 교체.

## 보존율 (40개 층 평균, %)
| 지표 | 기존 ULTRA-K112 | **KO24-K112** |
|---|---:|---:|
| 한국어 라우팅 보존률 평균 | 34.69 | **72.55** |
| 한국어 라우팅 보존률 최저(레이어) | 13.06 (35층) | **61.46** (13층) |
| 한국어 가중 점수 평균 / 최저 | 37.11 / 14.09 | **74.23 / 64.69** |
| 다국어·일반 라우팅 (cliecy) | 44.57 | 43.48 |
| 코딩·에이전틱 라우팅 (jackmaxwil) | 44.57 | 43.48 |
| 코딩·에이전틱 REAP (jackmaxwil) | 61.29 | 60.52 |

한국어 보존률은 2배 이상 올랐고 나머지 지표는 약 0.8~1.1%p 하락했습니다. 이는 보정 데이터 기준 *보존 비율*이며 과제 정확도 벤치마크가 아닙니다.

## 실측 검증 (포트 8286, logit_bias 없음, --reasoning off)
- 어텐션 설명(한국어): 334토큰, 한글 336자·한자 0·가나 0, 4.15 tok/s.
- 서울 날씨 인사(한국어): "안녕하세요. 오늘 서울 날씨는 제가 알 수 없습니다.", 20토큰, 4.86 tok/s.
- 파이썬 `is_prime`: 294토큰, 2.84 tok/s. 최종 `math.isqrt` 코드는 올바르지만 **"코드만 출력" 지시를 어기고**, 처음 쓴 코드가 틀렸다고 스스로 말하며 수정본과 설명을 덧붙였습니다.
- **프롬프트 3개뿐**인 스모크 테스트입니다(perplexity, KMMLU, HumanEval, 장문 평가 없음). IQ1_M/IQ2급 양자화에 전문가 70%를 제거했으므로 원본보다 품질이 낮습니다. GGUF 메타데이터의 `general.size_label`은 원본 그대로 "384x212B"이지만 `expert_count`는 112입니다.

## 샤드 2 (Engram, 103 GiB, 이 저장소에 없음)
샤드 2(110,595,290,624 B, SHA-256 `7f864e8450795f7efffcd74c7427dbb51c560fcbaeb82bb9eabf9635d17362d9`)는 K·전문가 선택과 무관한 ISTA Engram 테이블을 2번째 샤드로 헤더만 바꾼 파일입니다.
1. ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF에서 IQ2_XXS 00001~00005 샤드와 `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`를 받고, Engram 파일을 `…IQ2_XXS-00006-of-00006.gguf` 이름으로 하드링크/복사합니다.
2. `SKIP_ENGRAM` **없이** `prune_ds41_v2_skipengram.py --keep 112 --expert-json recipe/optimal-experts-ko24-k112.json --out ./regen` 실행 → `regen-00002-of-00002.gguf`가 샤드 2입니다.
3. 이를 `DS41-EVO-ULTRA-KO24-K112-00002-of-00002.gguf`로 이름을 바꿔 샤드 1과 같은 폴더에 둡니다(크기·SHA-256 확인). 여유 디스크 약 150 GiB 필요.
저희는 이전 빌드에서 만든 샤드 2를 NTFS 하드링크로 재사용했으며, 깨끗한 환경에서 2단계를 다시 실행해 확인하지는 않았습니다. 값이 다르면 Discussions에 알려 주세요.

## 다른 양자화로 다시 프루닝
`SKIP_ENGRAM=1 python recipe/prune_ds41_v2_skipengram.py --src <6샤드 384전문가 GGUF 첫 샤드> --keep 112 --expert-json recipe/optimal-experts-ko24-k112.json --out ./MyKO24-K112` (ISTA IQ2_XXS만 테스트했습니다.) 다른 K는 `recipe/ko-imatrix-384.gguf`와 `recipe/reference/ko24sel.py`로 선택을 다시 계산하세요.

## 실행
llama.cpp **b13024**에서 테스트했으며 위 7절의 명령/플래그를 그대로 사용했습니다(64GB 통합 메모리, `--n-cpu-moe 99`, 컨텍스트 2048). 두 샤드는 같은 폴더에 두어야 합니다.

## 출처 및 라이선스
DeepSeek-V4.1-Flash-1017(MIT), ISTA-DASLab GSQ-RCO GGUF(MIT, 전문가 비트 단위 복사), cliecy(MIT; 프루닝 도구·혼합언어 통계), jackmaxwil(라이선스 "other/mixed-source-licenses"; 파생 통계만 사용, 파일은 재배포하지 않음). 이 저장소의 레시피·스크립트·imatrix는 MIT, 보증 없음. DeepSeek, ISTA-DASLab, cliecy, jackmaxwil과 무관한 커뮤니티 작업입니다.
