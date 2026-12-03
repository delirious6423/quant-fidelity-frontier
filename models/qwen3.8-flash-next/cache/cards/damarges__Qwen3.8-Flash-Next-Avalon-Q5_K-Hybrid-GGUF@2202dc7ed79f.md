---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
  - freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - avalon
  - quantization
  - mixture-of-experts
  - rocm
---

![Avalon Q5_K Hybrid cover](avalon-cover.png)

# Qwen3.8-Flash-Next Avalon Q5_K Hybrid

Avalon-packed GGUF with selected routed experts quantized at higher precision.
The build starts from the published Avalon IQ3_KS layout and re-quantizes the
up and gate projections of 27 layers from Qwen's original BF16 tensors to `Q5_K`.
It preserves the corresponding down projections and every other tensor payload.
The 33 model shards total **107.19 GB (99.83 GiB)**, compared with 94.85 GB
(88.33 GiB) for the Avalon IQ3_KS source. The filename label `IQ5KM` is a build
identifier. The added GGML quantization type is `Q5_K`.

**Research variant for BF16 fidelity.** Relative to Avalon IQ3_KS, mean KL
divergence from BF16 was **18.0% lower on WikiText-2** (25,500 positions)
and **1.46% lower on the pooled Python, Rust and SQL sample** (1,795 positions).
KL rose on Python and fell on Rust and SQL. [WikiText-2 measurements](benchmarks/bf16-distribution.json) ·
[Code measurements](benchmarks/bf16-code-distribution.json)

**Mixed task results.** In paired runs with a 32,768-token output budget
and thinking disabled, both variants passed **31/32 HumanEval+** tasks and
retrieved **15/15 RepoQA** functions. Across two fixed LiveCodeBench
samples, **IQ3_KS passed 15/28** and **Q5_K Hybrid passed 13/28**.
Q5_K alone passed three tasks and IQ3_KS alone passed five.
[Paired coding results](benchmarks/coding-full32k.json) ·
[RepoQA results](benchmarks/repoqa-32k.json)

## Inference speed

Both variants ran on one AMD Radeon RX 7900 XTX (24 GiB VRAM) with a Ryzen 7
5700G and 93.6 GiB available system RAM, using the same Avalon ROCm binary
based on [`dd02d7d`](https://github.com/freriadoc/Avalon/commit/dd02d7d97cee24cca4c263b2823eb6cd6a6d7836) with a local image-cache patch.
The runs used a 262,144-token context, Q8_0 KV, one sequence, batch and microbatch
32,768 and the same Avalon MTP draft with up to two draft tokens. The expert
cache and its upstream ranking were enabled. Prompt reuse was disabled.
Results are medians of two runs per model and length, with 128 output tokens per
run. The longer prompt leaves 512 context tokens of headroom.

| Input tokens | Metric (tok/s) | Avalon IQ3_KS | Q5_K Hybrid | Change |
|---:|---|---:|---:|---:|
| 131,072 | Prefill | 3,689.44 | 3,037.00 | -17.68% |
| 131,072 | Decode | 79.98 | 67.46 | -15.66% |
| 261,632 | Prefill | 3,422.50 | 3,304.49 | -3.45% |
| 261,632 | Decode | 66.95 | 73.19 | +9.32% |

![Long-context prefill and decode](long-context-speed.png)

The Q5_K Hybrid exceeded 1,000 prefill tok/s in each run. At the longer
length, the IQ3_KS decode runs ranged from 48.67 to 85.23 tok/s. That variation
and the sample size make a decode advantage inconclusive. The workload is
synthetic. Prompt composition, expert routing and MTP acceptance can change
throughput. On this host Avalon automatically disabled its RAM prompt cache
for the larger hybrid. The benchmark requested fresh prompt processing for both models.

## Quality

Against the same original BF16 weights, the normalized squared weight error
(`sum((quantized − BF16)²) / sum(BF16²)`) averaged **2.114%** for
Avalon IQ3_KS and **0.134%** for the Q5_K Hybrid, a **93.7%**
reduction. This measures 5,898,240 BF16 values from six modified layers,
with six sampled experts and 32 rows per projection in each layer. The table
and graph use equal weighting per sampled layer and projection.

| Sampled weight error | Original BF16 | Avalon IQ3_KS | Q5_K Hybrid |
|---|---:|---:|---:|
| Mean NMSE | 0% | 2.114% | 0.134% |

![Sampled quantization error relative to BF16](weight-error.png)

Perplexity was measured with the same Avalon `llama-perplexity` build, 8
blocks of 2,048 tokens per corpus, 8,184 scored tokens per corpus, Q8_0 KV and
MTP disabled. Lower is better.

| Test corpus | Avalon IQ3_KS | Q5_K Hybrid | Change |
|---|---:|---:|---:|
| WikiText-2 raw test | 2.0357 | 2.0110 | -1.21% |
| AtomicChat neutral German prose | 5.4334 | 5.4220 | -0.21% |
| CPython `argparse.py` | 1.0800 | 1.0788 | -0.11% |

![Paired perplexity comparison](perplexity.png)

These fixed next-token tests measure prediction on three small corpora.
The WikiText-2 distribution comparison below also includes BF16 reference
perplexity. BF16 inference throughput was outside this hardware comparison.

<!-- BEGIN AVALON CODING-FULL32K -->
### Full coding rerun with 32K output

Both models generated one response per task with the same 32,768-token output
budget, 262,144-token context, greedy decoding, seed 42, Q8_0 KV, MTP off and
thinking off. The rerun covered every task from the original sample, including
earlier passes and failures, plus a separate set of 16 medium or hard tasks
fixed ahead of inference. These are sample results. HumanEval+ requires every
base and additional test to pass. LiveCodeBench requires every public and
hidden test to pass. [EvalPlus](https://github.com/evalplus/evalplus) ·
[LiveCodeBench v6 data](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505)

| Benchmark | Tasks | Avalon IQ3_KS | Q5_K Hybrid | IQ3_KS only | Q5_K only |
|---|---:|---:|---:|---:|---:|
| HumanEval+ | 32 | 31/32 | 31/32 | 0 | 0 |
| LiveCodeBench v6 · original | 12 | 6/12 | 5/12 | 2 | 1 |
| ↳ Hard tasks | 6 | 2/6 | 1/6 | 2 | 1 |
| LiveCodeBench v6 · fresh | 16 | 9/16 | 8/16 | 3 | 2 |
| ↳ Hard tasks | 8 | 4/8 | 3/8 | 3 | 2 |

![Paired coding results with 32K output](benchmarks/coding-full32k.png)

| Benchmark | IQ3_KS cap hits | Q5_K cap hits | IQ3_KS median output | Q5_K median output |
|---|---:|---:|---:|---:|
| HumanEval+ | 0 | 0 | 220 tokens | 220 tokens |
| LiveCodeBench v6 · original | 0 | 0 | 1,516 tokens | 841 tokens |
| LiveCodeBench v6 · fresh | 0 | 0 | 1,749 tokens | 2,528 tokens |

[Paired task results](benchmarks/coding-full32k-per-task.csv) ·
[Protocol and aggregate metrics](benchmarks/coding-full32k.json)
<!-- END AVALON CODING-FULL32K -->

<!-- BEGIN AVALON CODING-THINKING -->
### LiveCodeBench Thinking retest

We reran all 8 tasks where the two Avalon models disagreed across the original 28 LiveCodeBench tasks. All 8 selected tasks were rated hard. Both models used the same prompts and Avalon ROCm build (dd02d7d with the local image-cache patch), with a 262,144-token context, Q8_0 K/V, seed 42 and temperature 0. The engine ran without speculative decoding and each request disabled prompt caching. The original run had Thinking disabled. The retest enabled Thinking and answer-room with a 32,768-token cap on combined reasoning and answer tokens. The results describe these eight previously discordant tasks.

| Run | Pairs | IQ3_KS passed | Q5_K Hybrid passed | Both | IQ3_KS only | Q5_K Hybrid only | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 32K | 8 | 5 | 3 | 0 | 5 | 3 | 0 |
| Thinking 32K | 8 | 8 | 8 | 8 | 0 | 0 | 0 |

Both models passed all 340 individual tests in the Thinking retest.

| Task | Original 32K | Thinking 32K |
| --- | --- | --- |
| leetcode/3744 | IQ3_KS only | Both pass |
| leetcode/3717 | IQ3_KS only | Both pass |
| leetcode/3777 | Q5_K Hybrid only | Both pass |
| leetcode/3697 | Q5_K Hybrid only | Both pass |
| leetcode/3789 | IQ3_KS only | Both pass |
| leetcode/3674 | IQ3_KS only | Both pass |
| leetcode/3696 | IQ3_KS only | Both pass |
| leetcode/3770 | Q5_K Hybrid only | Both pass |

All 16 Thinking responses ended with a regular stop. The 64K retry set was empty.
Times are measured per request, including prefill and generation. Reasoning and visible-answer counts record whether each field was present.

| Run | Model | Length stops | Reasoning present | Visible answer present | Median request | Total request time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original 32K | Avalon IQ3_KS | 0 | — | — | 43.8 s | 407.0 s |
| Original 32K | Avalon Q5_K Hybrid | 0 | — | — | 58.7 s | 578.3 s |
| Thinking 32K | Avalon IQ3_KS | 0 | 8 | 8 | 355.1 s | 2587.4 s |
| Thinking 32K | Avalon Q5_K Hybrid | 0 | 8 | 8 | 338.0 s | 2631.1 s |

As a secondary check, we subtracted the retokenized visible answer from the reported completion count. The estimate includes protocol tokens. At 32K, the 24,594-token pattern is consistent with the 24,576-token answer-room budget and protocol overhead. This pattern occurred in 5 IQ3_KS and 4 Q5_K Hybrid requests. The engine can end the reasoning phase at its budget and still report a regular completion stop.

[Per-task results and protocol](benchmarks/coding-thinking.json)
<!-- END AVALON CODING-THINKING -->

<!-- BEGIN AVALON CODING-32K -->
### Matched 32K coding retry

Both variants retried the same union of tasks where either model failed or
reached the output limit in the first run. The follow-up kept the inputs and
grading rules and used a 65,536-token context, greedy decoding, seed 42, no
thinking or MTP, and up to 32,768 generated tokens per attempt.

| Evaluation subset | IQ3_KS | Q5_K Hybrid |
|---|---:|---:|
| HumanEval+ | 0/1 | 0/1 |
| LiveCodeBench v6 | 3/9 | 3/9 |

![Paired coding follow-up with 32K output](benchmarks/coding-32k.png)

In the LiveCodeBench retry, both passed 2 tasks,
IQ3_KS alone passed 1, Q5_K Hybrid alone passed
1, and neither passed 5.
The 32K cap was reached in 0 IQ3_KS and
0 Q5_K Hybrid attempts on this subset.
Across all ten matched retry tasks, IQ3_KS generated 20,744 output tokens
and Q5_K Hybrid generated 36,826. The median was 2,382 and 2,505 tokens
per task, respectively.

This is a selected follow-up on earlier failures and truncations.
[Per-task data](benchmarks/coding-32k-per-task.csv)
<!-- END AVALON CODING-32K -->

<!-- BEGIN AVALON DEEPSWE -->
### DeepSWE v1.1 repository pilot

The variants used the same local tool-calling agent against fresh repository
environments and the original task verifiers. Each task allowed 16 model
calls, 720 seconds for the agent, and up to 32,768 generated tokens per call.
Both ran with the same Avalon binary, seed 42, 65,536-token context and MTP
disabled. The three tasks are a local pilot under this budget.
[Official benchmark tasks](https://github.com/datacurve-ai/deep-swe/tree/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea)

| Task | Avalon IQ3_KS | Avalon Q5_K Hybrid |
|---|---:|---:|
| `adaptix-name-mapping-aliases` | Fail (0/44 target tests) | Fail (0/44 target tests) |
| `aiomonitor-task-snapshots-diff` | Fail (0/53 target tests) | Fail (0/53 target tests) |
| `cliffy-config-file-parsing` | Fail (0/37 target tests) | Fail (0/37 target tests) |
| **Passed** | **0/3** | **0/3** |

[Per-task runs](benchmarks/deepswe.csv)
<!-- END AVALON DEEPSWE -->

<!-- BEGIN AVALON BF16-DISTRIBUTION -->
### Token distribution fidelity against BF16

The two Avalon variants were scored against the same published BF16
log-probabilities for Qwen3.8-Flash-Next on WikiText-2. The reference covers
100 windows of 512 tokens and 25,500 scored positions. The 131 BF16 weight
shards match the source used by this build by SHA-256. The reference was
captured with upstream llama.cpp and the two candidates were scored with the
same Avalon ROCm executable and FP16 KV cache. The reference file encodes
full-vocabulary log probabilities in llama.cpp's compact 16-bit format.
[Reference file and checksum](https://huggingface.co/datasets/jesdga/basalt-kld-bases/tree/50798d4037e351269c35ef0bd4677ecfd7080b63) ·
[Reference capture protocol](https://github.com/T-Crypt/halocline#quality-against-bf16)

| Metric | Avalon IQ3_KS | Avalon Q5_K Hybrid |
|---|---:|---:|
| Mean KL (nats), lower is closer | 0.135132 | 0.110805 |
| 99th percentile KL (nats), lower is closer | 1.588237 | 1.278616 |
| 99.9th percentile KL (nats), lower is closer | 3.678051 | 3.054872 |
| Top-1 agreement (%), higher is closer | 88.165 | 89.227 |
| Perplexity, lower is better | 3.343532 | 3.325634 |

The Q5_K Hybrid reduced mean KL by **18.0%** and 99th-percentile KL
by **19.5%**. Top-1 agreement increased by **1.06 percentage points**.

BF16 reference perplexity on these positions was **3.273272**.

![KL divergence and top-token agreement against BF16](benchmarks/bf16-distribution.png)

KL measures closeness to the reference token distribution on this corpus.
The coding tests above measure whether generated solutions work.
[Measurement data](benchmarks/bf16-distribution.json)
<!-- END AVALON BF16-DISTRIBUTION -->

<!-- BEGIN AVALON SWE-BENCH-VERIFIED -->
### SWE-bench Verified v5 repository pilot

The variants used the same local tool-calling agent against fresh repository
environments and the original task verifiers. Each task allowed 16 model
calls, 720 seconds for the agent, and up to 32,768 generated tokens per call.
Both ran with the same Avalon binary, seed 42, 65,536-token context and MTP
disabled. The three tasks are a local pilot under this budget.
[Official benchmark tasks](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/tree/78f471bf655a3137b2e8a75af1501690ec009ec3)

| Task | Avalon IQ3_KS | Avalon Q5_K Hybrid |
|---|---:|---:|
| `astropy__astropy-12907` | Pass | Pass |
| `django__django-10554` | Fail | Fail |
| `scikit-learn__scikit-learn-13142` | Pass | Pass |
| **Passed** | **2/3** | **2/3** |

![Paired SWE-bench Verified v5 results](benchmarks/swe-bench-verified.png)

[Per-task runs](benchmarks/swe-bench-verified.csv)
<!-- END AVALON SWE-BENCH-VERIFIED -->

<!-- BEGIN AVALON REPOQA-32K -->
### Long-context code retrieval

RepoQA Searching Needle Function measures whether a model can locate a function from its description and reproduce it from the supplied repository context. The coding benchmarks above measure executable solution correctness separately. The official grader extracts code with Tree-sitter when possible and requires both the correct top match and BLEU of at least 0.8. [RepoQA](https://github.com/evalplus/repoqa/tree/ae876deb1365dbf5a15b0533723c8ed123eee586) · [Dataset release](https://github.com/evalplus/repoqa_release/releases/tag/2024-06-23)

We gave Avalon IQ3_KS and the Q5_K Hybrid the same frozen prompts from PyTorch Geometric and date-fns. Both used the same Avalon build, 262,144-token context, Q8_0 KV, temperature 0, seed 42, thinking and MTP disabled, and a 32,768-token output cap. Each request asked Avalon to process its prompt afresh. The 32K and 128K bands refer to target code lengths under the official CodeLlama tokenizer. The table gives actual templated Avalon input lengths.

| Code context target | Avalon input tokens | Avalon IQ3_KS | Q5_K Hybrid | Change | Both pass | IQ3_KS only | Q5_K only | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 26,208–28,442 | 8/8 | 8/8 | +0.0 pp | 8 | 0 | 0 | 0 |
| 128K | 105,059–113,544 | 7/7 | 7/7 | +0.0 pp | 7 | 0 | 0 | 0 |

![Paired RepoQA function retrieval by context band](benchmarks/repoqa-32k.png)

| Code context target | IQ3_KS median end-to-end | Q5_K median end-to-end | Paired median Q5_K − IQ3_KS | IQ3_KS capped | Q5_K capped |
|---|---:|---:|---:|---:|---:|
| 32K | 11.7 s | 9.3 s | +0.34 s | 0 | 0 |
| 128K | 34.6 s | 33.6 s | +0.91 s | 0 | 0 |

End-to-end time includes both prompt processing and generation. The paired median uses a Q5_K minus IQ3_KS difference for each individual task. Median output lengths were 250.5 and 74 tokens at 32K and 211 and 56 tokens at 128K for IQ3_KS and Q5_K respectively.

| Code context target | IQ3_KS prefill | Q5_K prefill |
|---|---:|---:|
| 32K | 7.4 s (3,736 tok/s) | 8.0 s (3,463 tok/s) |
| 128K | 29.0 s (3,735 tok/s) | 31.2 s (3,467 tok/s) |

Prefill uses unique input/output token-count matches to Avalon engine logs for every request. Seconds are per-task medians. Throughput divides total input tokens by total prefill time.

One date-fns task reached 108,532 CodeLlama tokens at its selected position and fell below the preregistered 90% coverage threshold for 128K. It remains in the 32K group. These scores describe the fixed subsets. [Per-task results](benchmarks/repoqa-32k.json)
<!-- END AVALON REPOQA-32K -->

<!-- BEGIN AVALON LOOPED-AMD-CODING -->
### Looped T1 and T2 on AMD Radeon RX 7900 XTX

This paired run compares one pass through the Unsloth Qwen3.8-Flash-Next UD-IQ4_XS base model (T1) with two passes through the recurrent core using the Looped adapter (T2). Both variants use the same Unsloth weights and Strata HIP binary. The Avalon IQ3_KS and Q5_K Hybrid measurements use their own weights and runtimes.

The benchmark uses the same 12 LiveCodeBench v6 function-call tasks in each arm, with six medium and six hard tasks. Strata loaded each model once. T1 ran first, followed by T2, with the same task order. The context was 65,536 tokens and the cap was 32,768 generated tokens per answer. Both arms used greedy decoding with seed 42 and an int8 KV cache. Thinking, MTP and prompt reuse were disabled. Pass@1 requires passing all tests on the first attempt.

| Score | T1 | T2 |
| --- | ---: | ---: |
| All tasks | 5/12 (41.7%) | 5/12 (41.7%) |
| Medium | 4/6 | 3/6 |
| Hard | 1/6 | 2/6 |
| Total generated tokens | 15,232 | 6,978 |

| Paired result | Count | Task IDs |
| --- | ---: | --- |
| Both passed | 4 | `leetcode/3750`, `leetcode/3809`, `leetcode/3793`, `leetcode/3744` |
| T1 only | 1 | `leetcode/3805` |
| T2 only | 1 | `leetcode/3801` |
| Neither passed | 6 | `leetcode/3795`, `leetcode/3794`, `leetcode/3784`, `leetcode/3765`, `leetcode/3717`, `leetcode/3777` |

The two-sided exact paired comparison gives `p = 1.0000` on the tasks where the variants disagree. The result applies to this setup and this 12-task sample.

### Wall-clock timing

Request wall time runs from the native request write to its completion event. Time to first token runs from the request write to the first token event. Each model load is a single observation under the host filesystem cache state at the time.

| Wall-clock timing | T1 | T2 |
| --- | ---: | ---: |
| Model load to ready (s) | 103.79 | 91.88 |
| Total request wall time (s) | 414.40 | 250.62 |
| Median request wall time (s) | 27.22 | 20.58 |
| Median time to first token (s) | 1.449 | 1.941 |

### Strata engine timing

Prefill, decode and token counts come from Strata. The token counts include the end-of-turn token when emitted. Differences in answer length affect absolute time.

| Engine timing | T1 | T2 |
| --- | ---: | ---: |
| Median prefill time (s) | 1.420 | 1.899 |
| Median decode time (s) | 25.602 | 18.934 |
| Median decode throughput (tokens/s) | 39.61 | 30.73 |

The data include per-task pass/fail, test counts, output lengths, timings and artifact pins. [Run data](benchmarks/looped-amd-coding.json) · [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) · [Strata source](https://github.com/alesha-pro/Strata/tree/aebf1cfa9b408e11e967a2c99fe2da5440665908) · [Looped adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec)
<!-- END AVALON LOOPED-AMD-CODING -->

<!-- BEGIN AVALON BF16-CODE-DISTRIBUTION -->
### BF16 distribution fidelity on Python, Rust and SQL

Across 1,795 fixed token positions, Q5_K Hybrid had 1.46% lower mean KL divergence from BF16 than Avalon IQ3_KS. Q5_K was closer at 1,064 positions, IQ3_KS at 731, with 0 ties.

| Case | Positions | IQ3_KS mean KL | Q5_K Hybrid mean KL | KL change | IQ3_KS top-1 | Q5_K Hybrid top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 513 | 0.23408 | 0.24662 | +5.4% | 85.96% | 85.96% |
| Rust | 257 | 0.07750 | 0.07248 | -6.5% | 90.66% | 91.83% |
| SQL | 1,025 | 0.19902 | 0.18911 | -5.0% | 88.20% | 88.20% |
| All positions | 1,795 | 0.19164 | 0.18885 | -1.46% | 87.91% | 88.08% |

Giving the three cases equal weight gives mean KL of 0.17020 for IQ3_KS and 0.16941 for Q5_K Hybrid. The all-positions row weights each token position equally.

KL is measured in nats as KL(BF16 || candidate), so lower is closer to BF16. Top-1 is the fraction of positions where the highest-probability next token matches the BF16 argmax. This measures the distribution on three fixed code sequences. Task success is measured separately.

The BF16 reference was captured with **ExLlamaV3** from the official Qwen checkpoint at revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`. Both GGUF candidates used the same **Avalon ROCm dd02d7d + local image-cache patch** build on an RX 7900 XTX with FP16 K/V. Each case used its original token IDs and one forward pass. Logits were captured as FP32 and scored in FP64 on all 248,077 valid token IDs, without tail clipping. [Pinned reference dataset](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/tree/5294aa9ab94b0956742fc4c6528c21c1c3c08e42)

[Paired metrics and provenance](benchmarks/bf16-code-distribution.json)

![Code-distribution fidelity against BF16](benchmarks/bf16-code-distribution.png)
<!-- END AVALON BF16-CODE-DISTRIBUTION -->

## Running with Avalon

Download all 33 model shards into the same directory and pass the first shard
to an Avalon server with support for packed experts. For the setup used in
the speed test, keep the optional expert-cache ranking next to the shards,
download the optional MTP draft and adjust the paths below.

```sh
GGML_CUDA_DRAFT_HEAD_SCREEN=0 ./llama-server \
  -m Qwen3.8-Flash-Next-Avalon-IQ5KM-00001-of-00033.gguf \
  -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q8_0 \
  --parallel 1 --threads 14 --threads-batch 8 --jinja \
  -md MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 -ubd 256 -ctkd q8_0 -ctvd q8_0
```

Both models passed a basic vision check with a separately supplied BF16
projector. The runtime files used for MTP and expert ranking are available from
the pinned Avalon release. [MTP draft](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF/blob/372fe3a4e572c5ba75a90e579de0695633d083a8/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf) ·
[Expert cache ranking](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF/blob/372fe3a4e572c5ba75a90e579de0695633d083a8/moe-cache-ranking.bin) ·
[Avalon setup instructions](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF/blob/372fe3a4e572c5ba75a90e579de0695633d083a8/README.md)

## Build provenance

The importance-weighted `Q5_K` pass used BF16 Up/Gate weights and Avalon ggml.
The selected zero-indexed layers are `0, 7, 12, 14, 16, 17, 18, 20, 21, 22, 25, 27, 28, 29, 30, 31, 33, 35, 37, 38, 40, 41, 42, 43, 44, 45, 46`. The resulting 54 projection
regions replace their counterparts in 27 packed expert tensors. Verification
confirmed that all 27 corresponding Down regions and 1,101 of 1,128 complete
tensor payloads match the Avalon source byte for byte. The exact upstream
calibration recipe was not established.

| Component | Pinned source |
|---|---|
| Qwen BF16 weights | [`812d96e`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) |
| Avalon IQ3_KS layout and retained weights | [`372fe3a`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF/tree/372fe3a4e572c5ba75a90e579de0695633d083a8) |
| AtomicChat importance matrix | [`f5b0b79`](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF/blob/f5b0b790eebb89033c48091c26abf74c1b385940/imatrix.gguf) |
| Avalon quantizer revision | [`dd02d7d`](https://github.com/freriadoc/Avalon/commit/dd02d7d97cee24cca4c263b2823eb6cd6a6d7836) |

See the [build manifest](build-manifest.json), [SHA-256 checksums](SHA256SUMS)
and [benchmark data](benchmarks/). The [measurement procedure](benchmarks/README.md)
records the input sequences, command-line options and test corpus sources.

## License and credits

The weights are distributed under the **Qwen Community License 1.0**.
The included [license](LICENSE) preserves the copyright and permission notice.
The license has additional terms for commercial products above specified scale
thresholds and for Model-as-a-Service and AI Work Assistant businesses.
[Original license](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE)

Credits to Qwen for the base model and freriadoc for Avalon and the packed
IQ3_KS release. Avalon retained components from AtomicChat's AD quantization
and ISTA-DASLab's GSQ-RCO quantization. AtomicChat also provided the importance
matrix used for this hybrid. The optional draft and expert ranking were used as
provided by Avalon. [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) · [Avalon](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF/tree/372fe3a4e572c5ba75a90e579de0695633d083a8) ·
[AtomicChat](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF) ·
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
