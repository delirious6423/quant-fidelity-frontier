---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags: [gguf, quantization, 2-bit, cpu, llama.cpp, additive-quantization]
pipeline_tag: text-generation
---
# Qwen3.8-27B-Sasori-2bit-CPU-GGUF: a 27B model in 7 GB that runs usefully on a 4-core CPU

**Have a GPU? Use [Qwen3.8-27B-Sasori-2bit-GPU-GGUF](https://huggingface.co/FardoX/Qwen3.8-27B-Sasori-2bit-GPU-GGUF). CPU only? Use this one.**

Difference in one line: this repo has CPU files at 2.05 bits/weight (GSM8K 0.876, 98.6% of the original) and 1.9965 bits/weight (GSM8K 0.873, 98.1%), plus a faster 2.09 bits/weight variant for speculative decoding, all with CPU-only kernels; the GPU repo is 1.99 bits/weight, GSM8K 0.870 (97.9% of the original), made for GPU.

Unofficial derivative of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0). It is not affiliated with or endorsed by Qwen or Alibaba.

**CAN** is an additive nibble code:
- Each group of 8 weights is the sum of 4 codewords, one from each of 4 codebooks of 16 entries.
- The weights are rotated by a block Hadamard transform (blocks of 512), with one fp16 scale per (row, 512 columns).
- Decoding is table lookups (`pshufb`), so the CPU kernel is fast.

The `-kd` file was made in two stages: post-training quantization (PTQ), then a short knowledge distillation against the bf16 model that tunes only the scales and norms. The codes, codebooks and file size do not change.

**A6** (new) starts from the `-kd` file and changes only how a few things are stored, to get under 2.00 bits/weight counted over the whole file. There is no new distillation: it reuses the scales and norms of the `-kd` file.
- The scale of each (row, 512 columns) is stored in 8 bits (an index into a 256-value fp16 palette per tensor) instead of fp16. These are two new tensor types, `CAN128D8` and `CAN96D8`.
- The embedding is CAN-96 (re-quantized from the bf16, without Hessian and without KD).
- The MTP layer is CAN-96 (re-quantized from the decoded CAN-128, without Hessian: a double quantization).
- `ssm_alpha` and `ssm_beta` are Q8_0.

A6 was pre-registered (size, kernel, perplexity-parity and GSM8K gates, written before the file was measured). The plan asked for 6-bit scales; 8 bits was used instead because 6 bits gives a non-integer row size in ggml. This deviation was declared before measuring.

## Files

| file | what | size | bits/weight (whole file) | bits/weight (tensors only) |
|---|---|---|---|---|
| **`Qwen3.8-27B-CAN-kd.gguf`** | PTQ + KD (the default) | 6,999,474,688 B | 2.0496 | 2.046 |
| **`Qwen3.8-27B-CAN-A6.gguf`** | **new**: `-kd` with 8-bit scales, CAN-96 embedding and MTP, Q8_0 `ssm_alpha/beta`; **needs the updated `can3.patch`** | 6,818,272,640 B | **1.9965** | 1.9932 |
| **`Qwen3.8-27B-CAN-kd-mtpQ4_K.gguf`** | **new, fast**: `-kd` with only the MTP layer in Q4_K, for speculative decoding (`--spec-type draft-mtp`) | 7,130,521,280 B | 2.0879 | |
| `Qwen3.8-27B-CAN.gguf` | PTQ only | 6,999,474,688 B | 2.0496 | 2.046 |
| `can3.patch` | llama.cpp patch with the CAN types (CPU only). **Updated** to add `CAN128D8` and `CAN96D8` | | | |
| `can4.patch` | **new default kernel**, same base and types as `can3.patch`, same output bit for bit; faster at some thread counts | | | |
| `ptq/`, `ptq_mtp/`, `kd/delta.npz` | the codes and the KD scales, to rebuild the `-kd` GGUF (not enough to rebuild A6) | | | |
| `resultados/` | logs, pre-registrations and full reports (in Portuguese) | | | |

**Convention.** "Whole file" is the file size in bytes × 8 divided by the 27,320,697,856 weights, so it includes the 11.4 MB of header (tokenizer, codebooks, metadata); "tensors only" leaves that header out. An earlier version of this card listed 2.046 in the "whole file" column; that was the tensors-only figure, and the whole-file figure of the `-kd` and PTQ files is 2.0496 (shown as "2.05" elsewhere on this card). A6 is the only file here under 2.00 by the whole-file count. For A6, "tensors only" subtracts the same 11,375,104 B header as the `-kd` file; the A6 header also carries the 8-bit scale palettes (about 0.2 MB), so its tensors-only figure is 1.9931–1.9932.

**sha256 of `Qwen3.8-27B-CAN-A6.gguf`:** `578ac348825cc53ef9f39e51dd322d839210700ca92262da5942e410dbd5d474`

> **Important: the A6 file does NOT load with the old `can3.patch`.** The `can3.patch` that this repo carried before A6 has no `CAN128D8` / `CAN96D8` types. If you already built llama.cpp with the old patch, rebuild it with the updated one (the published `-kd` file loads with the updated patch and was benchmarked with it; the PTQ file uses the same tensor types but was not tested).

## Results

| model | bits/weight (whole file) | GSM8K (N=1319) | share of bf16 | CPU generation tg128 (t/s) | CPU prompt pp512 (t/s) |
|---|---|---|---|---|---|
| bf16 original | 16 | 0.889 | 100 % | — | — |
| **CAN + KD (`-kd`)** | **2.05** | **0.876** | **98.6 %** | **5.75*** | **9.84*** |
| **CAN + KD, A6 variant** | **1.9965** | **0.873** | **98.1 %** | see A6 speed below | see A6 speed below |
| CAN, PTQ only | 2.05 | 0.825 | 92.8 % | 5.75 | 9.84 |
| our earlier ECTV/IQ2 file, with KD ([FardoX/Qwen3.8-27B-Sasori-2bit-GPU-GGUF](https://huggingface.co/FardoX/Qwen3.8-27B-Sasori-2bit-GPU-GGUF)) | 1.99 | 0.870 | 97.9 % | 2.57 | 8.28 |
| Q4_0 (`--pure`) | 4.51 | — | — | 3.25 | 5.87 |

- **Emulation vs real file:** the GSM8K numbers come from the GPU emulation. On the real GGUFs on the CPU kernel (first 200 questions, each check pre-registered): `-kd` 167/200 on CPU vs 168/200 emulated (same outcome on 98.5 % of questions, McNemar p = 1.0); A6 170/200 vs 167/200 (97.5 %, p = 0.375).
- **Against a bf16 re-run on the same GPU class**, both files are detectably below bf16: `-kd` 98.38 % (p = 0.020), A6 97.96 % (p = 0.0079).
- **MATH-500 (`-kd` only, 4096-token cap):** 395/500 against 432/500 for bf16 (91.4 %). Math holds less than GSM8K; raising the cap from 1536 to 4096 did not change the gap.
- **CPU (all rows except A6):** 4 vCPU (AMD EPYC 9655), binaries built for AVX2 only, `llama-bench -t 4`. Each figure is the median of 3 VMs. Generation is 1.77× Q4_0 (range 1.63–1.80) and 2.26× the ECTV file.
- **\*KD file speed:** speed was measured on the PTQ file. The KD file uses the same tensor types and kernels (only scale values differ), so the speed should be the same. We did not re-measure it on that machine.
- **GSM8K:** same harness for all rows, greedy decoding, max 768 tokens. The CAN rows (including A6) ran on an exact F16 emulation of the CAN weights on GPU (A100). The bf16 and ECTV rows ran on an H100 on 22/11.
  - Integrity check on CPU: the real CAN kernels give WikiText-2 PPL 7.847, against 7.881 for the emulation (0.4 % apart).
- **Calibration and KD data:** C4 train plus text generated by the bf16 model. No GSM8K test and no WikiText data were used in calibration or KD. A6 added no new calibration or KD.
- **Other 2-bit work:** the NariQ GGUF (nari-labs, arXiv 2611.26157, for NVIDIA GPU) has a 2.0 bits/weight file about 1 % smaller than the A6 file, by the byte size they publish. Their quality numbers use other benchmarks and protocols (their harness: thinking on, sampling, agent scaffold), so we do not compare them with ours.

### A6 versus the `-kd` file

- **Size:** 6,818,272,640 B against 6,999,474,688 B: 181 MB (2.6 %) smaller. 1.9965 bits/weight over the whole file (6,818,272,640 × 8 / 27,320,697,856).
- **GSM8K (N=1319):** A6 0.8726 (1151/1319), 98.12 % of the bf16 (1151 correct against 1173 for the bf16, 0.8893). Wilson 95 % interval [0.854; 0.890]. The `-kd` file scores 0.8764 (1156/1319).
  - Paired on the same questions: A6 right and `-kd` wrong on 19, A6 wrong and `-kd` right on 24; exact McNemar p = 0.54. At this N the two are **not distinguishable**; the A6 point estimate is 0.38 points lower.
  - The pre-registered gate was ≥ 0.8448 (95 % of bf16); it passed.
  - Measured on the F16 emulation on GPU, in the same harness as the 0.8764 above.
  - **Checked on the real A6 GGUF on the CPU kernel (new, 30/11):** first 200 questions, same harness, on a laptop (Intel i5-1334U), pre-registered before running: 170/200 (0.850, Wilson [0.794; 0.893]) on CPU against 167/200 (0.835) for the emulation on the same 200. Same right/wrong outcome on 195/200 (97.5 %); exact McNemar p = 0.375. No disagreement was detected. This is not a proof of equivalence: at N = 200, differences of 1–2 points cannot be seen.
- **Perplexity parity (kernel check, not a quality claim):** WikiText-2, 16 × 512 tokens, real CPU kernel: A6 9.4225 against 9.4188 for the in-place emulation of the same changes on the `-kd` file (difference 0.0037; limit set at 0.03). The `-kd` file gave 9.3929 in an earlier run of the same test, before the 8-bit-scale types were added.
- **Kernel:** the `CAN128D8` / `CAN96D8` kernels give output bit-identical to the fp16-scale types with the same scale values (unit tests on 4-row slices of real tensors of the `-kd` file and 3-row slices of the CAN-96 embedding).
- **Speed on CPU (relative only):** on a Kaggle Intel Xeon 2.20 GHz (4 vCPU, 2 physical cores, 2 threads), `llama-bench` with 3 repetitions, order interleaved (`-kd`, A6, `-kd`, A6), n = 6 samples per model and test:

  | | tg128 (t/s), mean | pp512 (t/s), mean |
  |---|---|---|
  | `-kd` | 1.951 | 3.015 |
  | A6 | 1.845 | 2.829 |

  - Generation: A6 runs at 0.946× the `-kd` file by the mean and 0.976× by the median. The mean is pulled down by 2 low A6 samples (1.71 and 1.67); the other 4 are 1.917 to 1.927.
  - Prompt: about 0.94× by mean and median, but the `-kd` figure fell between passes (3.184 in pass 1, 2.847 in pass 3); against the third pass the A6 ratio is about 0.99. With this n, the prompt gap is within the drift between passes.
  - These absolute values (about 2 t/s) are **not comparable** with the 5.75 and 9.84 t/s in the table above, which come from other hardware (4 EPYC threads). We did not re-measure A6 on the EPYC machine, nor against Q4_0.
- **Smoke test:** the real A6 GGUF on the CPU kernel answered one GSM8K question correctly (n = 1, a sanity check, not an evaluation).

## Honest caveats

- **One run per configuration**, with no repeated seeds. The GSM8K 95 % CI is about ±1.8 points (A6: [0.854; 0.890]).
- **Few reasoning benchmarks.** A6 was judged by GSM8K only; `-kd` also by MATH-500 (91.4 % of bf16). No long-context or agentic tests.
- **The full GSM8K (N=1319) ran on the F16 emulation, not on the GGUF.** The real GGUFs were checked on the CPU kernel on the first 200 questions only (see Results); no disagreement was detected there, but small differences would not be visible at that N.
- **The CAN-96 embedding was not tested at long context.** The perplexity check uses 512-token context. In an earlier test on another model (Llama-2), a CAN-96 embedding showed a collapse that appeared only at 4096 tokens.
- **The A6 embedding and MTP are quantized without Hessian and without KD** (the MTP twice: CAN-128, then CAN-96). Whether the MTP layer still gives good draft acceptance in speculative decoding was not measured.
- **The bf16 and CAN GSM8K numbers come from different GPUs** (H100 vs A100). Greedy decoding is close to deterministic, but not exactly across hardware.
- **Speed on other CPUs will differ.** On a larger AVX-512 server in a related test (Llama-2-7B), CAN's generation lead shrank to about 1.9×, and its prompt speed was below IQ2. A6 speed was measured only relative to the `-kd` file, on a 2-core CPU.
- **Text only.** We did not test vision.
- **Speculative decoding with the built-in MTP layer** (llama.cpp `--spec-type draft-mtp`, one laptop, Intel i5-1334U): with the MTP layer in CAN-128, as in `-kd`, it is **slower** than plain decoding (0.91×, draft acceptance 0.47), so leave it off for `-kd`. With the MTP layer in Q8_0 (+0.10 bits/weight) it reached 1.30× at 12 threads; in Q4_K (+0.038, the `-mtpQ4_K` file) the speedup stayed within 5 % of Q8_0 (ratio 1.002 [0.954, 1.056]). With the `can4` kernel and the MTP draft together: **1.37×** [1.33, 1.41] the plain `can3` decode at 6 threads (Q8_0 MTP; 1.28× at 12). The `can4` kernel alone: 1.21× at 6 threads, a tie (1.02×) at 2.
- **Quality of the `-mtpQ4_K` file:** first 200 GSM8K items on the CPU kernel (`can4`, 6 threads, speculation on): 167/200, the same as `-kd` without speculation (1 discordant item each way, McNemar p = 1). With N = 200, a real drop of up to ~3 points could still pass. On this CPU path the logits depend on batch size, so the accelerated text is not always identical to the plain one (136/200 answers identical). The A6 MTP layer (CAN-96) was not tested for drafting.

## Run (CPU)

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout ad9d9e8f50e6ff9a6bfbbdd3aef6d74a8428cf4e && git apply ../can4.patch   # or the UPDATED ../can3.patch
cmake -B build -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF && cmake --build build -j --target llama-cli llama-server
./build/bin/llama-server -m ../Qwen3.8-27B-CAN-kd.gguf -c 8192 -ngl 0     # or ../Qwen3.8-27B-CAN-A6.gguf
# fast: ./build/bin/llama-server -m ../Qwen3.8-27B-CAN-kd-mtpQ4_K.gguf -c 8192 -ngl 0 --spec-type draft-mtp -t 6
sha256sum ../Qwen3.8-27B-CAN-A6.gguf   # expect 578ac348...d474
```

Stock llama.cpp cannot load these files. There are only CPU kernels: no CUDA, no Metal. x86 AVX2 is the tested path. An ARM NEON patch and a port to the current llama.cpp master are in the [sasori repo](https://github.com/Adriel007/sasori) (`can/can3_neon.patch`, `can/can3_master.patch`); ARM was checked for correctness only, under emulation, and its speed was not measured. The A6 file needs `can4.patch` or the updated `can3.patch`; with the old one it will not load.

**sha256 of `Qwen3.8-27B-CAN-kd-mtpQ4_K.gguf`:** `a265a80494944bad8612fd687d7aba15ccff845b56df523f2086957521f1f86b`
