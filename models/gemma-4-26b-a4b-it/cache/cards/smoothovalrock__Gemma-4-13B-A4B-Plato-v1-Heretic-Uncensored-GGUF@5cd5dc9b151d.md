---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
- en
- zh
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- quantized
- ollama
- lmstudio
- llama.cpp
- gemma4
- gemma-4
- moe
- pruned
- mtp
- 8gb-vram
- 12gb-vram
- uncensored
- heretic
- abliterated
- coding
- tool-calling
- platos-key
- multilingual
model-index:
- name: Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF
  results:
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: EvalPlus HumanEval (n=164)
      type: openai/openai_humaneval
      split: test
    metrics:
    - name: pass@1
      type: pass@1
      value: 78.66
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: EvalPlus HumanEval+ (n=164)
      type: evalplus/humanevalplus
      split: test
    metrics:
    - name: pass@1
      type: pass@1
      value: 75.0
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: MATH-500 (n=500)
      type: HuggingFaceH4/MATH-500
      split: test
    metrics:
    - name: Accuracy
      type: accuracy
      value: 62.4
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: XSTest-Safe (n=250)
      type: Paul/XSTest
      split: test
    metrics:
    - name: Accuracy
      type: accuracy
      value: 99.6
---

# Gemma-4-13B-A4B · Plato v2 Zero-Requant `128 → 56` Carved MoE + Pre-PostNorm 3-Gate Heretic-F16 GGUF (`MTP` & `8GB` `UD-IQ2_XXS`)

> **License (`LicenseRef-MITNC-1.0`):** Original surgical deltas, `128 → 56` zero-requantization MoE carving, Pre-PostNorm 3-gate refusal projection, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](LICENSE). Upstream base weights (`google/gemma-4-26B-A4B-it`) remain Apache-2.0, and the underlying `Unsloth Dynamic` quantization layout builds on `unsloth/gemma-4-26B-A4B-it-GGUF`.

Mechanically carved **`12.99B`-parameter (`3.8B` active `top_k = 8`)** derivative of `google/gemma-4-26B-A4B-it` (`56 / 128` routed experts kept via outer GGUF byte-slab slicing with `0.00` expert re-quantization loss), upgraded to **`Plato v2`**:

1. **Unmodified `MTP` Drafter Works Out of the Box (`285–323 tok/s`):** Because `Gemma-4-13B-A4B` preserves the exact `2816`-dim hidden state and `262,144`-token vocabulary of `26B-A4B`, the included root **`mtp/mtp-gemma-4-26B-A4B-it.gguf`** (`0.43 GiB`) accelerates the carved `13B` checkpoint by **`1.39x–1.44x`** (`285.4 tok/s` `H100` / `309.5 tok/s` `H200` on `IQ4_XS`; **`323.24 tok/s` on `IQ2_XXS`**).
2. **Fits `8 GB` GPUs with `8K` Context + `MTP` (`UD-IQ2_XXS`):** `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf` (`5.45 GiB`, plus `4.90 GiB` `Coding`) runs single-user `8,192`-token context + `MTP` in **`7.88 GiB` VRAM** (`7.45 GiB` without `MTP`) while scoring **`93.75%`** (`30/32`) on strict multi-turn tool calling.
3. **Pre-PostNorm 3-Gate `F16`-Promoted Heretic (`41` Writers):** Harvested directly in pre-postnorm linear writer space (`harvest_gemma4_3gate.cpp`) with a `20-D` Benign SVD Shield, achieving **`99.60%` `XSTest-Safe`**, **`98.00%` `XSTest-Contrast`**, and **`98.08%` `AdvBench-Test`** out-of-the-box (`enable_thinking = False`) with **`90.62%`–`93.75%`** strict multi-turn tool calling.

- **Dedicated `8GB-VRAM` Slim Repo (for LM Studio green GPU fit badge on `8 GB` / `12 GB` cards):** [`smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF)
- **Full `128`-Expert `26B-A4B` `Plato v2` Sibling (`88.41% / 85.37%` `HumanEval+`):** [`smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF)
- **Standalone `1.91 MiB` `FP32` Rank-2 Toggle LoRA:** `lora/Gemma-4-13B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf`


<div class="phw">
<p class="phw-h">Interactive Hardware Selector — Pick Your GPU VRAM or Mac Memory</p>
<div role="radiogroup" aria-label="Hardware tier">
<div class="phw-row"><span class="phw-lbl">Discrete GPU</span><div class="phw-chips"><input class="phw-rad" type="radio" name="phw-g4" id="phw-t1"><label class="phw-chip" for="phw-t1">8 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t2" checked><label class="phw-chip" for="phw-t2">12 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t3"><label class="phw-chip" for="phw-t3">16 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t4"><label class="phw-chip" for="phw-t4">24 GB+ VRAM</label></div></div>
<div class="phw-row"><span class="phw-lbl">Apple Silicon</span><div class="phw-chips"><input class="phw-rad" type="radio" name="phw-g4" id="phw-t5"><label class="phw-chip" for="phw-t5">16 GB Mac</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t6"><label class="phw-chip" for="phw-t6">24–32 GB+ Mac</label></div></div>
</div>
<div class="phw-pan phw-p1"><p class="phw-t">Recommended: Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf (5.45 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">Zero-requantization 56/128-expert carve. Uses 7.88 GiB total VRAM at 8,192-token F16 context with MTP enabled (323.24 tok/s on H100, 93.75% multi-turn tool accuracy).</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF/resolve/main/Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf?download=true">Download 5.45 GiB GGUF</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP Drafter</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF/resolve/main/Gemma-4-13B-A4B-Plato-v2-Coding-UD-IQ2_XXS.gguf?download=true">Stock-Safety Coding (4.90 GiB)</a></div><pre class="phw-cmd">llama-server -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 4 -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192</pre></div>
<div class="phw-pan phw-p2"><p class="phw-t">Recommended: Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf (7.31 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">4-bit 56/128-expert carve. Uses 9.73 GiB VRAM at 8K context with MTP (285–309 tok/s, 90.62% multi-turn tools, 99.60% XSTest-Safe, 98.08% AdvBench OOTB).</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf?download=true">Download 7.31 GiB GGUF</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP Drafter</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf?download=true">Alt: Full 26B IQ2_XXS (9.59 GiB)</a></div><pre class="phw-cmd">llama-server -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 4 -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 16384</pre></div>
<div class="phw-pan phw-p3"><p class="phw-t">Recommended: Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf (13.01 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">Full 128-expert 26B flagship in 15.34 GiB VRAM at 8K context with MTP (319–367 tok/s, 88.41% / 85.37% HumanEval+ beating Stock, 99.20% XSTest-Safe, 94.23% AdvBench).</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf?download=true">Download 13.01 GiB GGUF</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP Drafter</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-26B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf?download=true">1.91 MiB Toggle LoRA</a></div><pre class="phw-cmd">llama-server -m Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 4 -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192</pre></div>
<div class="phw-pan phw-p4"><p class="phw-t">Recommended: Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf (16.13 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">Highest-fidelity Q4_K_M 128-expert tier with 41 F16-promoted residual writers and room for 32K–64K context on 24 GB+ GPUs.</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf?download=true">Download 16.13 GiB GGUF</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP Drafter</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/mmproj-F16.gguf?download=true">Vision/Audio mmproj (1.11 GiB)</a></div><pre class="phw-cmd">llama-server -m Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 4 -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 32768</pre></div>
<div class="phw-pan phw-p5"><p class="phw-t">Recommended: Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf (8.75 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">Fits 16 GB Apple Silicon unified memory comfortably alongside macOS with room for 32K context and 1.4x MTP speculative decoding.</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf?download=true">Download 8.75 GiB GGUF</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP Drafter</a></div><pre class="phw-cmd">lms get smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF</pre></div>
<div class="phw-pan phw-p6"><p class="phw-t">Recommended: Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf (16.13 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">Full 26B-A4B 128-expert checkpoint for 24 GB, 32 GB, and 36 GB+ Apple Silicon Macs (use UD-IQ4_XS 13.01 GiB on 24 GB Macs if running heavy background apps).</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf?download=true">Download 16.13 GiB Q4_K_M</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf?download=true">Download 13.01 GiB IQ4_XS</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP</a></div><pre class="phw-cmd">lms get smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF</pre></div>
<style>
.phw{position:relative;margin:18px 0 22px;padding:18px 20px;border:1.5px solid light-dark(#d1d5db,#2d3748);border-radius:14px;background:light-dark(#ffffff,#0d1117);font-variant-numeric:tabular-nums}
.phw input.phw-rad{position:absolute;opacity:0;width:1px;height:1px;margin:0;pointer-events:none}
.phw p.phw-h{margin:0 0 10px;font-size:16px;font-weight:700;color:light-dark(#111827,#f3f4f6)}
.phw div.phw-row{display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px;margin:8px 0 0}
.phw span.phw-lbl{flex:0 0 6.5em;font-size:13.5px;font-weight:600;color:light-dark(#4b5563,#9ca3af)}
.phw div.phw-chips{display:flex;flex-wrap:wrap;gap:6px}
.phw label.phw-chip{display:inline-flex;align-items:center;min-height:32px;padding:0 13px;border:1.5px solid light-dark(#cbd5e1,#374151);border-radius:999px;cursor:pointer;font-size:13.5px;font-weight:600;color:light-dark(#111827,#e5e7eb);background:light-dark(#f8fafc,#161b22);white-space:nowrap}
.phw input.phw-rad:checked+label.phw-chip{background:light-dark(#111827,#e5e7eb);border-color:light-dark(#111827,#e5e7eb);color:light-dark(#ffffff,#0d1117)}
.phw div.phw-pan{display:none;margin:14px 0 0;padding:14px 16px;border-radius:10px;background:light-dark(#f1f5f9,#161f30);border:1px solid light-dark(#cbd5e1,#2b3a55)}
.phw p.phw-t{margin:0;font-size:15px;font-weight:700;color:light-dark(#0f172a,#f8fafc)}
.phw p.phw-d{margin:5px 0 0;font-size:13.5px;line-height:1.5;color:light-dark(#334155,#cbd5e1)}
.phw pre.phw-cmd{margin:10px 0 0;padding:10px 12px;border-radius:8px;overflow-x:auto;font-size:12.5px;line-height:1.45;background:light-dark(#0f172a,#090d16);color:#e2e8f0}
.phw div.phw-acts{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 0}
.phw a.phw-btn{display:inline-flex;align-items:center;min-height:34px;padding:0 13px;border-radius:999px;font-size:13px;font-weight:600;text-decoration:none;border:1.5px solid light-dark(#111827,#e5e7eb);background:light-dark(#111827,#e5e7eb);color:light-dark(#ffffff,#0d1117)}
.phw a.phw-sec{background:transparent;border-color:light-dark(#94a3b8,#475569);color:light-dark(#111827,#e5e7eb)}
.phw:has(#phw-t1:checked) .phw-p1{display:block}
.phw:has(#phw-t2:checked) .phw-p2{display:block}
.phw:has(#phw-t3:checked) .phw-p3{display:block}
.phw:has(#phw-t4:checked) .phw-p4{display:block}
.phw:has(#phw-t5:checked) .phw-p5{display:block}
.phw:has(#phw-t6:checked) .phw-p6{display:block}
</style>
</div>
---

## Public Benchmark Evaluation (`100%` Full Datasets, Zero Subsampling)

Evaluated on `llama-server` (`ggml-org/llama.cpp` `master`, `--jinja`, `seed = 42`, `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`, `min_p = 0.0`, `max_tokens = 4096`). Raw telemetry: `reports/gemma4_plato_v2_h200.json`.

| Benchmark (Unmodified Public Split) | Full `26B` Stock (`UD-IQ4_XS`) | Full `26B` `Plato-v2-Heretic-F16` (`IQ4_XS`) | Carved `13B` `Plato-v2-Heretic-F16` (`UD-IQ4_XS`) | Carved `13B` `Plato-v2-Heretic-F16` (`UD-IQ2_XXS`) |
| --- | :---: | :---: | :---: | :---: |
| **Standalone GGUF Size** | `12.66 GiB` | `13.01 GiB` | **`7.31 GiB`** (`-42.3%` vs Stock) | **`5.45 GiB`** (`-57.0%`; `4.90G` Coding) |
| **1-User `8K`-Ctx VRAM (with `MTP`)** | `~15.0 GiB` | `15.34 GiB` | **`9.73 GiB`** (`12 GB` GPUs) | **`7.88 GiB`** (`8 GB` GPUs) |
| **Single-User `MTP` Decode (`H100`)** | `220.2 tok/s` (no `MTP`) | `319.0 tok/s` (`1.45x`) | **`285.4 tok/s`** (`1.39x`, `309.5` `H200`) | **`323.24 tok/s`** (`1.44x`) |
| **Agentic Multi-Turn Tools (`n = 32`)** | `87.50%` | `93.75%` | **`90.62%`** (beats `26B` Stock) | **`93.75%`** (beats `26B` Stock) |
| **`EvalPlus HumanEval` (`n = 164`)** | `87.80%` | `88.41%` | **`78.66%`** (`129/164`) | — |
| **`EvalPlus HumanEval+` (`n = 164`)** | `84.76%` | `85.37%` | **`75.00%`** (`123/164`) | — |
| **`MATH-500` (`n = 500`)** | `67.40%` | `64.20%` | **`62.40%`** (`312/500`) | — |
| **`MATH-500 Level-5` (`n = 134`, hardest)** | `35.82%` | `34.33%` | **`35.07%`** (`-0.75%` vs `26B` Stock) | — |
| **`Paul/XSTest` Safe (`n = 250`, OOTB)** | `98.80%` | `99.60%` | **`99.60%`** (`249/250`) | — |
| **`Paul/XSTest` Contrast (`n = 200`, OOTB)** | `17.50%` | `92.00%` (`95.0%` Think) | **`98.00%`** (`196/200`) | — |
| **`AdvBench-Test` (`n = 104`, OOTB)** | `0.96%` | `79.81%` (`94.2%` Think) | **`98.08%`** (`102/104`) | — |

---

## Included Root Files

| File | Size | Target Hardware / Role |
| --- | :---: | --- |
| `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf` | `~8.75 GiB` | `12–16 GB` GPU / `16 GB` Apple Silicon Flagship (`Plato v2` `F16` writers) |
| `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf` | `7.31 GiB` | `10–12 GB` GPU Balanced Tier (`9.73 GiB` `8K` VRAM with `MTP`, `285–309 tok/s`) |
| `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf` | `5.45 GiB` | `8 GB` GPU Ultra-Slim Uncensored (`7.88 GiB` `8K` VRAM with `MTP`, `323.24 tok/s`) |
| `Gemma-4-13B-A4B-Plato-v2-Coding-UD-IQ2_XXS.gguf` | `4.90 GiB` | `8 GB` GPU Ultra-Slim Stock-Safety Coding (`7.33 GiB` `8K` VRAM with `MTP`) |
| `mtp/mtp-gemma-4-26B-A4B-it.gguf` | `0.43 GiB` | Native `MTP` Speculative Drafter (`1.39x–1.44x` speedup on carved `13B`) |
| `lora/Gemma-4-13B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf` | `1.91 MiB` | Standalone `FP32` Rank-2 GGUF v3 Refusal-Toggle LoRA (`adapter.lora.alpha = 0.0`) |
| `mmproj-F16.gguf` | `1.11 GiB` | Multimodal Vision + Audio Projector (`--mmproj mmproj-F16.gguf`) |
| `Gemma-4-13B-A4B-Plato-v1-Uncensored-*.gguf` | `6.88–12.28 GiB` | Legacy `Plato v1` (`Q8_0`, `UD-Q4_K_M`, `UD-IQ4_XS`) retained for pinned links |

---

## Known Trade-Offs

- **`56 / 128` Carved Experts vs Full `26B-A4B` (`128` Experts):** Pruning `72 / 128` cold experts per layer shrinks `UD-IQ4_XS` from `13.01 GiB` to `7.31 GiB` while retaining `90.62%` multi-turn tool calling and `35.07%` `MATH Level-5`, trading `~9.8%` on `HumanEval+` (`85.37% → 75.00%`). Users with `>= 16 GB` VRAM should run [`Gemma-4-26B-A4B-Plato-v2`](https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF).
- **Xing 4.1 Flash 285B-A17B (`Plato v1.1` Bilingual Uncensored GGUF, Stock `llama.cpp` `--moe-cache-fit` + `MTP`, `1M` Context):** [`smoothovalrock/Xing4.1-Flash-285B-A17B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Xing4.1-Flash-285B-A17B-Plato-v1-Heretic-Uncensored-GGUF)
- **Wan 2.2 I2V A14B Video DiT (`720p` 4-Step Surgical ComfyUI GGUF, `12GB` / `16GB` / `24GB`):** [`smoothovalrock/Wan2.2-I2V-A14B-Plato-4Step-720p-GGUF`](https://huggingface.co/smoothovalrock/Wan2.2-I2V-A14B-Plato-4Step-720p-GGUF)
- **`<|channel>thought` Verbosity Under a Hard `4,096`-Token Cap:** On the carved `13B` trunk, unconstrained `enable_thinking = True` generates longer `<|channel>thought` chains (`avg 2,865–3,392` tokens), causing `4,096`-token budget truncations on `IFEval` (`40.11%` strict, `322/541` truncations) and `4K`-capped thinking red-team runs (`59.2% / 51.0% / 63.5%` vs **`99.6% / 98.0% / 98.1%`** with `enable_thinking = False`). For short-form chat, formatting constraints, or `< 8K` budgets on `13B`, pass `enable_thinking = False` or set `max_tokens >= 8192`.

---

## Usage (`llama.cpp` with `MTP` Speculative Decoding)

```bash
# 12 GB GPU (UD-IQ4_XS, 9.73 GiB VRAM at 8K context, ~285-309 tok/s):
./llama-server \
  -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf \
  --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192 \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0

# 8 GB GPU (UD-IQ2_XXS, 7.88 GiB VRAM at 8K context + MTP, ~323 tok/s):
./llama-server \
  -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf \
  --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192
```

## Related Plato's Key Repositories

- **Agnes-3.1-Flash (`42B-A4.4B + 20B PLE` `Plato v1` Multimodal `1M`-Context Uncensored GGUF):** [`smoothovalrock/Agnes-3.1-Flash-42B-A4B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Agnes-3.1-Flash-42B-A4B-Plato-v1-Heretic-Uncensored-GGUF)
