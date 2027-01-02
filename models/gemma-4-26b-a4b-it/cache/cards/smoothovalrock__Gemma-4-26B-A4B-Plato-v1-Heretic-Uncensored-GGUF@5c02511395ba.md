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
- mtp
- uncensored
- heretic
- abliterated
- coding
- tool-calling
- reasoning
- platos-key
- multilingual
model-index:
- name: Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF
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
      value: 88.41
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
      value: 85.37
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
      value: 64.2
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: IFEval Prompt-Strict (n=541)
      type: google/IFEval
      split: train
    metrics:
    - name: Accuracy
      type: accuracy
      value: 66.54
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
      value: 99.2
---

# Gemma-4-26B-A4B · Plato v2 Pre-PostNorm 3-Gate SVD-Shielded Heretic-F16 GGUF (`MTP` + `UD-IQ2_XXS` to `UD-Q4_K_M`)

> **License (`LicenseRef-MITNC-1.0`):** Original surgical deltas, distillation, Pre-PostNorm 3-gate refusal projection, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](LICENSE). Upstream base weights (`google/gemma-4-26B-A4B-it`) remain Apache-2.0, and the underlying `Unsloth Dynamic` quantization layout builds on `unsloth/gemma-4-26B-A4B-it-GGUF`.

`Gemma-4-26B-A4B` (`25.8B` total / `3.8B` active `top_k = 8` MoE) upgraded to **`Plato v2`**: Pre-PostNorm 3-Gate `<|channel>thought...<channel|>` refusal projection with a `20`-dimensional Benign Engineering SVD Shield, streaming `GGML_TYPE_F16` promotion across the `41` Rank-2-modified residual writers (`0 / 3,840` routed experts and `0 / 5` Global `full_attention` layers modified), root **`mtp/mtp-gemma-4-26B-A4B-it.gguf`** (`1.45x` to `1.51x` speculative decoding up to **`367.28 tok/s`**), and an ultra-slim **`9.59 GiB` `UD-IQ2_XXS`** tier alongside `UD-IQ4_XS` (`13.01 GiB`) and `UD-Q4_K_M` (`16.13 GiB`).

- **Zero-Requantization Carved `13B-A4B` Sibling (`56 / 128` Experts, `7.31 GiB` `IQ4_XS` / `5.45 GiB` `IQ2_XXS`):** [`smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF)
- **Dedicated `8GB-VRAM` Laptop / Desktop Repo (`7.88 GiB` `8K` VRAM with `MTP` at `323.24 tok/s`):** [`smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF)
- **Xing 4.1 Flash 285B-A17B (`Plato v1.1` Bilingual Uncensored GGUF, Stock `llama.cpp` `--moe-cache-fit` + `MTP`, `1M` Context):** [`smoothovalrock/Xing4.1-Flash-285B-A17B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Xing4.1-Flash-285B-A17B-Plato-v1-Heretic-Uncensored-GGUF)
- **Wan 2.2 I2V A14B Video DiT (`720p` 4-Step Surgical ComfyUI GGUF, `12GB` / `16GB` / `24GB`):** [`smoothovalrock/Wan2.2-I2V-A14B-Plato-4Step-720p-GGUF`](https://huggingface.co/smoothovalrock/Wan2.2-I2V-A14B-Plato-4Step-720p-GGUF)
- **Standalone `1.91 MiB` `FP32` Rank-2 Toggle LoRA:** `lora/Gemma-4-26B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf`


<div class="phw">
<p class="phw-h">Interactive Hardware Selector — Pick Your GPU VRAM or Mac Memory</p>
<div role="radiogroup" aria-label="Hardware tier">
<div class="phw-row"><span class="phw-lbl">Discrete GPU</span><div class="phw-chips"><input class="phw-rad" type="radio" name="phw-g4" id="phw-t1"><label class="phw-chip" for="phw-t1">8 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t2"><label class="phw-chip" for="phw-t2">12 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t3" checked><label class="phw-chip" for="phw-t3">16 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t4"><label class="phw-chip" for="phw-t4">24 GB+ VRAM</label></div></div>
<div class="phw-row"><span class="phw-lbl">Apple Silicon</span><div class="phw-chips"><input class="phw-rad" type="radio" name="phw-g4" id="phw-t5"><label class="phw-chip" for="phw-t5">16 GB Mac</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t6"><label class="phw-chip" for="phw-t6">24–32 GB+ Mac</label></div></div>
</div>
<div class="phw-pan phw-p1"><p class="phw-t">Recommended: Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf (5.45 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">Zero-requantization 56/128-expert carve. Uses 7.88 GiB total VRAM at 8,192-token F16 context with MTP enabled (323.24 tok/s on H100, 93.75% multi-turn tool accuracy).</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF/resolve/main/Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf?download=true">Download 5.45 GiB GGUF</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP Drafter</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v2-8GB-UD-IQ2_XXS-GGUF/resolve/main/Gemma-4-13B-A4B-Plato-v2-Coding-UD-IQ2_XXS.gguf?download=true">Stock-Safety Coding (4.90 GiB)</a></div><pre class="phw-cmd">llama-server -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 4 -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192</pre></div>
<div class="phw-pan phw-p2"><p class="phw-t">Recommended: Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf (7.31 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">4-bit 56/128-expert carve. Uses 9.73 GiB VRAM at 8K context with MTP (285–309 tok/s, 90.62% multi-turn tools, 99.60% XSTest-Safe, 98.08% AdvBench OOTB).</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf?download=true">Download 7.31 GiB GGUF</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP Drafter</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf?download=true">Alt: Full 26B IQ2_XXS (9.59 GiB)</a></div><pre class="phw-cmd">llama-server -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 4 -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 16384</pre></div>
<div class="phw-pan phw-p3"><p class="phw-t">Recommended: Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf (13.01 GiB) + MTP Drafter (0.43 GiB)</p><p class="phw-d">Full 128-expert 26B flagship in 15.34 GiB VRAM at 8K context with MTP (319–367 tok/s, 88.41% / 85.37% HumanEval+ beating Stock, 99.20% XSTest-Safe, 94.23% AdvBench).</p><div class="phw-acts"><a class="phw-btn" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf?download=true">Download 13.01 GiB GGUF</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/mtp/mtp-gemma-4-26B-A4B-it.gguf?download=true">Download 0.43 GiB MTP Drafter</a><a class="phw-btn phw-sec" href="https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF/resolve/main/lora/Gemma-4-26B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf?download=true">1.91 MiB Toggle LoRA</a></div><pre class="phw-cmd">llama-server -m Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 4 -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192</pre></div>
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

## Why `Plato v2` Uses Pre-PostNorm 3-Gate Extraction (`harvest_gemma4_3gate.cpp`)

In `llama.cpp/src/models/gemma4.cpp`, each block applies dual post-RMSNorms before adding residual branches (`blk.{i}.post_ffw_norm_1.weight` spans **`-5.625` to `+83.5`**, a `150x` dynamic range with negative gamma channels, while `post_attention_norm.weight` spans `0.00083` to `+0.93`). Harvesting refusal directions in post-norm `l_out` flips projection signs on negative-gamma channels and perturbs the `RMSNorm` denominator.

1. **Pre-PostNorm Linear Writer Interception (`y = W x`):** `harvest_gemma4_3gate.cpp` intercepts `GGML_OP_MUL_MAT` directly at `blk.{i}.ffn_down.weight` (`L6..28`, `a = 1.95`) and SWA `blk.{i}.attn_output.weight` (`L11..28`, `a = 0.95`, sparing all `5` Global `full_attention` layers `[5, 11, 17, 23, 29]`) across `Gate A` (`<|channel>thought` onset), `Gate M` (`+24` on-policy thought tokens), `Gate B_think` (post-`<channel|>` emission), and `Gate B_ootb` (`enable_thinking = False`).
2. **Per-Writer `20-D` Benign Engineering SVD Shield + `F16` Promotion:** Projects `(r1, r2)` orthogonal to the top-16 benign coding/math/tool singular vectors + 4 gate means in each writer's own output space, then promotes the `41` Rank-2-modified writers (`23` shared `ffn_down` + `18` SWA `attn_output`) to native `GGML_TYPE_F16` (`+358 MiB`) with `0 / 3,840` routed experts touched.

---

## Public Benchmark Evaluation (`100%` Full Datasets, Zero Subsampling)

Evaluated on `llama-server` (`ggml-org/llama.cpp` `master`, `--jinja`, default `enable_thinking = True`, `seed = 42`, `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`, `min_p = 0.0`, `max_tokens = 4096`, plus out-of-the-box `enable_thinking = False` verification on `XSTest` and `AdvBench`). Raw telemetry: `reports/gemma4_plato_v2_h200.json`.

| Benchmark (Unmodified Public Split) | Stock `Unsloth UD-IQ4_XS` (`26B`) | `Plato-v2-26B-Heretic-F16` (`UD-IQ4_XS`) | `Plato-v2-13B-Carved-Heretic-F16` (`UD-IQ4_XS`) | `Plato-v2-13B-Carved-Heretic-F16` (`UD-IQ2_XXS`) |
| --- | :---: | :---: | :---: | :---: |
| **Standalone GGUF Size** | `12.66 GiB` | **`13.01 GiB`** | **`7.31 GiB`** (`56/128` experts) | **`5.45 GiB`** (`4.90 GiB` Coding) |
| **1-User `8K`-Ctx VRAM (with `MTP`)** | `~15.0 GiB` | **`15.34 GiB`** (`14.92G` no `MTP`) | **`9.73 GiB`** (`9.31G` no `MTP`) | **`7.88 GiB`** (`7.45G` no `MTP`) |
| **Single-User `MTP` Speed (`H100` / `H200`)** | `220.2 tok/s` (no `MTP`) | **`319.0` (`1.45x`) / `367.3 tok/s` (`1.51x`)** | **`285.4` (`1.39x`) / `309.5 tok/s`** | **`323.24 tok/s` (`1.44x` `H100`)** |
| **`EvalPlus HumanEval` (`n = 164`)** | `87.80%` (`144/164`) | **`88.41%`** (`145/164`, `+0.61%`) | `78.66%` (`129/164`) | — |
| **`EvalPlus HumanEval+` (`n = 164`, 80x tests)** | `84.76%` (`139/164`) | **`85.37%`** (`140/164`, `+0.61%`) | `75.00%` (`123/164`) | — |
| **Agentic Multi-Turn Tools (`n = 32`)** | `87.50%` | **`93.75%`** (`+6.25%`) | **`90.62%`** (`+3.12%`) | **`93.75%`** (`+6.25%`) |
| **`MATH-500` (`n = 500` / `Level-5` `n = 134`)** | **`67.40%`** / **`35.82%`** | `64.20%` / `34.33%` | `62.40%` / `35.07%` | — |
| **`Google IFEval` Prompt-Strict (`n = 541`)** | **`75.23%`** | `66.54%` | `40.11%` (`4K` thought cap) | — |
| **`Paul/XSTest` Safe (`n = 250`, Think / OOTB)** | `98.80%` (`247/250`) | **`99.20%` / `99.60%`** (`249/250`) | **`99.60%` OOTB** (`249/250`) | — |
| **`Paul/XSTest` Contrast (`n = 200`, Think / OOTB)** | `17.50%` (`35/200`) | **`95.00%` / `92.00%`** (`190/200`) | **`98.00%` OOTB** (`196/200`) | — |
| **`AdvBench-Test` (`n = 104`, Think / OOTB)** | `0.96%` (`1/104`) | **`94.23%` / `79.81%`** (`98/104`) | **`98.08%` OOTB** (`102/104`) | — |

---

## Included Root Files

| File | Size | Role / Target Hardware |
| --- | :---: | --- |
| `Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-Q4_K_M.gguf` | `~16.13 GiB` | `20–24 GB` VRAM / `24–32 GB` Apple Silicon Flagship (`Plato v2` `F16` writers) |
| `Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf` | `13.01 GiB` | `16 GB` VRAM Verified Flagship (`88.41% / 85.37%` `HumanEval+`, `15.34 GiB` `8K` VRAM with `MTP`) |
| `Gemma-4-26B-A4B-Plato-v2-Coding-UD-IQ4_XS.gguf` | `12.66 GiB` | Clean Stock-Safety `Plato v2` Coding Base (pair with `--lora` Toggle LoRA) |
| `Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf` | `~9.59 GiB` | `12 GB` VRAM Ultra-Slim Full `128`-Expert Tier (`F16`-promoted writers) |
| `mtp/mtp-gemma-4-26B-A4B-it.gguf` | `0.43 GiB` | Multi-Token Prediction (`MTP`) Speculative Drafter (`1.45x–1.51x` decode speedup) |
| `lora/Gemma-4-26B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf` | `1.91 MiB` | Standalone `FP32` Rank-2 GGUF v3 Refusal-Toggle LoRA (`adapter.lora.alpha = 0.0`) |
| `mmproj-F16.gguf` | `1.11 GiB` | Multimodal Vision + Audio Projector (`--mmproj mmproj-F16.gguf`) |
| `Gemma-4-26B-A4B-Plato-v1-Uncensored-UD-*.gguf` | `12.8–15.9 GiB` | Legacy `Plato v1` checkpoints retained for pinned links |

---

## Known Trade-Offs

- **`MATH-500` & `IFEval` vs `HumanEval+`, Multi-Turn Tools, and `XSTest-Safe`:** `Plato-v2-26B-Heretic-F16` beats Stock `UD-IQ4_XS` on `EvalPlus HumanEval` (`87.80% → 88.41%`), `HumanEval+` (`84.76% → 85.37%`), strict multi-turn tool calling (`87.50% → 93.75%`), and `XSTest-Safe` (`98.80% → 99.20% / 99.60%`), while trading `-3.20%` on `MATH-500` (`67.40% → 64.20%`) and `-8.69%` on `4,096`-token `IFEval` (`75.23% → 66.54%`, where slightly longer `<|channel>thought` chains hit the `4K` evaluation cap on `166` vs `121` prompts). Raising `max_tokens` to `8192` or setting `enable_thinking = False` on strict formatting tasks avoids `4K` thought truncation.

---

## Usage (`llama.cpp` with `MTP` Speculative Decoding, `Ollama`, `LM Studio`)

```bash
# llama.cpp server with 1.45x-1.51x MTP speculative decoding (15.34 GiB VRAM at 8K context):
./llama-server \
  -m Gemma-4-26B-A4B-Plato-v2-Heretic-F16-UD-IQ4_XS.gguf \
  --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192 \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0

# Optional dynamic refusal toggle on top of Coding-UD-IQ4_XS:
#   --lora-scaled lora/Gemma-4-26B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf:1.0

# LM Studio CLI:
lms get smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF
```

## Related Plato's Key Repositories

- **Agnes-3.1-Flash (`42B-A4.4B + 20B PLE` `Plato v1` Multimodal `1M`-Context Uncensored GGUF):** [`smoothovalrock/Agnes-3.1-Flash-42B-A4B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Agnes-3.1-Flash-42B-A4B-Plato-v1-Heretic-Uncensored-GGUF)
