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
- 8gb-vram
- 12gb-vram
- gemma4
- gemma-4
- moe
- pruned
- mtp
- uncensored
- heretic
- coding
- tool-calling
- platos-key
- multilingual
---

# Gemma-4-13B-A4B · Plato v2 `8GB-VRAM` Ultra-Slim GGUF (`UD-IQ2_XXS` · `4.90 GiB` Coding & `5.45 GiB` Heretic-F16 + `MTP`)

> **License (`LicenseRef-MITNC-1.0`):** Original surgical deltas, `128 → 56` zero-requantization MoE carving, Pre-PostNorm 3-gate refusal projection, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](LICENSE). Upstream base weights (`google/gemma-4-26B-A4B-it`) remain Apache-2.0, and the underlying `Unsloth Dynamic` quantization layout builds on `unsloth/gemma-4-26B-A4B-it-GGUF`.

Dedicated `8 GB` / `12 GB` GPU repository for the ultra-slim **`4.90 GiB` (`Coding`)** and **`5.45 GiB` (`Heretic-F16`)** `UD-IQ2_XXS` checkpoints of `Gemma-4-13B-A4B` (`56 / 128` zero-requantization carved experts, full `3.8B` `top_k = 8` active parameters per token) paired with the native **`0.43 GiB` `mtp/mtp-gemma-4-26B-A4B-it.gguf`** speculative drafter.

- **Verified `8 GB` GPU Fit (`8,192`-Token Context + `F16` KV + `MTP` Loaded):** **`7.88 GiB` total VRAM** on `Heretic-F16` (`7.45 GiB` without `MTP`; `~7.33 GiB` on `Coding` with `MTP`), decoding at **`323.24 tok/s`** (`1.44x` `MTP` speedup) and scoring **`93.75%`** (`30/32`) on strict multi-turn tool calling.
- **Full `13B-A4B` Tier Ladder (`UD-IQ4_XS` `7.31 GiB`, `UD-Q4_K_M` `8.75 GiB`, `Q8_0` `12.28 GiB`):** [`smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF)
- **Full `26B-A4B` (`128`-Expert) `Plato v2` Sibling:** [`smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF)


<div class="phw">
<p class="phw-h">Interactive Hardware Selector — Pick Your GPU VRAM or Mac Memory</p>
<div role="radiogroup" aria-label="Hardware tier">
<div class="phw-row"><span class="phw-lbl">Discrete GPU</span><div class="phw-chips"><input class="phw-rad" type="radio" name="phw-g4" id="phw-t1" checked><label class="phw-chip" for="phw-t1">8 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t2"><label class="phw-chip" for="phw-t2">12 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t3"><label class="phw-chip" for="phw-t3">16 GB VRAM</label><input class="phw-rad" type="radio" name="phw-g4" id="phw-t4"><label class="phw-chip" for="phw-t4">24 GB+ VRAM</label></div></div>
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

## Verified Telemetry (`UD-IQ2_XXS` vs `13B` & `26B` `UD-IQ4_XS`)

| Metric | `26B` Stock (`UD-IQ4_XS`) | `13B` `Plato-v2-Heretic-F16` (`UD-IQ4_XS`) | `13B` `Plato-v2-Heretic-F16` (`UD-IQ2_XXS`) | `13B` `Plato-v2-Coding` (`UD-IQ2_XXS`) |
| --- | :---: | :---: | :---: | :---: |
| **GGUF File Size** | `12.66 GiB` | `7.31 GiB` | **`5.45 GiB`** | **`4.90 GiB`** |
| **1-User `8K` VRAM (no `MTP`)** | `~14.6 GiB` | `9.31 GiB` | **`7.45 GiB`** | **`~6.90 GiB`** |
| **1-User `8K` VRAM (with `MTP`)** | `~15.0 GiB` | `9.73 GiB` | **`7.88 GiB`** (fits `8 GB` GPU) | **`~7.33 GiB`** (fits `8 GB` GPU) |
| **1-User `MTP` Decode Speed (`H100`)** | `220.2 tok/s` (no `MTP`) | `285.41 tok/s` (`1.39x`) | **`323.24 tok/s` (`1.44x`)** | **`~325 tok/s`** |
| **Agentic Multi-Turn Tools (`n = 32`)** | `87.50%` | `90.62%` | **`93.75%`** (`30/32`) | — |
| **Unlooped Hard STEM & Code (`n = 28`)** | `64.29%` | `39.29%` | **`50.00%`** (`14/28`) | — |

---

## Included Files

- `Gemma-4-13B-A4B-Plato-v2-Coding-UD-IQ2_XXS.gguf` (`4.90 GiB` — stock-safety Coding & Agentic checkpoint)
- `Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf` (`5.45 GiB` — standalone Pre-PostNorm 3-Gate Uncensored checkpoint with `41` `F16`-promoted writers)
- `mtp/mtp-gemma-4-26B-A4B-it.gguf` (`0.43 GiB` — native `MTP` speculative drafter)
- `lora/Gemma-4-13B-A4B-Plato-v2-Heretic-Toggle-LoRA.gguf` (`1.91 MiB` — optional Rank-2 `--lora-scaled` refusal toggle on top of `Coding`)
- `mmproj-F16.gguf` (`1.11 GiB` — multimodal Vision + Audio projector)

---

## Usage (`8 GB` GPU with `8K` Context + `MTP`)

```bash
./llama-server \
  -m Gemma-4-13B-A4B-Plato-v2-Heretic-F16-UD-IQ2_XXS.gguf \
  --model-draft mtp/mtp-gemma-4-26B-A4B-it.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 999 -fa on -ctk f16 -ctv f16 --jinja -c 8192 \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0
```
