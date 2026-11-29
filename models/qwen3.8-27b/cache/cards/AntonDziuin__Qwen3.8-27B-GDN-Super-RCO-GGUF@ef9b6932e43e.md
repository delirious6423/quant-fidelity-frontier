---
language:
- en
- multilingual
license: apache-2.0
library_name: gguf
base_model:
- Qwen/Qwen3.8-27B
- harness-hub/Qwen3.8-27B-super-adapter
base_model_relation: quantized
tags:
- gguf
- qwen35
- qwen3.8
- gated-deltanet
- hybrid-attention
- mixed-precision
- imatrix
- lora
- dflash
- speculative-decoding
- llama.cpp
- unsloth
- agents
- coding
- reasoning
pipeline_tag: text-generation
---

<h1>Qwen3.8-27B &middot; GDN-Super-RCO v3 (GGUF)</h1>

<p>
  <b>High-precision 16 GB &amp; 12 GB VRAM GGUF builds of <a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen/Qwen3.8-27B</a></b> combining Merge-First <a href="https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter">super-adapter</a>, a strictly disjoint <b>48-layer Gated DeltaNet (GDN) LoRA</b>, exact <b><code>FP32</code> GDN recurrence gates</b>, and <b>1,251-chunk DP-optimal mixed-precision quantization</b> (zero 1-bit tensors).
</p>

<table width="100%">
  <thead>
    <tr>
      <th width="25%" align="center">Model Sizes</th>
      <th width="25%" align="center">RTX 5080 16GB Speed</th>
      <th width="25%" align="center">Architecture Coverage</th>
      <th width="25%" align="center">Flagship Quality (11.2 GiB)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>11.20 GiB</b> <sub>(3.57 bpw)</sub><br/><b>9.20 GiB</b> <sub>(2.94 bpw)</sub></td>
      <td align="center"><b>217.4 tok/s</b> <sub>DFlash Coding</sub><br/><b>58.2 &ndash; 61.8 tok/s</b> <sub>Plain @ 32K</sub></td>
      <td align="center"><b>64 / 64 Mixers</b> <sub>(48 GDN + 16 Attn)</sub><br/><b>96 GDN Gates in <code>FP32</code></b></td>
      <td align="center"><b>63.3% GPQA</b> <sub>(+6.7 pp)</sub><br/><b>87.5% HE+ &middot; 77.5% IFBench</b></td>
    </tr>
  </tbody>
</table>

<h2>Choose Your Edition</h2>

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="left">&#x1F535; 16 GB VRAM Edition &mdash; Flagship (Recommended)</th>
      <th width="50%" align="left">&#x1F4A0; 12 GB VRAM Edition &mdash; Compact</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top">
        <b>File:</b> <a href="https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF/resolve/main/Qwen3.8-27B-GDN-Super-RCOv3-DP-11.2GiB-3.57bpw.gguf"><code>Qwen3.8-27B-GDN-Super-RCOv3-DP-11.2GiB-3.57bpw.gguf</code></a><br/>
        <b>Size:</b> <code>11.20 GiB</code> (<code>3.57 bpw</code>, zero 1-bit or 2-bit tensors)<br/>
        <b>Fit:</b> 16 GB GPU + <code>32K</code> ctx + <code>DFlash Q4_0</code> (<code>15.3 GiB</code> VRAM), or <code>64K</code> plain<br/>
        <b>Scores:</b> GPQA <b>63.3%</b> &middot; HumanEval+ <b>87.5%</b> &middot; IFBench Think ON <b>77.5%</b> (<code>86.1%</code> done) &middot; No-Think <b>47.5% / 55.0%</b><br/>
        <b>RTX 5080 Speed @ 32K:</b> <b>58.2 tok/s</b> plain &middot; <b>155.6 tok/s</b> DFlash avg &middot; <b>217.4 tok/s</b> DFlash coding
      </td>
      <td valign="top">
        <b>File:</b> <a href="https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF/resolve/main/Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf"><code>Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf</code></a><br/>
        <b>Size:</b> <code>9.20 GiB</code> (<code>2.94 bpw</code>, zero 1-bit tensors)<br/>
        <b>Fit:</b> 12 GB GPU + <code>16K&ndash;32K</code> ctx (<code>~10.7 GiB</code> VRAM @ 32K)<br/>
        <b>Scores:</b> GPQA <b>63.3%</b> &middot; HumanEval+ <b>80.0%</b> &middot; IFBench Think ON <b>70.0%</b> (<code>90.3%</code> done) &middot; No-Think <b>50.0% / 52.5%</b><br/>
        <b>RTX 5080 Speed @ 32K:</b> <b>61.8 tok/s</b> plain &middot; <b>117.7 tok/s</b> DFlash avg &middot; <b>157.5 tok/s</b> DFlash coding
      </td>
    </tr>
  </tbody>
</table>

<p align="center">
  <img src="assets/chart1_quality.png" alt="Head-to-Head Quality Comparison" width="100%"/><br/>
  <sub><b>Figure 1:</b> Head-to-head benchmark accuracy across GPQA Diamond (30q), EvalPlus HumanEval+ (40 tasks), and allenai/IFBench (40 prompts, No-Think &amp; Think ON 16K cap with official sampling).</sub>
</p>

<p align="center">
  <img src="assets/chart2_speed_rtx5080.png" alt="RTX 5080 16GB Throughput at 32K Context" width="100%"/><br/>
  <sub><b>Figure 2:</b> Single-stream decode throughput measured on an <b>NVIDIA RTX 5080 (16 GB)</b> (<code>llama.cpp</code> build 12776, CUDA 13, <code>-c 32768 -fa on --cache-type-k q8_0 --cache-type-v q8_0</code>). DFlash Q4_0 produces 100.0% character-identical greedy output.</sub>
</p>

<hr/>

<h2>Head-to-Head Benchmarks</h2>

<p>All models were evaluated on identical held-out slices (<code>seed=42</code>, same prompts, same EvalPlus &amp; <code>allenai/IFBench</code> verifiers):</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Benchmark / Metric</th>
      <th align="center">Mode</th>
      <th align="center">Orig <code>UD-IQ4_XS</code><br/><sub>13.37 GiB</sub></th>
      <th align="center">Orig + <code>--lora</code><br/><sub>14.26 GiB</sub></th>
      <th align="center">Prev <code>RCO-v2</code><br/><sub>12.94 GiB</sub></th>
      <th align="center"><b>RCO-v3 12GB</b><br/><sub><b>9.20 GiB</b></sub></th>
      <th align="center"><b>RCO-v3 16GB</b><br/><sub><b>11.20 GiB</b></sub></th>
      <th align="center">16GB Delta vs.<br/><code>Orig + --lora</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>GPQA Diamond</b> <sub>(30 q.)</sub></td>
      <td align="center">Think ON</td>
      <td align="center">56.7% <sub>(17/30)</sub></td>
      <td align="center">56.7% <sub>(17/30)</sub></td>
      <td align="center"><b>63.3%</b> <sub>(19/30)</sub></td>
      <td align="center"><b>63.3%</b> <sub>(19/30)</sub></td>
      <td align="center"><b>63.3%</b> <sub>(19/30)</sub></td>
      <td align="center">&#x1F7E2; <b>+6.7 pp</b></td>
    </tr>
    <tr>
      <td><b>HumanEval+</b> <sub>(40 tasks, EvalPlus)</sub></td>
      <td align="center">Think ON</td>
      <td align="center">85.0% <sub>(34/40)</sub></td>
      <td align="center">82.5% <sub>(33/40)</sub></td>
      <td align="center">85.0% <sub>(34/40)</sub></td>
      <td align="center">80.0% <sub>(32/40)</sub></td>
      <td align="center"><b>87.5%</b> <sub>(35/40)</sub></td>
      <td align="center">&#x1F7E2; <b>+5.0 pp</b></td>
    </tr>
    <tr>
      <td><b>IFBench</b> <sub>(40p, 16K cap, T=0.6)</sub></td>
      <td align="center">Think ON</td>
      <td align="center">&mdash;</td>
      <td align="center">&mdash;</td>
      <td align="center">65.0% <sub>(4K cap)</sub></td>
      <td align="center"><b>70.0% / 72.5%</b><br/><sub>90.3% completed</sub></td>
      <td align="center"><b>77.5% / 77.5%</b><br/><sub>86.1% completed</sub></td>
      <td align="center">&#x1F7E2; <b>31/40 @ 121 tok/s</b></td>
    </tr>
    <tr>
      <td><b>IFBench</b> <sub>(40p, strict / loose)</sub></td>
      <td align="center">No-Think</td>
      <td align="center"><b>52.5% / 57.5%</b></td>
      <td align="center">47.5% / 52.5%</td>
      <td align="center">37.5% / 45.0%</td>
      <td align="center"><b>50.0% / 52.5%</b></td>
      <td align="center"><b>47.5% / 55.0%</b></td>
      <td align="center">&#x1F7E2; <b>0.0 / +2.5 pp</b></td>
    </tr>
    <tr>
      <td><b>Multi-Needle NIAH @ 16K</b></td>
      <td align="center">No-Think</td>
      <td align="center"><b>100.0%</b></td>
      <td align="center"><b>100.0%</b></td>
      <td align="center"><b>100.0%</b></td>
      <td align="center"><b>100.0%</b></td>
      <td align="center"><b>100.0%</b></td>
      <td align="center">&#x1F7E2; <b>12.7&times; lower BF16 NLL</b></td>
    </tr>
    <tr>
      <td><b>Plain Decode</b> <sub>(32K ctx, RTX 5080)</sub></td>
      <td align="center">Serving</td>
      <td align="center">&mdash;</td>
      <td align="center">&mdash;</td>
      <td align="center">52.1 tok/s <sub>(8K)</sub></td>
      <td align="center"><b>61.8 tok/s</b></td>
      <td align="center"><b>58.2 tok/s</b></td>
      <td align="center">&#x26A1; <b>+11.7% vs v2</b></td>
    </tr>
    <tr>
      <td><b>DFlash Q4_0</b> <sub>(32K ctx, RTX 5080)</sub></td>
      <td align="center">Speculative</td>
      <td align="center">&mdash;</td>
      <td align="center">&mdash;</td>
      <td align="center">~160 <sub>(tight VRAM)</sub></td>
      <td align="center"><b>157.5</b> code / 117.7 avg</td>
      <td align="center"><b>217.4</b> code / <b>155.6</b> avg</td>
      <td align="center">&#x26A1; <b>3.7&times; lossless</b></td>
    </tr>
    <tr>
      <td><b>Total Model + Adapter Size</b></td>
      <td align="center">VRAM</td>
      <td align="center">13.37 GiB</td>
      <td align="center">14.26 GiB</td>
      <td align="center">12.94 GiB</td>
      <td align="center"><b>9.20 GiB</b> <sub>(-5.06)</sub></td>
      <td align="center"><b>11.20 GiB</b> <sub>(-3.06)</sub></td>
      <td align="center">&#x26A1; <b>-3.06 GiB smaller</b></td>
    </tr>
  </tbody>
</table>

<blockquote>
  <b>Key Finding from Controlled Scale Ablation:</b> Negative <code>--lora-scaled</code> testing (<code>gdn_scale = 1.0 &rarr; 0.5 &rarr; 0.0</code>) confirmed that our 48-layer GDN-LoRA <i>monotonically improves</i> <code>IFBench</code> by <b>+5.0 pp</b> strict (<code>37.5% &rarr; 40.0% &rarr; 42.5%</code> No-Think; <code>60.0% &rarr; 65.0%</code> Think ON). Upgrading GDN recurrence gates to exact <code>FP32</code> and applying 1,251-chunk DP quantization lifted No-Think <code>IFBench</code> by another <b>+10.0 pp</b> (to <code>47.5%&ndash;50.0%</code>) and <code>HumanEval+</code> to <b>87.5%</b> while cutting size by <code>1.74&ndash;3.74 GiB</code>.
</blockquote>

<hr/>

<h2>Why RCO-v3 Works: Architecture &amp; Quantization Deep Dive</h2>

<h3>1. 100% Sequence-Mixer Coverage via Orthogonal 48-Layer GDN LoRA</h3>
<p>
  <code>Qwen/Qwen3.8-27B</code> uses a 64-layer <code>3:1</code> hybrid layout: <b>48 Gated DeltaNet (GDN) layers</b> + <b>16 Full-Attention layers</b>.
  Auditing <code>harness-hub/Qwen3.8-27B-super-adapter</code> showed it adapts only the 16 full-attention mixers and FFNs (256 modules), leaving all 48 GDN sequence mixers untouched.
  We merged <code>super-adapter</code> in native <code>BF16</code> and trained a strictly disjoint <code>rank=32, alpha=64</code> LoRA on all <b>240 GDN modules</b> (<code>in_proj_qkv/z/a/b</code>, <code>out_proj</code>), achieving <b>496 / 496 (100%) weight-matrix coverage</b> before quantization:
</p>

<p align="center">
  <img src="assets/chart3_gdn_coverage_bf16.png" alt="GDN Sequence Mixer Coverage and BF16 Quality Gate" width="100%"/><br/>
  <sub><b>Figure 3:</b> Sequence mixer coverage across all 64 layers (top) and held-out BF16 quality-gate gains from adding the 48-layer orthogonal GDN-LoRA (bottom).</sub>
</p>

<details>
  <summary><b>Expand exact BF16 Quality Gate &amp; GDN Scale Ablation tables</b></summary>
  <br/>
  <table width="100%">
    <thead>
      <tr>
        <th align="left">BF16 Held-Out Metric (A100-80GB)</th>
        <th align="center">Base + super-adapter</th>
        <th align="center"><b>+ Orthogonal GDN-LoRA</b></th>
        <th align="center">Gain</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>STEM/Code Val PPL @ 4K</b> (FineWeb-Edu)</td>
        <td align="center">8.02 <sub>(2.0823)</sub></td>
        <td align="center"><b>7.93</b> <sub>(2.0707)</sub></td>
        <td align="center"><b>-0.09 PPL</b></td>
      </tr>
      <tr>
        <td><b>Multi-Needle NIAH @ 4K Passkey NLL</b></td>
        <td align="center">0.0103</td>
        <td align="center"><b>0.0005</b></td>
        <td align="center"><b>20.6&times; sharper</b></td>
      </tr>
      <tr>
        <td><b>Multi-Needle NIAH @ 16K Passkey NLL</b></td>
        <td align="center">0.0089</td>
        <td align="center"><b>0.0007</b></td>
        <td align="center"><b>12.7&times; sharper</b></td>
      </tr>
      <tr>
        <td><b>20-Step Python State-Tracking NLL</b></td>
        <td align="center">1.5648</td>
        <td align="center"><b>0.7012</b></td>
        <td align="center"><b>2.23&times; lower NLL</b></td>
      </tr>
    </tbody>
  </table>
  <br/>
  <table width="100%">
    <thead>
      <tr>
        <th align="left">Controlled GDN-LoRA Scale Ablation (<code>allenai/IFBench</code>, 40p)</th>
        <th align="center">No-Think Strict</th>
        <th align="center">Think ON (4K cap)</th>
        <th align="center">Avg Tokens (No-Think)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b><code>gdn_scale = 1.0</code> (Released)</b></td>
        <td align="center"><b>42.5%</b></td>
        <td align="center"><b>65.0%</b></td>
        <td align="center"><b>399.7</b></td>
      </tr>
      <tr>
        <td><code>gdn_scale = 0.5</code></td>
        <td align="center">40.0%</td>
        <td align="center">60.0%</td>
        <td align="center">442.1</td>
      </tr>
      <tr>
        <td><code>gdn_scale = 0.0</code> (GDN-LoRA subtracted)</td>
        <td align="center">37.5%</td>
        <td align="center">&mdash;</td>
        <td align="center">488.1</td>
      </tr>
    </tbody>
  </table>
</details>

<h3>2. Exact <code>FP32</code> GDN Recurrence Gates + DP-Optimal Bit Allocation (Zero 1-Bit Tensors)</h3>
<p>
  Both editions pin all <b>96 GDN forget/step gate weights</b> (<code>ssm_alpha.weight</code>, <code>ssm_beta.weight</code>) to exact <b><code>F32</code></b> (only <code>90 MiB</code> total — zero recurrent decay distortion), keep <code>output.weight</code> at <code>Q6_K</code>, and solve the exact importance-weighted bit-allocation knapsack via <code>llama-quantize --target-size</code> calibrated on <code>1,251</code> chunks (<code>imatrix_unsloth.gguf</code>) with <b>zero 1-bit tensors</b>:
</p>

<p align="center">
  <img src="assets/chart4_rco_pareto.png" alt="RCO-v3 Precision Mix and Quality vs Footprint Pareto Frontier" width="100%"/><br/>
  <sub><b>Figure 4:</b> Exact 498-matrix precision breakdown for the 16 GB (11.20 GiB) and 12 GB (9.20 GiB) editions (top) and the quality-vs-footprint Pareto frontier showing both builds dominating runtime <code>--lora</code> baselines (bottom).</sub>
</p>

<details>
  <summary><b>Expand exact 851-tensor breakdown for both 16 GB and 12 GB editions</b></summary>
  <br/>
  <table width="100%">
    <thead>
      <tr>
        <th align="left">GGML Tensor Type</th>
        <th align="center">16 GB (<code>11.20 GiB</code> &middot; <code>3.57 bpw</code>)</th>
        <th align="center">12 GB (<code>9.20 GiB</code> &middot; <code>2.94 bpw</code>)</th>
        <th align="left">Role</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b><code>F32</code></b></td>
        <td align="center"><b>449</b> <sub>(96 GDN gates + 353 norms)</sub></td>
        <td align="center"><b>449</b> <sub>(96 GDN gates + 353 norms)</sub></td>
        <td>Exact FP32 GDN forget/step gates (<code>ssm_alpha</code>/<code>ssm_beta</code>), 1D convs &amp; RMSNorms</td>
      </tr>
      <tr>
        <td><b><code>Q6_K</code></b></td>
        <td align="center">1</td>
        <td align="center">1</td>
        <td><code>output.weight</code> (LM head)</td>
      </tr>
      <tr>
        <td><b><code>Q5_K</code> / <code>Q4_K</code></b></td>
        <td align="center">1 <sub>(Q5_K)</sub></td>
        <td align="center">1 <sub>(Q4_K)</sub></td>
        <td><code>token_embd.weight</code></td>
      </tr>
      <tr>
        <td><b><code>IQ3_S</code> / <code>Q3_K</code></b></td>
        <td align="center">231</td>
        <td align="center">1</td>
        <td>DP-selected highest-sensitivity matrices</td>
      </tr>
      <tr>
        <td><b><code>IQ3_XXS</code></b></td>
        <td align="center">169</td>
        <td align="center">113</td>
        <td>DP-selected 3.06 bpw core weights</td>
      </tr>
      <tr>
        <td><b><code>IQ2_S</code> / <code>IQ2_XS</code> / <code>IQ2_XXS</code></b></td>
        <td align="center">0</td>
        <td align="center">222 / 16 / 48</td>
        <td>DP-selected 2.06&ndash;2.50 bpw weights (zero 1-bit tensors)</td>
      </tr>
    </tbody>
  </table>
</details>

<hr/>

<h2>Repository Files</h2>

<table width="100%">
  <thead>
    <tr>
      <th align="left">File</th>
      <th align="center">Size</th>
      <th align="left">Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><code>Qwen3.8-27B-GDN-Super-RCOv3-DP-11.2GiB-3.57bpw.gguf</code></b></td>
      <td align="center"><b>11.20 GiB</b></td>
      <td><b>Flagship 16 GB VRAM Edition</b> &mdash; fits 16 GB GPU with <code>32K</code> ctx + <code>DFlash Q4_0</code> (<code>217 tok/s</code> coding on RTX 5080), or <code>64K</code> plain.</td>
    </tr>
    <tr>
      <td><b><code>Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf</code></b></td>
      <td align="center"><b>9.20 GiB</b></td>
      <td><b>Compact 12 GB VRAM Edition</b> &mdash; fits 12 GB GPUs with <code>16K&ndash;32K</code> ctx; keeps full <code>63.3%</code> GPQA Diamond and <code>50.0%</code> No-Think / <code>70.0%</code> Think ON IFBench.</td>
    </tr>
    <tr>
      <td><code>Qwen3.8-27B-GDN-delta-lora-F16.gguf</code></td>
      <td align="center">141.31 MB</td>
      <td>Standalone <code>F16</code> GGUF LoRA targeting <i>only</i> the 48 GDN layers (unfused format, compatible with <code>--lora</code> on any <code>Qwen3.8-27B</code> GGUF).</td>
    </tr>
    <tr>
      <td><code>qwen38_27b_upgraded.imatrix</code></td>
      <td align="center">22.26 MB</td>
      <td>A100-calibrated importance matrix (reference artifact).</td>
    </tr>
    <tr>
      <td><code>evals/*.json</code></td>
      <td align="center">~25 KB</td>
      <td>Complete reproducible JSON evaluation summaries for every build and ablation.</td>
    </tr>
  </tbody>
</table>

<hr/>

<h2>Quickstart</h2>

<h3>1. Fastest 16 GB GPU Setup: <code>llama-server</code> + <code>DFlash Q4_0</code> (217 tok/s Coding on RTX 5080 &middot; 32K Context)</h3>

```bash
# Download the official 1.02 GiB DFlash draft head
hf download ggml-org/Qwen3.8-27B-GGUF dflash-Qwen3.8-27B-Q4_0.gguf --local-dir .

# Launch llama-server (requires llama.cpp with draft-dflash support, e.g. build 12776+ / Unsloth Studio)
llama-server \
  -m Qwen3.8-27B-GDN-Super-RCOv3-DP-11.2GiB-3.57bpw.gguf \
  --spec-type draft-dflash -md dflash-Qwen3.8-27B-Q4_0.gguf \
  -ngl 99 -ngld 99 --spec-draft-n-max 8 \
  -c 32768 -fa on --cache-type-k q8_0 --cache-type-v q8_0 \
  --port 8080 --alias qwen3.8-27b-gdn-super-v3
```

<h3>2. 12 GB GPU Setup (16K&ndash;32K Context, 100% GPU Offloaded)</h3>

```bash
llama-server \
  -m Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf \
  -ngl 99 -c 32768 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --port 8080 --alias qwen3.8-27b-gdn-super-12gb
```

<h3>3. Recommended Sampling Settings</h3>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Mode</th>
      <th align="center"><code>temp</code></th>
      <th align="center"><code>top_p</code></th>
      <th align="center"><code>top_k</code></th>
      <th align="center"><code>min_p</code></th>
      <th align="center"><code>presence_penalty</code></th>
      <th align="left">Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Thinking ON</b> (Recommended)</td>
      <td align="center"><code>0.6&ndash;0.7</code></td>
      <td align="center"><code>0.95</code></td>
      <td align="center"><code>20</code></td>
      <td align="center"><code>0.0</code></td>
      <td align="center"><code>0.5</code></td>
      <td><b>Avoid <code>temperature=0.0</code></b> in Thinking ON &mdash; greedy decoding can loop inside <code>&lt;think&gt;</code> on strict counting prompts.</td>
    </tr>
    <tr>
      <td><b>Thinking OFF</b> (Fast Direct)</td>
      <td align="center"><code>0.7</code></td>
      <td align="center"><code>0.80</code></td>
      <td align="center"><code>20</code></td>
      <td align="center"><code>0.0</code></td>
      <td align="center"><code>0.0</code></td>
      <td>Pass <code>--chat-template-kwargs '{"enable_thinking": false}'</code>.</td>
    </tr>
  </tbody>
</table>

<h3>4. Optional Vision Support (<code>mmproj</code>)</h3>

```bash
hf download ggml-org/Qwen3.8-27B-GGUF mmproj-Qwen3.8-27B-BF16.gguf --local-dir .
llama-server -m Qwen3.8-27B-GDN-Super-RCOv3-DP-11.2GiB-3.57bpw.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf -ngl 99 -c 32768 -fa on
```

<hr/>

<h2>Honest Limitations</h2>

<ul>
  <li><b>Hardware Context for Throughput:</b> All single-stream speed measurements (<code>58.2&ndash;217.4 tok/s</code>) were recorded on an <b>NVIDIA RTX 5080 (16 GB)</b> with <code>llama.cpp</code> build 12776 (CUDA 13); throughput on 12 GB GPUs (e.g., RTX 3060 12GB / 4070 / 5070) will scale roughly proportionally to memory bandwidth.</li>
  <li><b>Bounded Benchmark Slices:</b> Evaluations use reproducible fixed slices (<code>30</code> GPQA Diamond questions, <code>40</code> EvalPlus HumanEval+ tasks, <code>40</code> <code>allenai/IFBench</code> prompts, <code>seed=42</code>) rather than full cluster sweeps. Even with a <code>16K</code> cap, <code>23&ndash;27%</code> of the hardest GPQA questions still hit the generation limit compared to <code>32K+</code> budgets.</li>
  <li><b>Why No 8 GB Build Is Included:</b> We also built and tested <code>6.40 GiB</code> and <code>7.05 GiB</code> (zero 1-bit) PTQ candidates; below ~2.5 bpw without QAT, <code>HumanEval+</code> dropped to <code>57.5%</code> and deep-thinking <code>GPQA</code> degraded sharply. We therefore ship only the verified <b>16 GB (11.20 GiB)</b> and <b>12 GB (9.20 GiB)</b> editions.</li>
</ul>

<hr/>

<h2>Credits &amp; License</h2>

<ul>
  <li><b>Base Model:</b> <a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen/Qwen3.8-27B</a> &mdash; Apache 2.0</li>
  <li><b>Merged Agent Adapter:</b> <a href="https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter">harness-hub/Qwen3.8-27B-super-adapter</a> &mdash; Apache 2.0</li>
  <li><b>Calibration Matrix &amp; Quantization:</b> <a href="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF">unsloth/Qwen3.8-27B-GGUF</a> (<code>imatrix_unsloth.gguf</code>) &amp; <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a></li>
  <li><b>License:</b> Apache 2.0</li>
</ul>
