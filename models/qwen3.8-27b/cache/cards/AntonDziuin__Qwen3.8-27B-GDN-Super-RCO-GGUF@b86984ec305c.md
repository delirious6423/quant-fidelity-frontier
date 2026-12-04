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
  <b>Mixed-precision 16 GB &amp; 12 GB VRAM GGUF builds of <a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen/Qwen3.8-27B</a> (26.9B parameters)</b> combining BF16 Merge-First <a href="https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter">super-adapter</a>, an orthogonal <b>48-layer Gated DeltaNet (GDN) LoRA</b>, exact <b><code>FP32</code> GDN recurrence gates</b>, and <b>1,251-chunk DP-optimal mixed-precision quantization</b> (zero 1-bit tensors).
</p>

<blockquote>
  <b>What does "RCO" mean in the name?</b> The naming is inspired by <b>RCO (Riemannian Constrained Optimization)</b> from ISTA-DASLab's <a href="https://github.com/IST-DASLab/RCO">GSQ-RCO</a> mixed-precision framework (budget-constrained per-tensor bit allocation that protects high-sensitivity layers). Note on implementation: these <code>RCOv3-DP</code> builds do <i>not</i> run ISTA-DASLab's Riemannian solver; instead, they combine <b>RCO-inspired sensitivity pinning</b> (all 96 GDN recurrence gates <code>ssm_alpha</code>/<code>ssm_beta</code> pinned to exact <code>F32</code>, <code>output.weight</code> at <code>Q6_K</code>, <code>token_embd</code> at <code>Q5_K</code>/<code>Q4_K</code>) with <code>llama.cpp</code>'s exact dynamic-programming knapsack bit allocator (<code>llama-quantize --target-size</code> calibrated on the 1,251-chunk <code>imatrix_unsloth.gguf</code>).
</blockquote>

<table width="100%">
  <thead>
    <tr>
      <th width="25%" align="center">Model Sizes (26.9B Params)</th>
      <th width="25%" align="center">RTX 5080 16GB Speed @ 32K</th>
      <th width="25%" align="center">Architecture Coverage</th>
      <th width="25%" align="center">Verification Scope</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>11.20 GiB</b> <sub>(3.57 bpw)</sub><br/><b>9.20 GiB</b> <sub>(2.94 bpw)</sub></td>
      <td align="center"><b>58.2 &ndash; 61.8 tok/s</b> <sub>Plain</sub><br/><b>155.6 avg / 217.4 code</b> <sub>DFlash (16GB)</sub></td>
      <td align="center"><b>64 / 64 Mixers</b> <sub>(48 GDN + 16 Attn)</sub><br/><b>96 GDN Gates in <code>FP32</code></b></td>
      <td align="center"><b>Bounded Smoke Slices</b> <sub>(30&ndash;40 items)</sub><br/><sub>Full sets &amp; BF16 KLD planned</sub></td>
    </tr>
  </tbody>
</table>

<h2>Choose Your Edition &amp; Real VRAM Budget</h2>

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
        <b>Measured VRAM (RTX 5080, Win 11, <code>nvidia-smi</code> total):</b><br/>
        &bull; Plain @ <code>32K</code> (<code>q8_0</code> KV): <code>13.5&ndash;13.9 GiB</code> total (<code>~12.9 GiB</code> process)<br/>
        &bull; <code>DFlash Q4_0</code> @ <code>32K</code>: <code>15.0&ndash;15.2 GiB</code> total (fits 16 GB)<br/>
        <b>RTX 5080 Speed @ 32K:</b> <b>58.2 tok/s</b> plain &middot; <b>155.6 tok/s</b> DFlash avg &middot; <b>217.4 tok/s</b> DFlash coding
      </td>
      <td valign="top">
        <b>File:</b> <a href="https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF/resolve/main/Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf"><code>Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf</code></a><br/>
        <b>Size:</b> <code>9.20 GiB</code> (<code>2.94 bpw</code>, zero 1-bit tensors)<br/>
        <b>Measured / Component VRAM (<code>q8_0</code> KV, plain, no draft):</b><br/>
        &bull; <code>16K</code> ctx: <code>~10.8 GiB</code> process (<code>~11.5&ndash;11.8 GiB</code> Win 11 total) &mdash; <b>recommended for 12 GB</b><br/>
        &bull; <code>32K</code> ctx: <code>~11.3 GiB</code> process / <b><code>11.88&ndash;12.40 GiB</code></b> Win 11 <code>nvidia-smi</code> total (tight on Windows; fits headless Linux or with <code>-ot token_embd.weight=CPU</code>)<br/>
        <b>RTX 5080 16GB Speed @ 32K:</b> <b>61.8 tok/s</b> plain. <i>(DFlash numbers below were also measured on RTX 5080 16GB at <code>13.3&ndash;13.8 GiB</code> total VRAM and do <b>not</b> fit on 12 GB GPUs.)</i>
      </td>
    </tr>
  </tbody>
</table>

<h3>Measured VRAM Component Breakdown (<code>q8_0</code> KV Cache, Flash Attention ON)</h3>

<p>
  Because <code>Qwen3.8-27B</code> has 48 recurrent GDN layers (constant <code>149.6 MiB</code> state regardless of context) and only 16 full-attention layers, KV growth is modest (<code>544 MiB</code> per 16K tokens at <code>q8_0</code>). However, on <b>12 GB GPUs under Windows</b> (where WDDM/desktop typically reserves <code>0.6&ndash;1.2 GiB</code> VRAM), <code>32K</code> full offload sits right at the 12 GB ceiling:
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Configuration</th>
      <th align="center">Weights</th>
      <th align="center">KV + GDN State (<code>q8_0</code>)</th>
      <th align="center">Compute + CUDA</th>
      <th align="center">Draft (<code>DFlash</code>)</th>
      <th align="center">Measured Win 11 Total (<code>nvidia-smi</code>)</th>
      <th align="center">12 GB / 16 GB Fit</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>9.20 GiB &middot; Plain @ 16K</b></td>
      <td align="center">9.19 GiB</td>
      <td align="center">0.68 GiB <sub>(694 MiB)</sub></td>
      <td align="center">~0.9 GiB</td>
      <td align="center">&mdash;</td>
      <td align="center">~11.4&ndash;11.7 GiB <sub>(est. from 32K)</sub></td>
      <td align="center"><b>12 GB OK</b> <sub>(recommend 16K or <code>q4_0</code> KV)</sub></td>
    </tr>
    <tr>
      <td><b>9.20 GiB &middot; Plain @ 32K</b></td>
      <td align="center">9.19 GiB</td>
      <td align="center">1.21 GiB <sub>(1,238 MiB)</sub></td>
      <td align="center">~0.9 GiB</td>
      <td align="center">&mdash;</td>
      <td align="center"><b>11.88&ndash;12.40 GiB</b> <sub>(12,169&ndash;12,700 MiB)</sub></td>
      <td align="center"><b>Tight on 12 GB Win</b> <sub>(use <code>-ot token_embd.weight=CPU</code>)</sub></td>
    </tr>
    <tr>
      <td><b>9.20 GiB &middot; DFlash @ 32K</b></td>
      <td align="center">9.19 GiB</td>
      <td align="center">1.21 GiB</td>
      <td align="center">~1.1 GiB</td>
      <td align="center">~1.4 GiB</td>
      <td align="center"><b>13.32&ndash;13.84 GiB</b> <sub>(13,641&ndash;14,175 MiB)</sub></td>
      <td align="center"><b>16 GB only</b> <sub>(measured on RTX 5080)</sub></td>
    </tr>
    <tr>
      <td><b>11.20 GiB &middot; Plain @ 32K</b></td>
      <td align="center">11.19 GiB</td>
      <td align="center">1.21 GiB</td>
      <td align="center">~0.9 GiB</td>
      <td align="center">&mdash;</td>
      <td align="center"><b>13.51&ndash;13.93 GiB</b> <sub>(13,839&ndash;14,269 MiB)</sub></td>
      <td align="center"><b>16 GB comfortable</b></td>
    </tr>
    <tr>
      <td><b>11.20 GiB &middot; DFlash @ 32K</b></td>
      <td align="center">11.19 GiB</td>
      <td align="center">1.21 GiB</td>
      <td align="center">~1.1 GiB</td>
      <td align="center">~1.4 GiB</td>
      <td align="center"><b>14.95&ndash;15.18 GiB</b> <sub>(15,313&ndash;15,548 MiB)</sub></td>
      <td align="center"><b>16 GB full fit</b></td>
    </tr>
  </tbody>
</table>

<p>
  <sub><b>Note on Vision (<code>mmproj</code>) on 12 GB GPUs:</b> Adding <code>mmproj-Qwen3.8-27B-BF16.gguf</code> (~0.8&ndash;1.0+ GiB plus vision compute buffers) will exceed 12 GB VRAM at <code>16K&ndash;32K</code> context unless you reduce context (e.g., <code>8K</code>) or offload embeddings / a few layers to CPU (<code>-ot token_embd.weight=CPU</code> saves <code>682 MiB</code> VRAM with minimal decode impact).</sub>
</p>

<p align="center">
  <img src="assets/chart1_quality.png" alt="Bounded-Slice Sanity-Check Benchmarks with 95% Wilson Confidence Intervals" width="100%"/><br/>
  <sub><b>Figure 1:</b> Bounded-slice sanity checks across GPQA Diamond (30 q.), EvalPlus HumanEval+ (40 tasks), and allenai/IFBench (40 prompts) with exact <code>k/N</code> counts and <b>95% Wilson confidence intervals</b> (~&plusmn;10&ndash;17 pp). All inter-model deltas fall within sampling noise; treat these as non-collapse checks rather than statistically significant superiority claims.</sub>
</p>

<p align="center">
  <img src="assets/chart2_speed_rtx5080.png" alt="RTX 5080 16GB Throughput at 32K Context" width="100%"/><br/>
  <sub><b>Figure 2:</b> Single-stream decode throughput measured on an <b>NVIDIA RTX 5080 (16 GB, Windows 11)</b> (<code>llama.cpp</code> build 12776, CUDA 13, <code>-c 32768 -fa on --cache-type-k q8_0 --cache-type-v q8_0</code>). Note that the <code>9.20 GiB + DFlash</code> rows were also benchmarked on the RTX 5080 16 GB (using <code>13.3&ndash;13.8 GiB</code> total VRAM) and do not fit on 12 GB GPUs.</sub>
</p>

<hr/>

<h2>Bounded-Slice Sanity-Check Benchmarks (With 95% Wilson CIs)</h2>

<blockquote>
  <b>Important Statistical Caveat &amp; Confounding Factors &mdash; Please Read Before Interpreting This Table:</b>
  <ol>
    <li><b>Small-sample variance (~&plusmn;10&ndash;17 pp 95% CI):</b> These runs cover fixed slices (<code>30</code> GPQA Diamond questions, <code>40</code> HumanEval+ tasks, <code>40</code> IFBench prompts, <code>seed=42</code>). A difference of 1&ndash;2 items shifts accuracy by <code>2.5&ndash;6.7 pp</code>. Consequently, <b>every between-model accuracy difference below is well inside the 95% confidence interval</b>.</li>
    <li><b>Why 3.57 bpw scores numerically above <code>UD-IQ4_XS</code> (~4.25 bpw) here:</b> That small numerical gap (e.g., <code>19/30</code> vs <code>17/30</code> on GPQA; <code>35/40</code> vs <code>34/40</code> on HumanEval+) is expected small-slice noise plus adapter differences, <b>not</b> evidence that 3.57 bpw has lower quantization error than 4.25 bpw. True quantization fidelity requires KL-divergence (<code>llama-perplexity --kl-divergence</code>) against BF16 (planned next; script ready).</li>
    <li><b>Confounded variables across columns:</b> Comparing <code>Orig UD-IQ4_XS</code> against <code>RCO-v3</code> changes three variables at once: (a) quantization method/bpw, (b) <code>super-adapter</code> (runtime <code>--lora</code> vs BF16 merge), and (c) our 48-layer <code>GDN-LoRA</code>. Controlled evidence isolating <code>GDN-LoRA</code> is provided separately below (BF16 before/after and same-quant <code>gdn_scale</code> ablation); a matched-quant DP ablation row (<code>Base</code> &rarr; <code>+super</code> &rarr; <code>+super+GDN-LoRA</code>) is planned next.</li>
    <li><b>Visible No-Think IFBench regression vs. unadapted base:</b> In No-Think mode, <code>Orig UD-IQ4_XS</code> scored <b><code>52.5% / 57.5%</code></b> (<code>21/40</code> strict, <code>23/40</code> loose) vs. <b><code>47.5% / 55.0%</code></b> (<code>19/40</code> / <code>22/40</code>) for <code>RCO-v3 16GB</code> and <b><code>50.0% / 52.5%</code></b> (<code>20/40</code> / <code>21/40</code>) for <code>RCO-v3 12GB</code>. Note that <code>Orig + --lora super-adapter</code> also scored <code>47.5% / 52.5%</code>. While <code>&minus;2</code> prompts is within 40-prompt noise, we flag it explicitly rather than hiding it.</li>
  </ol>
</blockquote>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Benchmark / Metric</th>
      <th align="center">Mode</th>
      <th align="center">Orig <code>UD-IQ4_XS</code><br/><sub>13.37 GiB (~4.25 bpw)</sub></th>
      <th align="center">Orig + <code>--lora</code><br/><sub>14.26 GiB</sub></th>
      <th align="center">Prev <code>RCO-v2</code><br/><sub>12.94 GiB (4.13 bpw)</sub></th>
      <th align="center"><b>RCO-v3 12GB</b><br/><sub><b>9.20 GiB (2.94 bpw)</b></sub></th>
      <th align="center"><b>RCO-v3 16GB</b><br/><sub><b>11.20 GiB (3.57 bpw)</b></sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>GPQA Diamond</b> <sub>(30/198 q., 95% CI &plusmn;16.5 pp)</sub></td>
      <td align="center">Think ON</td>
      <td align="center">56.7% <sub>(17/30)</sub><br/><sub>CI [39.2, 72.6]</sub></td>
      <td align="center">56.7% <sub>(17/30)</sub><br/><sub>CI [39.2, 72.6]</sub></td>
      <td align="center">63.3% <sub>(19/30)</sub><br/><sub>CI [45.5, 78.1]</sub></td>
      <td align="center">63.3% <sub>(19/30)</sub><br/><sub>CI [45.5, 78.1]</sub></td>
      <td align="center">63.3% <sub>(19/30)</sub><br/><sub>CI [45.5, 78.1]</sub></td>
    </tr>
    <tr>
      <td><b>HumanEval+</b> <sub>(40/164 tasks, 95% CI &plusmn;11 pp)</sub></td>
      <td align="center">Think ON</td>
      <td align="center">85.0% <sub>(34/40)</sub><br/><sub>CI [70.9, 92.9]</sub></td>
      <td align="center">82.5% <sub>(33/40)</sub><br/><sub>CI [68.1, 91.3]</sub></td>
      <td align="center">85.0% <sub>(34/40)</sub><br/><sub>CI [70.9, 92.9]</sub></td>
      <td align="center">80.0% <sub>(32/40)</sub><br/><sub>CI [65.2, 89.5]</sub></td>
      <td align="center">87.5% <sub>(35/40)</sub><br/><sub>CI [73.9, 94.5]</sub></td>
    </tr>
    <tr>
      <td><b>IFBench</b> <sub>(40p, 16K cap, T=0.6, strict / loose)</sub></td>
      <td align="center">Think ON</td>
      <td align="center">&mdash;</td>
      <td align="center">&mdash;</td>
      <td align="center">65.0% <sub>(26/40, 4K cap)</sub></td>
      <td align="center">70.0% / 72.5% <sub>(28/40)</sub><br/><sub>77.5% finished (90.3% cond.)</sub></td>
      <td align="center">77.5% / 77.5% <sub>(31/40)</sub><br/><sub>90.0% finished (86.1% cond.)</sub></td>
    </tr>
    <tr>
      <td><b>IFBench</b> <sub>(40p, strict / loose, 95% CI &plusmn;14.8 pp)</sub></td>
      <td align="center">No-Think</td>
      <td align="center"><b>52.5% / 57.5%</b><br/><sub>(21/40 &middot; 23/40)</sub></td>
      <td align="center">47.5% / 52.5%<br/><sub>(19/40 &middot; 21/40)</sub></td>
      <td align="center">37.5% / 45.0%<br/><sub>(15/40 &middot; 18/40)</sub></td>
      <td align="center">50.0% / 52.5%<br/><sub>(20/40 &middot; 21/40)</sub></td>
      <td align="center">47.5% / 55.0%<br/><sub>(19/40 &middot; 22/40)</sub></td>
    </tr>
    <tr>
      <td><b>Multi-Needle NIAH @ 16K</b> <sub>(6 trials)</sub></td>
      <td align="center">No-Think</td>
      <td align="center">100.0% <sub>(6/6)</sub></td>
      <td align="center">100.0% <sub>(6/6)</sub></td>
      <td align="center">100.0% <sub>(6/6)</sub></td>
      <td align="center">100.0% <sub>(6/6)</sub></td>
      <td align="center">100.0% <sub>(6/6)</sub></td>
    </tr>
    <tr>
      <td><b>Plain Decode</b> <sub>(32K ctx, RTX 5080 16GB)</sub></td>
      <td align="center">Serving</td>
      <td align="center">&mdash;</td>
      <td align="center">&mdash;</td>
      <td align="center">52.1 tok/s <sub>(8K)</sub></td>
      <td align="center"><b>61.8 tok/s</b></td>
      <td align="center"><b>58.2 tok/s</b></td>
    </tr>
    <tr>
      <td><b>DFlash Q4_0</b> <sub>(32K ctx, RTX 5080 <b>16GB</b>)</sub></td>
      <td align="center">Speculative</td>
      <td align="center">&mdash;</td>
      <td align="center">&mdash;</td>
      <td align="center">~160 <sub>(tight VRAM)</sub></td>
      <td align="center">157.5 code / 117.7 avg<br/><sub>(13.3&ndash;13.8 GiB; 16GB GPU)</sub></td>
      <td align="center"><b>217.4</b> code / <b>155.6</b> avg<br/><sub>(15.0&ndash;15.2 GiB; 16GB GPU)</sub></td>
    </tr>
    <tr>
      <td><b>Total Model + Adapter Size</b></td>
      <td align="center">Disk / VRAM</td>
      <td align="center">13.37 GiB</td>
      <td align="center">14.26 GiB</td>
      <td align="center">12.94 GiB</td>
      <td align="center"><b>9.20 GiB</b></td>
      <td align="center"><b>11.20 GiB</b></td>
    </tr>
  </tbody>
</table>

<p>
  <sub><b>Note on IFBench Think ON completion rates:</b> "finished" = fraction of prompts that terminated before the 16K generation cap (<code>36/40 = 90.0%</code> for 16 GB; <code>31/40 = 77.5%</code> for 12 GB). "cond." = strict accuracy among non-truncated outputs (<code>31/36 = 86.1%</code> for 16 GB; <code>28/31 = 90.3%</code> for 12 GB). Note that the base <code>Orig UD-IQ4_XS</code> and <code>Orig + --lora</code> rows were evaluated in A100 GPQA/HumanEval+/IFBench No-Think runs and did not include the 16K-cap Think ON IFBench sweep.</sub>
</p>

<hr/>

<h2>Architecture &amp; Quantization Engineering Deep Dive</h2>

<h3>1. 100% Sequence-Mixer Coverage via Orthogonal 48-Layer GDN LoRA</h3>
<p>
  <code>Qwen/Qwen3.8-27B</code> uses a 64-layer <code>3:1</code> hybrid layout: <b>48 Gated DeltaNet (GDN) layers</b> + <b>16 Full-Attention layers</b>.
  Auditing <code>harness-hub/Qwen3.8-27B-super-adapter</code> showed it adapts only the 16 full-attention mixers and FFNs (256 modules), leaving all 48 GDN sequence mixers untouched.
  We merged <code>super-adapter</code> in native <code>BF16</code> and trained a strictly disjoint <code>rank=32, alpha=64</code> LoRA (80 steps, grad accum 8, A100-80GB) on all <b>240 GDN modules</b> (<code>in_proj_qkv/z/a/b</code>, <code>out_proj</code>), achieving <b>496 / 496 (100%) weight-matrix coverage</b> before quantization:
</p>

<p align="center">
  <img src="assets/chart3_gdn_coverage_bf16.png" alt="GDN Sequence Mixer Coverage and BF16 Quality Gate" width="100%"/><br/>
  <sub><b>Figure 3:</b> Sequence mixer coverage across all 64 layers (top) and controlled BF16 before/after evaluation of the 48-layer orthogonal GDN-LoRA (bottom). See split &amp; synthetic-template notes below.</sub>
</p>

<details open>
  <summary><b>Controlled BF16 Before/After Evaluation &amp; Same-Quant GDN Scale Ablation</b></summary>
  <br/>
  <p>
    <b>Strict Train / Validation Split (No Overlap):</b> All FineWeb-Edu text was streamed from <code>HuggingFaceFW/fineweb-edu</code> (<code>sample-10BT</code>, documents &ge; 1,500 chars) in <code>stage_c2_gdn_lora.py</code>. The <b>first 600,000 characters</b> were reserved exclusively as <code>val_docs</code> (evaluated on <code>8 &times; 4,096 = 32,768</code> contiguous tokens, <b>strictly disjoint from training</b>); only subsequent documents (<code>10,000,000</code> chars) entered the training stream (<code>train_docs</code>).<br/>
    <b>Honest note on synthetic probes:</b> Multi-Needle NIAH and 20-step Python state-tracking use disjoint RNG seeds (<code>777+ctx</code>, <code>555</code>) and <code>val_docs</code> haystacks, but share the same synthetic prompt templates included in the 80-step training mix &mdash; so the NLL reductions below reflect in-distribution template adaptation (confirming GDN weights learned cleanly), not an out-of-distribution reasoning benchmark. Notably, exact-match on 20-step no-CoT state tracking remained <code>0/12</code> (<code>0%</code>) despite the NLL drop.
  </p>
  <table width="100%">
    <thead>
      <tr>
        <th align="left">Controlled BF16 Metric (A100-80GB, Same Base+Super)</th>
        <th align="center">Before GDN-LoRA</th>
        <th align="center"><b>+ Orthogonal GDN-LoRA</b></th>
        <th align="center">Delta</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>FineWeb-Edu Val PPL @ 4K</b> <sub>(32,768 held-out tokens, strictly disjoint)</sub></td>
        <td align="center">8.02 <sub>(loss 2.0823)</sub></td>
        <td align="center"><b>7.93</b> <sub>(loss 2.0707)</sub></td>
        <td align="center">&minus;0.09 PPL (~1.1%)</td>
      </tr>
      <tr>
        <td><b>Multi-Needle NIAH @ 4K Passkey NLL</b> <sub>(10 trials, in-dist template)</sub></td>
        <td align="center">0.0103 <sub>(10/10 exact)</sub></td>
        <td align="center"><b>0.0005</b> <sub>(10/10 exact)</sub></td>
        <td align="center">20.6&times; lower NLL</td>
      </tr>
      <tr>
        <td><b>Multi-Needle NIAH @ 16K Passkey NLL</b> <sub>(6 trials, in-dist template)</sub></td>
        <td align="center">0.0089 <sub>(6/6 exact)</sub></td>
        <td align="center"><b>0.0007</b> <sub>(6/6 exact)</sub></td>
        <td align="center">12.7&times; lower NLL</td>
      </tr>
      <tr>
        <td><b>20-Step Python State-Tracking NLL</b> <sub>(12 trials, in-dist template)</sub></td>
        <td align="center">1.5648 <sub>(0/12 exact)</sub></td>
        <td align="center"><b>0.7012</b> <sub>(0/12 exact)</sub></td>
        <td align="center">2.23&times; lower NLL</td>
      </tr>
    </tbody>
  </table>
  <br/>
  <p>
    <b>Same-Quant GDN-LoRA Subtraction Sweep (<code>RCO-v2</code> GGUF + negative <code>--lora-scaled</code>):</b> Isolating GDN-LoRA inside a single fixed quant (<code>allenai/IFBench</code>, 40 prompts &mdash; note &plusmn;14.5 pp 95% CI, so <code>15/40 &rarr; 17/40</code> is +2 prompts, directional only):
  </p>
  <table width="100%">
    <thead>
      <tr>
        <th align="left">Same-Quant GDN-LoRA Scale (<code>RCO-v2</code>, 40p)</th>
        <th align="center">No-Think Strict</th>
        <th align="center">Think ON (4K cap)</th>
        <th align="center">Avg Tokens (No-Think)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b><code>gdn_scale = 1.0</code> (Merged)</b></td>
        <td align="center">42.5% <sub>(17/40)</sub></td>
        <td align="center">65.0% <sub>(26/40)</sub></td>
        <td align="center">399.7</td>
      </tr>
      <tr>
        <td><code>gdn_scale = 0.5</code></td>
        <td align="center">40.0% <sub>(16/40)</sub></td>
        <td align="center">60.0% <sub>(24/40)</sub></td>
        <td align="center">442.1</td>
      </tr>
      <tr>
        <td><code>gdn_scale = 0.0</code> (GDN-LoRA subtracted)</td>
        <td align="center">37.5% <sub>(15/40)</sub></td>
        <td align="center">&mdash;</td>
        <td align="center">488.1</td>
      </tr>
    </tbody>
  </table>
</details>

<h3>2. Exact <code>FP32</code> GDN Recurrence Gates + DP-Optimal Bit Allocation (Zero 1-Bit Tensors)</h3>
<p>
  Both editions pin all <b>96 GDN forget/step gate weights</b> (<code>ssm_alpha.weight</code>, <code>ssm_beta.weight</code>) to exact <b><code>F32</code></b> (only <code>90 MiB</code> total &mdash; avoiding quantization distortion in recurrent decay dynamics), keep <code>output.weight</code> at <code>Q6_K</code>, and solve the importance-weighted bit-allocation knapsack via <code>llama-quantize --target-size</code> calibrated on <code>1,251</code> chunks (<code>imatrix_unsloth.gguf</code>) with <b>zero 1-bit tensors</b>:
</p>

<p align="center">
  <img src="assets/chart4_rco_pareto.png" alt="RCO-v3 DP Precision Mix and Real VRAM Budget Breakdown" width="100%"/><br/>
  <sub><b>Figure 4:</b> Exact 498-matrix precision breakdown for the 16 GB (11.20 GiB) and 12 GB (9.20 GiB) editions (top) and component-level VRAM budget at 16K &amp; 32K context compared against 12 GB and 16 GB VRAM ceilings including typical Windows desktop overhead (bottom).</sub>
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
        <td align="center">229 / 2</td>
        <td align="center">1 / 0</td>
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
      <td><b>Flagship 16 GB VRAM Edition</b> (26.9B params, 3.57 bpw) &mdash; fits 16 GB GPU with <code>32K</code> ctx + <code>DFlash Q4_0</code> (<code>15.0&ndash;15.2 GiB</code> total VRAM), or <code>64K</code> plain.</td>
    </tr>
    <tr>
      <td><b><code>Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf</code></b></td>
      <td align="center"><b>9.20 GiB</b></td>
      <td><b>Compact 12 GB VRAM Edition</b> (26.9B params, 2.94 bpw) &mdash; fits 12 GB GPUs at <code>16K</code> ctx plain (or <code>32K</code> on headless Linux / with <code>-ot token_embd.weight=CPU</code> on Windows).</td>
    </tr>
    <tr>
      <td><code>lora/Qwen3.8-27B-GDN-delta-lora-F16.gguf</code></td>
      <td align="center">141.31 MiB</td>
      <td>Standalone <code>F16</code> GGUF LoRA targeting <i>only</i> the 48 GDN layers (74.1M LoRA params; kept in <code>lora/</code> so HF Hub parameter metadata reports the 26.9B base model instead of the LoRA).</td>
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

<h3>1. 16 GB GPU Setup: <code>llama-server</code> + <code>DFlash Q4_0</code> (32K Context, ~15.0&ndash;15.2 GiB Total VRAM)</h3>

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

<h3>2. 12 GB GPU Setup (Plain Mode &mdash; Recommended 16K on Windows, or 32K with CPU Embeddings)</h3>

```bash
# Safe 12 GB Windows preset (16K context, ~10.8 GiB process VRAM)
llama-server \
  -m Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf \
  -ngl 99 -c 16384 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --port 8080 --alias qwen3.8-27b-gdn-super-12gb

# 12 GB Windows 32K preset (keeps 682 MiB token_embd on CPU for desktop headroom)
llama-server \
  -m Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf \
  -ngl 99 -ot "token_embd.weight=CPU" -c 32768 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --port 8080 --alias qwen3.8-27b-gdn-super-12gb-32k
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
# Recommended on 16 GB GPUs (on 12 GB GPUs, drop context to 8K-16K and add -ot "token_embd.weight=CPU")
hf download ggml-org/Qwen3.8-27B-GGUF mmproj-Qwen3.8-27B-BF16.gguf --local-dir .
llama-server -m Qwen3.8-27B-GDN-Super-RCOv3-DP-11.2GiB-3.57bpw.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf -ngl 99 -c 32768 -fa on
```

<hr/>

<h2>Limitations &amp; Planned Verification</h2>

<ul>
  <li><b>Bounded Benchmark Slices &amp; Confounded Baselines:</b> Current task benchmarks use small slices (<code>30</code> GPQA Diamond, <code>40</code> HumanEval+, <code>40</code> IFBench, <code>seed=42</code>) with ~&plusmn;10&ndash;17 pp 95% Wilson CIs, and compare across different quants and adapters simultaneously. Treat current task numbers as smoke tests confirming intact reasoning/coding/instruction-following rather than statistically proven gains over <code>UD-IQ4_XS</code>.</li>
  <li><b>Hardware Context for Throughput:</b> All speed numbers (including the <code>9.20 GiB</code> DFlash rows at <code>13.3&ndash;13.8 GiB</code> VRAM) were recorded on an <b>NVIDIA RTX 5080 (16 GB, Windows 11)</b> with <code>llama.cpp</code> build 12776 (CUDA 13). On 12 GB GPUs (e.g. RTX 3060 12GB / 4070 / 5070), use plain mode without DFlash; throughput scales roughly with memory bandwidth.</li>
  <li><b>Why No 8 GB Build Is Included:</b> We also built and tested <code>6.40 GiB</code> and <code>7.05 GiB</code> (zero 1-bit) PTQ candidates; below ~2.5 bpw without QAT, <code>HumanEval+</code> dropped to <code>57.5%</code> (23/40) and deep-thinking <code>GPQA</code> degraded sharply.</li>
  <li><b>Planned Verification Updates (Next GPU Window):</b>
    <ol>
      <li><b>KL-Divergence vs. BF16</b> (<code>llama-perplexity --kl-divergence</code>: mean KLD, max KLD, top-1 agreement) on both <code>RCO-v3</code> editions and <code>UD-IQ4_XS</code>.</li>
      <li><b>Full Benchmark Sweeps:</b> complete GPQA Diamond (<code>198</code> questions) and EvalPlus HumanEval+ (<code>164</code> tasks) with exact <code>k/N</code> and 95% CIs.</li>
      <li><b>Matched-Quant DP Ablation:</b> <code>Base</code> &rarr; <code>Base + super-adapter</code> &rarr; <code>Base + super-adapter + GDN-LoRA</code> quantized with the identical <code>11.20 GiB</code> DP recipe to isolate each component cleanly.</li>
    </ol>
  </li>
</ul>

<hr/>

<h2>Credits &amp; License</h2>

<ul>
  <li><b>Base Model:</b> <a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen/Qwen3.8-27B</a> &mdash; Apache 2.0</li>
  <li><b>Merged Agent Adapter:</b> <a href="https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter">harness-hub/Qwen3.8-27B-super-adapter</a> &mdash; Apache 2.0</li>
  <li><b>RCO Concept Inspiration:</b> <a href="https://github.com/IST-DASLab/RCO">ISTA-DASLab/RCO</a> (Riemannian Constrained Optimization / GSQ-RCO mixed-precision sensitivity allocation)</li>
  <li><b>Calibration Matrix &amp; Quantization:</b> <a href="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF">unsloth/Qwen3.8-27B-GGUF</a> (<code>imatrix_unsloth.gguf</code>) &amp; <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a></li>
  <li><b>License:</b> Apache 2.0</li>
</ul>
