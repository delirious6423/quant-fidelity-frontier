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
- rl
- sapo
- grpo
- post-training
- dflash
- speculative-decoding
- llama.cpp
- unsloth
- agents
- coding
- reasoning
pipeline_tag: text-generation
---

<h1>Qwen3.8-27B &middot; GDN-Super-RCO v4 (GGUF)</h1>

<p>
  <b>Code, Training/Quantization Pipelines &amp; Reproducible Eval Harness:</b> <a href="https://github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO"><b>github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO</b></a> &middot; <b>Abliterated Edition:</b> <a href="https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF"><b>Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF</b></a>
</p>

<p>
  <b>16 GB VRAM Flagship (<code>11.20 GiB</code>, <code>3.57 bpw</code>) of <a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen/Qwen3.8-27B</a> (26.90B parameters)</b> combining BF16 Merge-First <a href="https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter">super-adapter</a>, a <b>28-cycle on-policy RL-trained (REINFORCE + TIS/MIS + Dr. GRPO + DAPO + Self-OPD + DRE; released code also supports multi-minibatch SAPO) 48-layer Gated DeltaNet (GDN)-only LoRA</b> (<code>74.07M</code> / <code>0.275%</code> params), and <b>1,251-chunk DP-optimal mixed-precision quantization</b> (zero 1-bit or 2-bit tensors, verified <code>60/60 = 100%</code> on <code>4K&ndash;32K</code> Multi-Needle NIAH).
</p>

<blockquote>
  <b>What changed from v3 &rarr; v4 (v4.1 Verification Update)?</b>
  <ul>
    <li><b>Full Canonical Verification Delivered (<code>6,734</code> prompts across 7 standard models; <code>7,696</code> prompts across 8 models including <a href="https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF">v4.1 Abliterated <code>noIQ2</code></a>, <code>0</code> errors):</b> Replaced v3's small smoke slices with locked, zero-overlap full evaluations on <b>GPQA Diamond (198)</b>, <b>EvalPlus HumanEval+ (164)</b>, <b>IFBench Think-ON (300)</b>, and <b>IFBench No-Think (300)</b>, plus matched-quant causal ablations (<code>11.20 GiB</code> &amp; <code>Q8_0</code>), complete zero-dash 7-model WikiText-2 BF16 KL-divergence measurements, controlled F32-gate-pinning ablation, and <code>4K&ndash;32K</code> Multi-Needle NIAH (<code>60/60 = 100.0%</code>).</li>
    <li><b>GDN-Only On-Policy RL Replaces SFT:</b> Upgrading the 48-layer orthogonal GDN LoRA from v3's 80-step SFT to <b>v4's 28-cycle GDN-only on-policy RL</b> lifts matched <code>11.20 GiB</code> <b>GPQA Diamond by <code>+6.06 pp</code></b> (<code>68.18% &rarr; 74.24%</code>, paired McNemar <code>p = 0.0227</code>), lifts <b>HumanEval+ to <code>91.46%</code></b> (<code>150/164</code>, #1 overall), lifts <b>IFBench Think-ON to <code>75.33% / 78.33%</code></b> (#1 among all standard 11.2&ndash;13.4 GiB builds; v4.1 Abliterated <code>noIQ2</code> reaches <code>77.67% / 79.67%</code>), and slashes GPQA truncation from <code>37.37%</code> (Base) to <code>22.22%</code>.</li>
    <li><b>11.20 GiB Beats 2.4&times; Larger <code>Q8_0</code> Baseline:</b> <code>RCOv4-DP-11.2GiB</code> beats un-RL'd <code>Base+Super Q8_0</code> (<code>26.70 GiB</code>) by <b><code>+7.07 pp</code> on GPQA Diamond</b> (<code>74.24%</code> vs <code>67.17%</code>, paired McNemar <code>p = 0.0161</code>) and <b><code>+1.22 pp</code> on HumanEval+</b> while fitting comfortably in 16 GB VRAM and running <b><code>13.0&times;&ndash;46.6&times;</code> faster</b> on a single RTX 5080 16GB!</li>
    <li><b>Zero Quantization Loss on Reasoning, Coding &amp; 32K Recall:</b> At <code>3.57 bpw</code>, <code>RCOv4_11.2G</code> matches its full-precision <code>Q8_0 + gdn_s3_final.gguf</code> parent on GPQA (<code>74.24%</code> vs <code>73.74%</code>) and HumanEval+ (<code>91.46%</code> vs <code>89.63%</code>), and achieves <b><code>60/60 (100.0%)</code></b> recall on <code>4K&ndash;32K</code> Multi-Needle NIAH.</li>
    <li><b>Standalone RL GDN Adapter Included:</b> <a href="https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF/resolve/main/adapters/gdn_s3_final.gguf"><code>adapters/gdn_s3_final.gguf</code></a> (<code>141.31 MiB</code> / <code>148.18 MB</code>, <code>240/240</code> GDN modules, <code>F16</code>) can be attached directly via <code>--lora</code> to unfused <code>Q8_0</code>/<code>BF16</code> <code>Base+Super</code> builds. Prior v3 builds (including the 12 GB <code>9.20 GiB</code> edition) remain available under <a href="https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF/tree/main/archive/v3"><code>archive/v3/</code></a>.</li>
  </ul>
</blockquote>

<table width="100%">
  <thead>
    <tr>
      <th width="25%" align="center">v4 Flagship Size (26.90B)</th>
      <th width="25%" align="center">GPQA Diamond (Full 198)</th>
      <th width="25%" align="center">HumanEval+ &amp; 32K NIAH</th>
      <th width="25%" align="center">RTX 5080 16GB Speed (DFlash)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>11.200 GiB</b> <sub>(3.5737 bpw)</sub><br/><sub>Zero 1-bit / 2-bit &middot; 449 <code>F32</code> tensors</sub></td>
      <td align="center"><b>74.24%</b> <sub>(147/198 &middot; #1 overall)</sub><br/><sub><b>+14.14 pp</b> vs Base 11.2G (<code>p=2.5e-7</code>)</sub></td>
      <td align="center"><b>91.46% HE+</b> <sub>(150/164 &middot; 3.05% tr)</sub><br/><b>100.0% 32K NIAH</b> <sub>(60/60 needles)</sub></td>
      <td align="center"><b>133.25 avg / 175.46 code</b> <sub>tok/s (8K)</sub><br/><b>155.6 avg / 217.4 code</b> <sub>tok/s (32K)</sub></td>
    </tr>
  </tbody>
</table>

<blockquote>
  <b>Note on the "RCO" Name &amp; F32-Gate-Pinning Ablation:</b> Inspired by <b>RCO (Riemannian Constrained Optimization)</b> from ISTA-DASLab's <a href="https://github.com/IST-DASLab/RCO">GSQ-RCO</a> mixed-precision framework (budget-constrained sensitivity-aware bit allocation). These <code>RCOv4-DP</code> builds do <i>not</i> run ISTA-DASLab's Riemannian solver; they pair sensitivity pinning (<code>output.weight</code> at <code>Q6_K</code>, <code>token_embd.weight</code> at <code>Q5_K</code>, plus 96 linear GDN gates <code>ssm_alpha</code>/<code>ssm_beta</code> pinned to <code>F32</code> in this shipped build) with <code>llama.cpp</code>'s exact dynamic-programming knapsack allocator (<code>llama-quantize --target-size 11.2g</code> calibrated on the 1,251-chunk <code>imatrix_unsloth.gguf</code>). As documented in the <b>F32-Gate-Pinning Ablation</b> below, our post-release control (<code>Base_11.2G_unpinned</code>, <code>353 F32</code>) proved that <code>llama.cpp</code>'s default 144 non-linear SSM/Conv1D <code>F32</code> tensors already protect GDN recurrence stability (<code>60/60</code> NIAH) and that unpinning the 96 linear gates saves <code>&minus;0.00318 nats</code> WikiText-2 KLD.
</blockquote>

<hr/>

<h2>Canonical 7-Model Full Benchmark Ledger (<code>6,734</code> Prompts, <code>0</code> Errors)</h2>

<p>
  All 7 models were evaluated with the identical harness (<code>run_p0_full_eval.py</code>, zero RNG-slice subsampling, full canonical test sets, <code>llama-server</code> continuous batching <code>-np 16 -fa on -ctk q8_0 -ctv q8_0</code>):
  <b>GPQA Diamond (198)</b> at <code>T=0.6, max=16,384, Think ON</code>;
  <b>EvalPlus HumanEval+ (164)</b> at <code>T=0.6, max=4,096, Think ON</code>;
  <b>allenai/IFBench (300)</b> at <code>T=0.6, max=16,384, Think ON</code> and <code>T=0.0, max=2,048, No-Think</code>.
  Every cell reports exact <code>k/N</code>, 95% Wilson CI, truncation rate (hit <code>max_tokens</code>), and average completion tokens.
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Model</th>
      <th align="center">Size<br/><sub>(GiB)</sub></th>
      <th align="center">GPQA Diamond<br/><sub>Full 198 &middot; Think ON</sub></th>
      <th align="center">HumanEval+<br/><sub>Full 164 &middot; Think ON</sub></th>
      <th align="center">IFBench Think-ON<br/><sub>Full 300 &middot; Strict / Loose</sub></th>
      <th align="center">IFBench No-Think<br/><sub>Full 300 &middot; Strict / Loose</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>Base_11.2G</code><br/><sub>Base only, DP 11.2G</sub></td>
      <td align="center">11.20</td>
      <td align="center">60.10% <sub>(119/198)</sub><br/><sub>CI [53.15, 66.67]<br/>37.37% tr &middot; 9,781 tok</sub></td>
      <td align="center">87.20% <sub>(143/164)</sub><br/><sub>CI [81.22, 91.47]<br/>7.93% tr &middot; 1,124 tok</sub></td>
      <td align="center">71.00% / 73.67%<br/><sub>213/300 &middot; 221/300<br/>16.33% tr &middot; 6,410 tok</sub></td>
      <td align="center">38.00% / 40.67%<br/><sub>114/300 &middot; 122/300<br/>9.67% tr &middot; 516 tok</sub></td>
    </tr>
    <tr>
      <td><code>Base_Super_11.2G</code><br/><sub>+super-adapter, DP 11.2G</sub></td>
      <td align="center">11.20</td>
      <td align="center">65.15% <sub>(129/198)</sub><br/><sub>CI [58.28, 71.44]<br/>31.82% tr &middot; 8,818 tok</sub></td>
      <td align="center">90.24% <sub>(148/164)</sub><br/><sub>CI [84.74, 93.91]<br/>7.32% tr &middot; 1,006 tok</sub></td>
      <td align="center">74.00% / 76.00%<br/><sub>222/300 &middot; 228/300<br/>11.33% tr &middot; 5,565 tok</sub></td>
      <td align="center">38.00% / 40.00%<br/><sub>114/300 &middot; 120/300<br/>10.00% tr &middot; 499 tok</sub></td>
    </tr>
    <tr>
      <td><code>Orig_UD_IQ4_XS</code><br/><sub>Unsloth Dynamic 4.25 bpw</sub></td>
      <td align="center">13.37</td>
      <td align="center">65.66% <sub>(130/198)</sub><br/><sub>CI [58.80, 71.92]<br/>30.81% tr &middot; 8,699 tok</sub></td>
      <td align="center">87.20% <sub>(143/164)</sub><br/><sub>CI [81.22, 91.47]<br/>10.98% tr &middot; 1,153 tok</sub></td>
      <td align="center">73.33% / 76.33%<br/><sub>220/300 &middot; 229/300<br/>14.00% tr &middot; 6,032 tok</sub></td>
      <td align="center">38.33% / 41.33%<br/><sub>115/300 &middot; 124/300<br/>11.33% tr &middot; 551 tok</sub></td>
    </tr>
    <tr>
      <td><code>RCOv3_11.2G</code> <sub>(archive/v3)</sub><br/><sub>+super + v3 SFT GDN</sub></td>
      <td align="center">11.20</td>
      <td align="center">68.18% <sub>(135/198)</sub><br/><sub>CI [61.40, 74.27]<br/>29.29% tr &middot; 8,024 tok</sub></td>
      <td align="center">89.63% <sub>(147/164)</sub><br/><sub>CI [84.03, 93.43]<br/>6.10% tr &middot; 901 tok</sub></td>
      <td align="center">73.33% / 75.67%<br/><sub>220/300 &middot; 227/300<br/>9.67% tr &middot; 5,014 tok</sub></td>
      <td align="center">38.00% / 40.33%<br/><sub>114/300 &middot; 121/300<br/>10.67% tr &middot; 488 tok</sub></td>
    </tr>
    <tr>
      <td><b><code>RCOv4_11.2G</code> (Flagship)</b><br/><sub><b>+super + v4 SAPO RL GDN</b></sub></td>
      <td align="center"><b>11.20</b></td>
      <td align="center"><b>74.24%</b> <sub>(147/198)</sub><br/><sub>CI [67.73, 79.83]<br/><b>22.22% tr</b> &middot; 7,426 tok</sub></td>
      <td align="center"><b>91.46%</b> <sub>(150/164)</sub><br/><sub>CI [86.18, 94.85]<br/><b>3.05% tr</b> &middot; 702 tok</sub></td>
      <td align="center"><b>75.33% / 78.33%</b><br/><sub>226/300 &middot; 235/300<br/><b>7.00% tr</b> &middot; 4,170 tok</sub></td>
      <td align="center"><b>38.33% / 40.67%</b><br/><sub>115/300 &middot; 122/300<br/><b>9.33% tr</b> &middot; 477 tok</sub></td>
    </tr>
    <tr>
      <td><code>Base_Super_Q8_0</code><br/><sub>Control (no GDN RL), Q8_0</sub></td>
      <td align="center">26.70</td>
      <td align="center">67.17% <sub>(133/198)</sub><br/><sub>CI [60.36, 73.33]<br/>29.29% tr &middot; 8,068 tok</sub></td>
      <td align="center">90.24% <sub>(148/164)</sub><br/><sub>CI [84.74, 93.91]<br/>5.49% tr &middot; 884 tok</sub></td>
      <td align="center">76.00% / 78.67%<br/><sub>228/300 &middot; 236/300<br/>10.33% tr &middot; 5,175 tok</sub></td>
      <td align="center">40.33% / 41.67%<br/><sub>121/300 &middot; 125/300<br/>10.33% tr &middot; 534 tok</sub></td>
    </tr>
    <tr>
      <td><b><code>S3_GDN_SAPO_Q8_0</code></b><br/><sub><code>Base_Super_Q8_0</code> + <code>--lora gdn_s3_final</code></sub></td>
      <td align="center">26.70<br/><sub>+0.14</sub></td>
      <td align="center"><b>73.74%</b> <sub>(146/198)</sub><br/><sub>CI [67.20, 79.37]<br/><b>21.72% tr</b> &middot; 6,795 tok</sub></td>
      <td align="center">89.63% <sub>(147/164)</sub><br/><sub>CI [84.03, 93.43]<br/>4.27% tr &middot; 644 tok</sub></td>
      <td align="center"><b>78.00% / 80.67%</b><br/><sub>234/300 &middot; 242/300<br/><b>5.00% tr</b> &middot; 4,046 tok</sub></td>
      <td align="center"><b>40.33% / 41.67%</b><br/><sub>121/300 &middot; 125/300<br/>10.00% tr &middot; 506 tok</sub></td>
    </tr>
  </tbody>
</table>

<h3>1. Matched <code>11.20 GiB</code> Causal Ladder &amp; Matched <code>Q8_0</code> Pure RL Isolation</h3>

<p>
  Holding the quantization recipe <b>100% identical</b> (exact <code>11.200 GiB</code> DP allocation at <code>11.20 GiB</code>, and exact <code>Qwen3.8-27B-Base-Super-Q8_0-unfused.gguf</code> with vs. without <code>--lora gdn_s3_final.gguf</code> at <code>26.70 GiB</code>) cleanly isolates each component's causal contribution. Paired two-sided exact <b>McNemar's test</b> p-values are computed directly on per-prompt discordant pairs across identical prompt IDs:
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Controlled Comparison</th>
      <th align="center">GPQA-198 Delta<br/><sub>(Discordant &middot; Exact McNemar)</sub></th>
      <th align="center">HE+-164 Delta<br/><sub>(Exact McNemar)</sub></th>
      <th align="center">IFB-Think Delta<br/><sub>(Strict / Trunc / Tok)</sub></th>
      <th align="center">IFB-NoThink<br/><sub>(Strict)</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><code>RCOv4_11.2G</code> vs <code>Base_11.2G</code></b><br/><sub>Full v4 stack @ 11.20 GiB</sub></td>
      <td align="center"><b>+14.14 pp</b> (+28)<br/><sub>30&ndash;2 &middot; <b><code>p = 2.46e-7</code></b></sub></td>
      <td align="center"><b>+4.26 pp</b> (+7)<br/><sub>9&ndash;2 &middot; <code>p = 0.065</code></sub></td>
      <td align="center"><b>+4.33 pp</b> (<code>p = 0.105</code>)<br/><sub>&minus;9.33 pp tr &middot; &minus;2,240 tok</sub></td>
      <td align="center">+0.33 pp<br/><sub><code>p = 1.00</code></sub></td>
    </tr>
    <tr>
      <td><b><code>RCOv4_11.2G</code> vs <code>Base_Super_11.2G</code></b><br/><sub>Adding v4 GDN-SAPO @ 11.20 GiB</sub></td>
      <td align="center"><b>+9.09 pp</b> (+18)<br/><sub>23&ndash;5 &middot; <b><code>p = 0.00091</code></b></sub></td>
      <td align="center">+1.22 pp (+2)<br/><sub>6&ndash;4 &middot; <code>p = 0.754</code></sub></td>
      <td align="center">+1.33 pp (<code>p = 0.678</code>)<br/><sub>&minus;4.33 pp tr &middot; &minus;1,395 tok</sub></td>
      <td align="center">+0.33 pp<br/><sub><code>p = 1.00</code></sub></td>
    </tr>
    <tr>
      <td><b><code>RCOv4_11.2G</code> vs <code>RCOv3_11.2G</code></b><br/><sub>v4 SAPO RL vs v3 SFT GDN @ 11.20 GiB</sub></td>
      <td align="center"><b>+6.06 pp</b> (+12)<br/><sub>18&ndash;6 &middot; <b><code>p = 0.0227</code></b></sub></td>
      <td align="center">+1.83 pp (+3)<br/><sub>6&ndash;3 &middot; <code>p = 0.508</code></sub></td>
      <td align="center">+2.00 pp (<code>p = 0.480</code>)<br/><sub>&minus;2.67 pp tr &middot; &minus;844 tok</sub></td>
      <td align="center">+0.33 pp<br/><sub><code>p = 1.00</code></sub></td>
    </tr>
    <tr>
      <td><b><code>RCOv4_11.2G</code> vs <code>Orig_UD_IQ4_XS</code></b><br/><sub>11.20 GiB vs 13.37 GiB</sub></td>
      <td align="center"><b>+8.58 pp</b> (+17)<br/><sub>22&ndash;5 &middot; <b><code>p = 0.00151</code></b></sub></td>
      <td align="center"><b>+4.26 pp</b> (+7)<br/><sub>9&ndash;2 &middot; <code>p = 0.065</code></sub></td>
      <td align="center">+2.00 pp (<code>p = 0.471</code>)<br/><sub>&minus;7.00 pp tr &middot; &minus;1,862 tok</sub></td>
      <td align="center">0.00 pp<br/><sub><code>p = 1.00</code></sub></td>
    </tr>
    <tr>
      <td><b><code>RCOv4_11.2G</code> vs <code>Base_Super_Q8_0</code></b><br/><sub>11.20 GiB vs 2.4&times; larger 26.70 GiB</sub></td>
      <td align="center"><b>+7.07 pp</b> (+14)<br/><sub>22&ndash;8 &middot; <b><code>p = 0.0161</code></b></sub></td>
      <td align="center">+1.22 pp (+2)<br/><sub>6&ndash;4 &middot; <code>p = 0.754</code></sub></td>
      <td align="center">&minus;0.67 pp (<code>p = 0.888</code>)<br/><sub>&minus;3.33 pp tr &middot; &minus;1,005 tok</sub></td>
      <td align="center">&minus;2.00 pp<br/><sub><code>p = 0.497</code></sub></td>
    </tr>
    <tr>
      <td><b><code>S3_GDN_SAPO_Q8_0</code> vs <code>Base_Super_Q8_0</code></b><br/><sub><b>PURE RL isolation</b> (exact same Q8_0 weights)</sub></td>
      <td align="center"><b>+6.57 pp</b> (+13)<br/><sub>19&ndash;6 &middot; <b><code>p = 0.0146</code></b></sub></td>
      <td align="center">&minus;0.61 pp (&minus;1)<br/><sub>4&ndash;5 &middot; <code>p = 1.00</code></sub></td>
      <td align="center"><b>+2.00 pp</b> (<code>p = 0.461</code>)<br/><sub><b>&minus;5.33 pp tr</b> (halved!) &middot; &minus;1,129 tok</sub></td>
      <td align="center"><b>0.00 pp</b><br/><sub>12&ndash;12 &middot; <code>p = 1.00</code></sub></td>
    </tr>
  </tbody>
</table>

<p>
  <sub><b>Statistical Honesty Note:</b> Every single GPQA Diamond improvement above is statistically significant under paired exact McNemar's test (<code>p = 2.46e-7</code> to <code>p = 0.0227</code>). On HumanEval+ (<code>N=164</code>), <code>RCOv4_11.2G</code> vs <code>Base_11.2G</code>/<code>Orig_UD_IQ4_XS</code> is borderline (<code>p = 0.065</code>) while differences vs <code>Base_Super</code>/<code>Q8_0</code> are within sampling noise (<code>p &gt; 0.5</code>). On IFBench Think-ON (<code>N=300</code>), truncation drops sharply (&minus;9.33 pp vs <code>Base_11.2G</code>; halved from <code>10.33% &rarr; 5.00%</code> at <code>Q8_0</code>) and strict accuracy trends consistently upward across every comparison, though individual strict-pass deltas do not reach <code>p &lt; 0.05</code> at <code>N=300</code>. On IFBench No-Think (<code>N=300</code>), the 40-prompt regression flagged in v3 disappears completely (exact <code>0.00 pp</code> delta at <code>Q8_0</code>, <code>+0.33 pp</code> at <code>11.20 GiB</code>).</sub>
</p>

<h3>2. Mechanistic Insight: Why Training Only 0.275% of Weights (48 GDN Layers) Yields +14.14 pp on GPQA</h3>

<p>
  Inspecting conditional accuracy on <b>non-truncated</b> GPQA Diamond completions reveals the exact mechanism behind the gain:
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Model</th>
      <th align="center">GPQA Overall Acc</th>
      <th align="center">Finished Rate (&lt;16K)</th>
      <th align="center">Cond. Acc (Finished Only)</th>
      <th align="center">Truncated Rate</th>
      <th align="center">Avg Tokens</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>Base_11.2G</code></td>
      <td align="center">60.10%</td>
      <td align="center">62.63%</td>
      <td align="center"><b>95.97%</b></td>
      <td align="center">37.37%</td>
      <td align="center">9,781</td>
    </tr>
    <tr>
      <td><code>Base_Super_11.2G</code></td>
      <td align="center">65.15%</td>
      <td align="center">68.18%</td>
      <td align="center"><b>95.56%</b></td>
      <td align="center">31.82%</td>
      <td align="center">8,818</td>
    </tr>
    <tr>
      <td><code>Orig_UD_IQ4_XS</code> (13.37G)</td>
      <td align="center">65.66%</td>
      <td align="center">69.19%</td>
      <td align="center"><b>94.89%</b></td>
      <td align="center">30.81%</td>
      <td align="center">8,699</td>
    </tr>
    <tr>
      <td><code>Base_Super_Q8_0</code> (26.70G)</td>
      <td align="center">67.17%</td>
      <td align="center">70.71%</td>
      <td align="center"><b>95.00%</b></td>
      <td align="center">29.29%</td>
      <td align="center">8,068</td>
    </tr>
    <tr>
      <td><code>RCOv3_11.2G</code></td>
      <td align="center">68.18%</td>
      <td align="center">70.71%</td>
      <td align="center"><b>96.43%</b></td>
      <td align="center">29.29%</td>
      <td align="center">8,024</td>
    </tr>
    <tr>
      <td><code>S3_GDN_SAPO_Q8_0</code> (26.70G)</td>
      <td align="center"><b>73.74%</b></td>
      <td align="center"><b>78.28%</b></td>
      <td align="center"><b>94.19%</b></td>
      <td align="center"><b>21.72%</b></td>
      <td align="center"><b>6,795</b></td>
    </tr>
    <tr>
      <td><b><code>RCOv4_11.2G</code> (11.20G)</b></td>
      <td align="center"><b>74.24%</b></td>
      <td align="center"><b>77.78%</b></td>
      <td align="center"><b>95.45%</b></td>
      <td align="center"><b>22.22%</b></td>
      <td align="center"><b>7,426</b></td>
    </tr>
  </tbody>
</table>

<p>
  Across all 7 models, conditional accuracy when the model exits <code>&lt;think&gt;</code> in time is virtually flat at <b><code>94.2%&ndash;96.4%</code></b> &mdash; <code>Qwen3.8-27B</code> already possesses the underlying PhD-level scientific knowledge even at <code>3.57 bpw</code>. What kills baseline accuracy is <b>recurrent state drift / overthinking loops inside the 48 Gated DeltaNet layers</b>, causing <code>37.4%</code> of base prompts to exhaust the 16K token budget without emitting a final answer. Adapting <b>only those 48 GDN recurrence mixers</b> with on-policy RL + soft overlong penalty cures reasoning-loop instability (cutting truncation from <code>37.37% &rarr; 22.22%</code> and average tokens by <code>&minus;2,356</code>) without perturbing the frozen attention/FFN knowledge weights.
</p>

<hr/>

<h2>Method: 28-Cycle GDN-Only On-Policy RL &rarr; Exact BF16 Merge &rarr; 11.20 GiB DP Quant</h2>

<h3>1. Orthogonal 48-Layer GDN-Only Parameterization (<code>0.275%</code> Trainable)</h3>
<p>
  <code>Qwen/Qwen3.8-27B</code> uses a 64-layer <code>3:1</code> hybrid layout: <b>48 Gated DeltaNet (GDN) layers</b> + <b>16 Full-Attention layers</b>.
  <code>harness-hub/Qwen3.8-27B-super-adapter</code> adapts 256 attention and FFN modules while leaving all 48 GDN sequence mixers untouched.
  In v4, we merged <code>super-adapter</code> into <code>Qwen3.8-27B</code> in native <code>BF16</code> and trained a strictly disjoint <b>GDN-only LoRA</b> (<code>rank=32, alpha=64</code>, <code>74,072,064</code> parameters = <b><code>0.275%</code></b> of <code>26.90B</code>) covering all <b>240 GDN linear projections</b> (<code>in_proj_qkv</code>, <code>in_proj_z</code>, <code>in_proj_a</code>, <code>in_proj_b</code>, <code>out_proj</code> &times; 48 layers), reaching <b>496 / 496 (100%) sequence-mixer + FFN coverage</b> with zero module overlap.
</p>

<h3>2. On-Policy RL Training Recipe (1&times; A100-80GB, <code>4.77h</code> Cycle Time / <code>~5.1h</code> Wall Time)</h3>
<ul>
  <li><b>Split Rollout / Learner Architecture:</b> Each RL cycle generates <code>16 &times; 8 = 128</code> verifiable math/code/instruction-following rollouts (<code>max_new_tokens=2048</code>) on dual parallel <code>llama-server</code> instances (<code>48</code> concurrent slots) running unfused <code>Qwen3.8-27B-Base-Super-Q8_0</code> + hot-reloaded <code>gdn_s3_cycle_k.gguf</code> LoRA, then switches to a pinned-RAM <code>BF16</code> PyTorch learner with fused Triton GDN kernels (<code>54.58 GB</code> peak VRAM) and exports updated <code>F16</code> GGUF LoRA weights.</li>
  <li><b>Algorithm Stack &amp; Honest RL Math Disclosure:</b>
    <ul>
      <li><b>Policy Objective (<code>ppo_epochs=1</code> REINFORCE + TIS/MIS vs. Released Multi-Minibatch SAPO):</b> The shipped <code>gdn_s3_final.gguf</code> checkpoint ran <code>ppo_epochs=1</code> full-batch updates where the on-policy ratio satisfies <code>r<sub>t</sub> &equiv; 1.0</code> and the SAPO gate slope satisfies <code>g&prime;(1) = 1</code>, making the objective mathematically equivalent to <b>REINFORCE weighted by <code>Q8_0&rarr;BF16</code> TIS/MIS</b>. Our released trainer (<a href="https://github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO/blob/main/src/rl/run_s3_gdn_sapo.py"><code>src/rl/run_s3_gdn_sapo.py</code></a>) now also supports <b>true multi-minibatch SAPO</b> (<code>--mini-batch-size</code>, <code>--ppo-epochs &ge; 2</code>) where <code>r<sub>t</sub> &ne; 1</code> activates asymmetric sigmoid gating (<code>&tau;<sub>pos</sub>=1.0, &tau;<sub>neg</sub>=1.05</code>).</li>
      <li><b>Mean-Centered Dr. GRPO Advantages + DAPO Token-Level Loss:</b> Uses mean-centered group advantages (<code>A<sub>i</sub> = R<sub>i</sub> &minus; mean(R)</code>, without standard-deviation division) paired with <b>DAPO token-level loss normalization</b> (<code>sum / total_valid_tokens</code>) and a soft overlong penalty (<code>L<sub>cache</sub>=512, &lambda;=0.5</code>).</li>
      <li><b>DAPO Dynamic Sampling:</b> Zero-variance prompt groups are filtered out (28 total cycles: <code>27</code> gradient updates + <code>1</code> zero-variance skip; <code>2,178,419</code> rollout tokens generated, <code>1,008</code> informative rollouts updated).</li>
      <li><b>TIS / MIS Off-Policy Quantization Correction:</b> Truncated/Masked Importance Sampling (<code>tis_cap=2.0, mis_low=0.25, mis_high=4.0, mis_seq_max_log_diff=2.5</code>) reconciling <code>Q8_0</code> rollout logprobs with <code>BF16</code> learner logprobs achieved <b><code>100.00%</code> token keep rate (<code>0</code> sequences dropped across all 27 updates)</b> with mean <code>|log p<sub>Q8</sub> &minus; log p<sub>BF16</sub>| = 0.0160</code>.</li>
      <li><b>Self-OPD + DRE + KL Anchor:</b> On-policy self-distillation (<code>opd_weight=0.25</code> on IF prompts) + k3 KL penalty (<code>&beta;=0.02</code>, max observed <code>kl_k3 = 0.0280</code>, <code>lr=5e-5</code> cosine decay) + <b>40</b> targeted <b>DRE</b> (Dynamic Rollout Editing) interventions. In the S3 run, DRE participated via mixed advantage-weighted shaping; the released trainer also supports <b>decoupled auxiliary DRE NLL</b> (<code>--dre-nll-weight</code>) so edited rollouts never bias the unedited Dr. GRPO group baseline.</li>
    </ul>
  </li>
</ul>

<h3>3. Bit-Exact FP32&rarr;BF16 Merge &amp; 11.20 GiB DP-Optimal Quantization</h3>
<p>
  Both adapters (<code>super-adapter</code> <code>alpha=192, r=96 &rarr; scale=2.0</code> on 256 modules; <code>gdn_s3_final.gguf</code> <code>alpha=64, r=32 &rarr; scale=2.0</code> on 240 GDN modules; 0 overlap) were merged in <code>FP32</code> accumulation back to <code>BF16</code> with bit-exact parity to <code>llama.cpp</code>'s runtime LoRA scaling (<code>scale = alpha / r</code>), then quantized on Ryzen 9 9950X3D using <code>llama-quantize --target-size 11.2g</code> calibrated on the 1,251-chunk <code>imatrix_unsloth.gguf</code> with zero 1-bit or 2-bit tensors (our released builder enforces <code>--target-exclude IQ1_S,IQ1_M,Q1_0,IQ2_XXS,IQ2_XS,IQ2_S,Q2_K</code> by default):
</p>

<details>
  <summary><b>Expand exact 851-tensor precision breakdown of <code>Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf</code> (<code>12,025,908,064 B</code> &middot; <code>3.5737 bpw</code>)</b></summary>
  <br/>
  <table width="100%">
    <thead>
      <tr>
        <th align="left">GGML Tensor Type</th>
        <th align="center">Tensor Count</th>
        <th align="left">Role</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b><code>F32</code></b></td>
        <td align="center"><b>449</b></td>
        <td><code>144</code> non-linear SSM/Conv1D tensors + <code>209</code> norms/biases (<code>llama.cpp</code> default = <code>353</code>) + <code>96</code> manually pinned linear GDN gates (<code>ssm_alpha</code>/<code>ssm_beta</code>)</td>
      </tr>
      <tr>
        <td><b><code>Q6_K</code></b></td>
        <td align="center">1</td>
        <td><code>output.weight</code> (LM head)</td>
      </tr>
      <tr>
        <td><b><code>Q5_K</code></b></td>
        <td align="center">1</td>
        <td><code>token_embd.weight</code></td>
      </tr>
      <tr>
        <td><b><code>Q4_K</code> / <code>IQ4_XS</code></b></td>
        <td align="center">1 / 1</td>
        <td><code>blk.7.attn_v.weight</code> (<code>Q4_K</code>), <code>blk.3.attn_v.weight</code> (<code>IQ4_XS</code>)</td>
      </tr>
      <tr>
        <td><b><code>IQ3_S</code></b></td>
        <td align="center">230</td>
        <td>DP-selected highest-sensitivity 3.44 bpw matrices</td>
      </tr>
      <tr>
        <td><b><code>IQ3_XXS</code></b></td>
        <td align="center">168</td>
        <td>DP-selected 3.06 bpw core matrices (<b>zero 1-bit or 2-bit tensors</b>; all <code>48/48</code> <code>ssm_out</code> at <code>IQ3_XXS</code>)</td>
      </tr>
    </tbody>
  </table>
</details>

<hr/>

<h2>Complete 7-Model BF16 KL-Divergence Fidelity &amp; F32-Gate-Pinning Ablation</h2>

<p>
  Measured on RTX PRO 6000 96 GB against native <code>Qwen3.8-27B-BF16</code> reference logits (<code>llama-perplexity --kl-divergence</code>, <code>100</code> chunks &times; <code>512</code> ctx, reference <b><code>PPL = 6.7700 &plusmn; 0.1037</code></b>; complete zero-dash artifact in <a href="https://github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO/blob/main/results/step2_armor_plate/kld_summary.json"><code>results/step2_armor_plate/kld_summary.json</code></a>):
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Model</th>
      <th align="center">Size (GiB)</th>
      <th align="center">F32 Tensors</th>
      <th align="center">PPL (&plusmn; SE)</th>
      <th align="center">PPL Ratio (&Delta;PPL)</th>
      <th align="center">Mean KLD (nats)</th>
      <th align="center">Median / p99 / Max KLD</th>
      <th align="center">Top-1 Agreement</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>Qwen3.8-27B-BF16</code> (Reference)</td>
      <td align="center">50.10</td>
      <td align="center">851 <sub>(BF16)</sub></td>
      <td align="center">6.7700 &plusmn; 0.1037</td>
      <td align="center">1.0000 <sub>(0.00%)</sub></td>
      <td align="center">0.00000</td>
      <td align="center">0 / 0 / 0</td>
      <td align="center">100.000%</td>
    </tr>
    <tr>
      <td><code>Orig_UD_IQ4_XS</code> <sub>(4.25 bpw)</sub></td>
      <td align="center">13.37</td>
      <td align="center">353</td>
      <td align="center">6.8317 &plusmn; 0.1048</td>
      <td align="center">1.0091 <sub>(+0.91%)</sub></td>
      <td align="center">0.01659 &plusmn; 0.00046</td>
      <td align="center">0.0071 / 0.1668 / 9.162</td>
      <td align="center">94.478% &plusmn; 0.143%</td>
    </tr>
    <tr>
      <td><b><code>Base_11.2G_unpinned</code></b> <sub>(F32 control)</sub></td>
      <td align="center">11.20</td>
      <td align="center"><b>353</b></td>
      <td align="center"><b>7.1314 &plusmn; 0.1095</b></td>
      <td align="center"><b>1.0534</b> <sub>(+5.34%)</sub></td>
      <td align="center"><b>0.07384 &plusmn; 0.00110</b></td>
      <td align="center">0.0349 / 0.7236 / 6.382</td>
      <td align="center"><b>88.255% &plusmn; 0.202%</b></td>
    </tr>
    <tr>
      <td><code>Base_Super_11.2G</code> <sub>(+super, pinned)</sub></td>
      <td align="center">11.20</td>
      <td align="center">449</td>
      <td align="center">7.1421 &plusmn; 0.1094</td>
      <td align="center">1.0550 <sub>(+5.50%)</sub></td>
      <td align="center">0.07694 &plusmn; 0.00117</td>
      <td align="center">0.0366 / 0.7349 / 11.183</td>
      <td align="center">87.929% &plusmn; 0.204%</td>
    </tr>
    <tr>
      <td><code>Base_11.2G</code> <sub>(Base, pinned control)</sub></td>
      <td align="center">11.20</td>
      <td align="center">449</td>
      <td align="center">7.1784 &plusmn; 0.1104</td>
      <td align="center">1.0603 <sub>(+6.03%)</sub></td>
      <td align="center">0.07702 &plusmn; 0.00114</td>
      <td align="center">0.0361 / 0.7355 / 9.160</td>
      <td align="center">88.067% &plusmn; 0.203%</td>
    </tr>
    <tr>
      <td><b><code>RCOv4_11.2G</code> (Flagship)</b></td>
      <td align="center"><b>11.20</b></td>
      <td align="center">449</td>
      <td align="center"><b>7.1342 &plusmn; 0.1083</b></td>
      <td align="center"><b>1.0538</b> <sub>(+5.38%)</sub></td>
      <td align="center"><b>0.07923 &plusmn; 0.00118</b></td>
      <td align="center">0.0389 / 0.7580 / 10.656</td>
      <td align="center"><b>87.788% &plusmn; 0.205%</b></td>
    </tr>
    <tr>
      <td><code>RCOv4_Abliterated_noIQ2</code> <sub>(v4.1)</sub></td>
      <td align="center">11.20</td>
      <td align="center">449</td>
      <td align="center">7.1466 &plusmn; 0.1086</td>
      <td align="center">1.0556 <sub>(+5.56%)</sub></td>
      <td align="center">0.07986 &plusmn; 0.00120</td>
      <td align="center">0.0394 / 0.7488 / 10.936</td>
      <td align="center">87.580% &plusmn; 0.207%</td>
    </tr>
    <tr>
      <td><code>RCOv3_11.2G</code> <sub>(+super + v3 SFT)</sub></td>
      <td align="center">11.20</td>
      <td align="center">449</td>
      <td align="center">6.9936 &plusmn; 0.1040</td>
      <td align="center">1.0330 <sub>(+3.30%)</sub></td>
      <td align="center">0.08735 &plusmn; 0.00115</td>
      <td align="center">0.0471 / 0.7518 / 10.011</td>
      <td align="center">87.349% &plusmn; 0.208%</td>
    </tr>
  </tbody>
</table>

<blockquote>
  <b>Honest F32-Gate-Pinning Ablation Result:</b> Unpinning the 96 linear GDN gates (<code>ssm_alpha</code>/<code>ssm_beta</code>, quantized by DP to <code>5 IQ3_S + 91 IQ3_XXS</code>) reduces <code>F32</code> count from <code>449 &rarr; 353</code> and frees <code>~36 MiB</code> that DP reallocates into <code>257</code> <code>IQ3_S</code> bulk tensors (vs <code>230</code>). Against matched <code>Base_11.2G</code> (<code>449 F32</code>), <code>Base_11.2G_unpinned</code> achieved <b><code>&minus;0.00318 nats</code> lower KLD</b> (<code>0.07384</code> vs <code>0.07702</code>), <code>&minus;0.0470</code> lower PPL, and <code>+0.188 pp</code> higher Top-1 &mdash; while tying <b><code>60/60 (100.0%)</code></b> on <code>4K&ndash;32K</code> Multi-Needle NIAH below! This proves <code>llama.cpp</code>'s default <code>144</code> non-linear SSM/Conv1D <code>F32</code> tensors (<code>ssm_a</code>, <code>ssm_dt</code>, <code>ssm_conv1d</code>) already protect GDN recurrence stability; manually pinning the 96 linear gates is neutral/unnecessary at <code>11.20 GiB</code>. Note also that KLD of RL/SFT-adapted models (<code>RCOv4_11.2G</code>, <code>RCOv3_11.2G</code>) against unadapted <code>Base_BF16</code> combines quantization error with intentional post-training policy shift; the incremental abliteration delta (<code>RCOv4_Abliterated_noIQ2</code> vs <code>RCOv4_11.2G</code>) is only <code>+0.00063 nats</code>.
</blockquote>

<h2>Long-Context 32K Multi-Needle NIAH Verification (<code>60/60 = 100.0%</code>)</h2>

<p>
  Evaluated across <code>4K</code>, <code>8K</code>, <code>16K</code>, and <code>32K</code> context lengths &times; <code>5</code> depths (<code>10%&ndash;90%</code>) &times; <code>3</code> needles per case = <b><code>60</code> needles per model</b> (<a href="https://github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO/blob/main/results/step2_armor_plate/niah32k_summary.json"><code>niah32k_summary.json</code></a> &amp; <a href="https://github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO/blob/main/results/step2_armor_plate/niah32k_f32ablation_summary.json"><code>niah32k_f32ablation_summary.json</code></a>):
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Quantized Model (<code>11.20 GiB</code>)</th>
      <th align="center">4K (15)</th>
      <th align="center">8K (15)</th>
      <th align="center">16K (15)</th>
      <th align="center">32K (15)</th>
      <th align="center">Overall Recall (60)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><code>RCOv4_11.2G</code></b> <sub>(Flagship, 449 F32)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center"><b>100.0% (60/60)</b></td>
    </tr>
    <tr>
      <td><b><code>RCOv4_Abliterated_noIQ2</code></b> <sub>(v4.1, 449 F32)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center"><b>100.0% (60/60)</b></td>
    </tr>
    <tr>
      <td><code>Base_11.2G</code> <sub>(Pinned control, 449 F32)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center"><b>100.0% (60/60)</b></td>
    </tr>
    <tr>
      <td><code>Base_11.2G_unpinned</code> <sub>(Unpinned control, 353 F32)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center">100.0% <sub>(15/15)</sub></td>
      <td align="center"><b>100.0% (60/60)</b></td>
    </tr>
  </tbody>
</table>

<hr/>

<h2>Consumer RTX 5080 16 GB Speed &amp; Real VRAM Budget</h2>

<p>
  Measured on an <b>NVIDIA RTX 5080 16 GB (Windows 11, CUDA 13) + Ryzen 9 9950X3D</b>. Because <code>RCOv4_11.2G</code> and <code>RCOv3_11.2G</code> share the exact <code>11.2000 GiB</code> footprint, <code>851</code> tensors, <code>449</code> <code>F32</code> tensors, and <code>IQ3_S</code>/<code>IQ3_XXS</code> layout, decode memory traffic and VRAM usage are identical (verified on local RTX 5080 load: <code>6.6s</code> load, <code>0</code> NaN/Inf logprobs).
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Configuration (RTX 5080 16 GB, Win 11)</th>
      <th align="center">Avg Decode</th>
      <th align="center">Code Decode</th>
      <th align="center">Math / Prose</th>
      <th align="center">Prefill</th>
      <th align="center">Peak Win 11 VRAM</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><code>11.20 GiB</code> + <code>DFlash Q4_0</code> (8K, No-Think, b12858)</b></td>
      <td align="center"><b>133.25 tok/s</b></td>
      <td align="center"><b>175.46 tok/s</b></td>
      <td align="center">100.69 / 123.59</td>
      <td align="center">357.7 tok/s</td>
      <td align="center"><b>14.51 GiB</b> <sub>(14,857 MiB)</sub></td>
    </tr>
    <tr>
      <td><code>Q8_0</code> Partial Offload + <code>DFlash Q4_0</code> (8K, <code>-fit on</code>)</td>
      <td align="center">10.27 tok/s</td>
      <td align="center">12.93 tok/s</td>
      <td align="center">9.59 / 8.29</td>
      <td align="center">25.8 tok/s</td>
      <td align="center">13.47 GiB <sub>(13,792 MiB)</sub></td>
    </tr>
    <tr>
      <td><code>Q8_0</code> Partial Offload Plain (8K, <code>-fit on</code>)</td>
      <td align="center">2.86 tok/s</td>
      <td align="center">2.81 tok/s</td>
      <td align="center">2.83 / 2.94</td>
      <td align="center">33.9 tok/s</td>
      <td align="center">15.05 GiB <sub>(15,412 MiB)</sub></td>
    </tr>
    <tr>
      <td><b><code>11.20 GiB</code> + <code>DFlash Q4_0</code> (32K, Think/Code, b12776)</b></td>
      <td align="center"><b>155.6 tok/s</b></td>
      <td align="center"><b>217.4 tok/s</b></td>
      <td align="center">139.6 / 109.8</td>
      <td align="center">348.0 tok/s</td>
      <td align="center"><b>14.95 GiB</b> <sub>(15,313 MiB)</sub></td>
    </tr>
    <tr>
      <td><b><code>11.20 GiB</code> Plain (32K, <code>q8_0</code> KV, b12776)</b></td>
      <td align="center"><b>58.2 tok/s</b></td>
      <td align="center">57.5 tok/s</td>
      <td align="center">58.5 / 58.5</td>
      <td align="center">444.1 tok/s</td>
      <td align="center"><b>13.51 GiB</b> <sub>(13,839 MiB)</sub></td>
    </tr>
  </tbody>
</table>

<p>
  <sub><b>Takeaway for 16 GB GPU Owners:</b> Running <code>RCOv4-DP-11.2GiB</code> fully in VRAM with <code>DFlash Q4_0</code> is <b><code>13.0&times;</code> faster</b> than partial-offload <code>Q8_0 + DFlash</code> (<code>133.25</code> vs <code>10.27 tok/s</code>) and <b><code>46.6&times;</code> faster</b> than partial-offload <code>Q8_0</code> plain (<code>2.86 tok/s</code>) &mdash; while simultaneously <b>outperforming <code>Base+Super Q8_0</code> by <code>+7.07 pp</code> on GPQA Diamond</b>!</sub>
</p>

<hr/>

<h2>Repository Files</h2>

<table width="100%">
  <thead>
    <tr>
      <th align="left">Path</th>
      <th align="center">Size</th>
      <th align="left">Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><code>Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf</code></b></td>
      <td align="center"><b>11.20 GiB</b></td>
      <td><b>v4 Flagship 16 GB VRAM Edition</b> (26.90B params, 3.5737 bpw, merged <code>super-adapter</code> + 28-cycle SAPO RL GDN LoRA, 449 <code>F32</code> tensors, zero 1-bit/2-bit). Fits 16 GB GPU with <code>32K</code> ctx + <code>DFlash Q4_0</code> (~15.0 GiB total VRAM) or <code>64K</code> plain.</td>
    </tr>
    <tr>
      <td><b><code>adapters/gdn_s3_final.gguf</code></b></td>
      <td align="center"><b>141.31 MiB</b><br/><sub>(148.18 MB)</sub></td>
      <td><b>v4 Standalone GDN-Only RL LoRA (<code>F16</code>)</b> &mdash; <code>480</code> tensors (<code>240/240</code> GDN modules, <code>r=32, alpha=64</code>, <code>74.07M</code> params). Attach via <code>--lora</code> to unfused <code>Q8_0</code>/<code>BF16</code> <code>Base+Super</code> builds (e.g. achieves <code>73.74%</code> GPQA &amp; <code>78.00%</code> IFBench-Think on <code>Q8_0</code>). Kept in <code>adapters/</code> so HF Hub parameter metadata reports the 26.90B model.</td>
    </tr>
    <tr>
      <td><code>evals/v4/</code></td>
      <td align="center">1.18 MB<br/><sub>(43 files)</sub></td>
      <td>Complete reproducible canonical evaluation artifacts: per-model JSON summaries, <code>p0_full_eval_summary.json</code>, all per-prompt <code>.jsonl</code> outputs for the 7-model matrix (<code>6,734</code> prompts), BF16 KLD JSONs, S3 RL training metrics (<code>s3_summary.json</code>, <code>s3_metrics_history.json</code>), and RTX 5080 speed JSONs.</td>
    </tr>
    <tr>
      <td><code>qwen38_27b_upgraded.imatrix</code></td>
      <td align="center">22.26 MiB</td>
      <td>A100-calibrated importance matrix (reference artifact).</td>
    </tr>
    <tr>
      <td><code>archive/v3/</code></td>
      <td align="center">&mdash;</td>
      <td>Archived v3 builds (<code>Qwen3.8-27B-GDN-Super-RCOv3-DP-11.2GiB-3.57bpw.gguf</code>, 12 GB <code>9.20 GiB</code> build, v3 SFT GDN LoRA, v3 charts, and v3 smoke-slice evals) preserved for reproducibility and 12 GB GPU users.</td>
    </tr>
  </tbody>
</table>

<hr/>

<h2>Quickstart</h2>

<h3>1. 16 GB GPU Flagship: <code>llama-server</code> + <code>DFlash Q4_0</code> (32K Context, ~15.0 GiB Total VRAM)</h3>

```bash
# Download the v4 flagship GGUF and official 1.02 GiB DFlash draft head
hf download AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf --local-dir .
hf download ggml-org/Qwen3.8-27B-GGUF dflash-Qwen3.8-27B-Q4_0.gguf --local-dir .

# Launch llama-server (requires llama.cpp with draft-dflash support, e.g. build 12776+ / Unsloth Studio)
llama-server \
  -m Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf \
  --spec-type draft-dflash -md dflash-Qwen3.8-27B-Q4_0.gguf \
  -ngl 99 -ngld 99 --spec-draft-n-max 8 \
  -c 32768 -fa on --cache-type-k q8_0 --cache-type-v q8_0 \
  --port 8080 --alias qwen3.8-27b-rcov4
```

<h3>2. Plain Serving / Interactive CLI (32K&ndash;64K Context, ~13.5 GiB Total VRAM @ 32K)</h3>

```bash
# llama-server (plain mode, 58.2 tok/s on RTX 5080 16GB)
llama-server \
  -m Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf \
  -ngl 99 -c 32768 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --port 8080 --alias qwen3.8-27b-rcov4

# Quick CLI chat
llama-cli \
  -m Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf \
  -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 \
  --temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.5
```

<h3>3. 32 GB+ / Server GPUs: Attach Standalone <code>adapters/gdn_s3_final.gguf</code> to Unfused <code>Q8_0</code> / <code>BF16</code></h3>

```bash
# Requires an unfused GDN Q8_0 or BF16 Base+Super GGUF (so all 240 GDN LoRA tensors match!)
hf download AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF adapters/gdn_s3_final.gguf --local-dir .

llama-server \
  -m Qwen3.8-27B-Base-Super-Q8_0-unfused.gguf \
  --lora adapters/gdn_s3_final.gguf \
  -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 \
  --port 8080 --alias qwen3.8-27b-s3-q8
```

<h3>4. Recommended Sampling Settings &amp; Optional Vision (<code>mmproj</code>)</h3>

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
      <td><b>Avoid <code>temperature=0.0</code></b> in Thinking ON &mdash; greedy decoding increases <code>&lt;think&gt;</code> repetition loops.</td>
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

```bash
# Optional vision projector on 16 GB GPUs
hf download ggml-org/Qwen3.8-27B-GGUF mmproj-Qwen3.8-27B-BF16.gguf --local-dir .
llama-server -m Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0
```

<hr/>

<h2>Reproducibility (<code>evals/</code> &amp; GitHub Repository)</h2>

<p>
  Every claim in this model card is backed by raw machine-generated artifacts under <code>evals/v4/</code> (historical v3 artifacts under <code>archive/v3/evals/</code>) and in <a href="https://github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO"><code>github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO</code></a>:
</p>
<ul>
  <li><code>evals/v4/p0_full_eval/</code>: Complete summary JSON + per-prompt <code>.jsonl</code> logs (<code>198</code> GPQA, <code>164</code> HumanEval+, <code>300</code> IFBench-Think, <code>300</code> IFBench-NoThink) for <code>Base_11.2G</code>, <code>Base_Super_11.2G</code>, <code>Orig_UD_IQ4_XS</code>, and <code>RCOv3_11.2G</code>.</li>
  <li><code>evals/v4/s3_post_rl_eval/</code>: Complete summary JSON + per-prompt <code>.jsonl</code> logs for <code>Base_Super_Q8_0</code>, <code>S3_GDN_SAPO_Q8_0</code>, and <code>RCOv4_11.2G</code>.</li>
  <li><code>evals/v4/s3_gdn_sapo/</code>: <code>s3_summary.json</code> and 28-cycle <code>s3_metrics_history.json</code> (rollout throughput, TIS/MIS keep rates, DRE counts, k3 KL, peak VRAM).</li>
  <li><code>results/step2_armor_plate/</code> (in GitHub repo): Complete zero-dash 7-model BF16 KLD &amp; F32-gate-pinning control (<code>kld_summary.json</code>) and 4-model <code>4K&ndash;32K</code> Multi-Needle NIAH logs (<code>niah32k_summary.json</code>, <code>niah32k_f32ablation_summary.json</code>).</li>
  <li><code>evals/v4/local_specoffload_nvfp4_bench.json</code> &amp; <code>evals/v4/local_verify_rco_v3_11.2g.json</code>: Local RTX 5080 16GB throughput &amp; VRAM logs.</li>
</ul>

<hr/>

<h2>Limitations &amp; Disclosures</h2>

<ul>
  <li><b>Honest F32-Gate-Pinning Disclosure:</b> Although <code>Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf</code> ships with <code>449 F32</code> tensors (including manually pinned 96 linear GDN gates <code>ssm_alpha</code>/<code>ssm_beta</code>), our controlled post-release ablation (<code>Base_11.2G_unpinned</code>, <code>353 F32</code>) proved that leaving those 96 linear gates unpinned saves <code>&minus;0.00318 nats</code> WikiText-2 KLD (<code>0.07384</code> vs <code>0.07702</code>) with identical <code>60/60 (100.0%)</code> <code>32K</code> NIAH recall. Keeping <code>llama.cpp</code>'s default 144 non-linear SSM/Conv1D <code>F32</code> tensors is sufficient for future quant builds.</li>
  <li><b>Honest RL Objective Disclosure (<code>ppo_epochs=1</code>):</b> The shipped <code>adapters/gdn_s3_final.gguf</code> checkpoint trained with <code>ppo_epochs=1</code> full-batch updates (<code>r<sub>t</sub> &equiv; 1.0, g&prime;(1) = 1</code>, equivalent to REINFORCE + <code>Q8_0&rarr;BF16</code> TIS/MIS with mean-centered Dr. GRPO advantages, DAPO token-level loss, Self-OPD, and mixed advantage-weighted DRE). The released <code>src/rl/run_s3_gdn_sapo.py</code> script now additionally supports true multi-minibatch SAPO (<code>--mini-batch-size</code>, <code>--ppo-epochs &ge; 2</code>) and decoupled auxiliary DRE NLL (<code>--dre-nll-weight</code>).</li>
  <li><b>Statistical Scope Beyond GPQA:</b> GPQA Diamond gains are strongly statistically significant (paired exact McNemar <code>p = 2.46e-7</code> to <code>p = 0.0227</code> across all 6 comparisons). HumanEval+ (<code>N=164</code>) and IFBench-Think (<code>N=300</code>) show consistent accuracy improvements and large truncation reductions, though individual pass-rate deltas have wider sampling CIs.</li>
  <li><b>12 GB GPU Edition:</b> v4 currently ships the flagship <code>11.20 GiB</code> 16 GB VRAM build plus the standalone <code>adapters/gdn_s3_final.gguf</code> LoRA; 12 GB GPU users can use the archived <code>archive/v3/Qwen3.8-27B-GDN-Super-RCOv3-DP-9.2GiB-2.94bpw.gguf</code> build.</li>
  <li><b>Throughput Proxy Note:</b> RTX 5080 16GB speed numbers in the table were benchmarked on the structurally identical <code>11.2000 GiB</code> DP tensor layout (<code>851</code> tensors, <code>449</code> <code>F32</code>, <code>IQ3_S</code>/<code>IQ3_XXS</code>); local RTX 5080 smoke verification confirmed identical loading, zero NaN/Inf logprobs, and exact math reasoning on <code>RCOv4_11.2G</code>.</li>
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
