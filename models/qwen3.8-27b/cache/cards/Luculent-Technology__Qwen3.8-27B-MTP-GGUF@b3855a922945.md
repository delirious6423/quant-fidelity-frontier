---
base_model: Qwen/Qwen3.8-27B
tags:
  - gguf
  - mtp
  - speculative-decoding
  - llama.cpp
  - qwen3.8
  - 2-bit
  - 3-bit
  - voidball
  - luculent
license: apache-2.0
---

<div align="center">

<a href="https://luculent.dev/beta"><img src="assets/luculent-lockup.svg" alt="Luculent" /></a>

<span style="font-size:20px;"><a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel"><u>Luculent VoidBall AGI Kernel</u></a> available now on GitHub.</span>

<h1 align="center" style="font-size:20px;font-weight:400;"><a href="https://huggingface.co/Qwen/collections">Qwen3.8-27B-MTP-GGUF</a></h1>

**27B-class reasoning on a 12–16 GB card.** Official Qwen 3.8 27b 2-bit & 3-bit <u>MTP</u> weights, built for [VoidBall](https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel), an AGI Kernel Mechanism. Available on [GitHub.](https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel)

<hr style="margin:20px 0 14px;border:0;border-top:1px solid #30363d;" />

<sub><a href="https://luculent.dev/beta">luculent.dev/beta</a> &nbsp;·&nbsp; <a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel">VoidBall on GitHub</a></sub>

</div>

Official **MTP builds** of the **dense** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) by **Luculent Technology**, packaged as **GGUF** files in **2-bit** (`IQ2_XXS`, `IQ2_XS`) and **3-bit** (`IQ3_XS`) quantizations. Each build keeps the native **Multi-Token Prediction (MTP)** draft head (`blk.64.*`) intact, so speculative decoding stays sharp (~1.4×–2× faster decode).

<h2 style="margin:28px 0 8px;padding:0;border:0;">Performance Metrics: Raw Qwen 3.8 27b vs MTP Build</h2>
<table style="background:#0f1520;display:table !important;width:100% !important;min-width:100%;border-collapse:collapse;margin:0;font-size:0.7em;table-layout:fixed;overflow:visible;"><colgroup><col style="width:17%"><col style="width:13%"><col style="width:8%"><col style="width:15%"><col style="width:15%"><col style="width:8%"><col style="width:13%"><col style="width:11%"></colgroup><thead><tr><th style="background:#161e2b;padding:6px 4px;text-align:left;">Quant</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Size</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Raw</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Prefill</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Decode</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Net</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">1k Reply</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Feel</th></tr></thead><tbody><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ2_XXS.gguf" style="font-size:1em;font-family:inherit;">IQ2_XXS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 2-bit<br>9.34 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">44.8 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-20%</strong><br>634→505 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+64%</strong><br>44.8→73.4 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+44%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.64×</strong><br>22→14 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">22→<strong>14</strong> ms/tok</td></tr><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ2_XS.gguf" style="font-size:1em;font-family:inherit;">IQ2_XS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 2-bit<br>9.95 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">42.5 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-27%</strong><br>681→494 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+55%</strong><br>42.5→65.8 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+28%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.55×</strong><br>24→15 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">24→<strong>15</strong> ms/tok</td></tr><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ3_XS.gguf" style="font-size:1em;font-family:inherit;">IQ3_XS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 3-bit<br>12.62 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">35.2 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-25%</strong><br>661→493 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+76%</strong><br>35.2→61.9 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+51%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.76×</strong><br>28→16 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">28→<strong>16</strong> ms/tok</td></tr></tbody></table>

<h2 style="margin:28px 0 8px;padding:0;border:0;">What's VoidBall?</h2>
<p style="margin:0 0 12px;"><strong><a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel">VoidBall</a></strong> builds AGI level steering, brakes, and memory onto local dense Qwen models (4B/9B/27B). <strong><a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel">VoidBall</a></strong> wraps it in a single-port, 10-layer secure AI kernel with new features like AGI steering, Mixture of Opinion Architecture MoO, SuperGenius Memory, Cosmath Deterministic Mathematics, and SealedMode Containerization. (<code>L1</code>–<code>L10</code>)</p> Just download your preferred dense model + VoidBall MCP or CLI and connect it between your harness and open weights as a kernel container to completely control your local model set. Built for no time wasted, fine-tuned in advance, and calibrated for autonomy.
<img src="assets/voidball-l1-l10-car.svg" alt="VoidBall L1-L10 Secure AI Kernel" style="margin:16px 0 12px;display:block;" />
<h2 style="margin:28px 0 8px;padding:0;border:0;">VoidBall Control Layers:</h2>
<ul style="margin:0;padding-left:22px;">
<li><strong>Engine</strong> (<code>L1</code>): the Qwen model itself, generating the response from the chat request.</li>
<li><strong>Sensors</strong> (<code>L2</code>): a Kalman estimator that tracks how heavy each turn is and flags sudden spikes (NIS drift).</li>
<li><strong>Speed Limiter</strong> (<code>L3</code>): caps every reply at a maximum token budget (up to 8192) before it reaches the engine.</li>
<li><strong>Steering &amp; Suspension</strong> (<code>L4</code>): a Slotine PI-D controller that smooths workload surges instead of letting them oscillate.</li>
<li><strong>Brakes &amp; Roll Cage</strong> (<code>L5</code>): a control barrier function that hard-clamps the controller output to a safe envelope.</li>
<li><strong>Black Box</strong> (<code>L6</code>): records every turn in a tamper-evident FNV-1a hash-chained trace ring.</li>
<li><strong>Drive Mode (MoO)</strong> (<code>L7</code>): picks how many parallel reasoning runners (1/3/5/7/10) handle each request.</li>
<li><strong>Co-Driver Panel</strong> (<code>L8</code>): the 10 brain archetypes, led by the Choirmaster, that review and escalate before answering.</li>
<li><strong>SuperGenius Memory</strong> (<code>L9</code>): a bounded RAM pool plus persistent SQLite banks, exportable to Markdown.</li>
<li><strong>Rules &amp; Containment</strong> (<code>L10</code>): the Hard-NO policy gate and SealedMode OS-level containment around the whole process.</li>
<li><strong>CLI + MCP server</strong>: plugs into OpenCode or any MCP harness</li>
</ul>

<span style="font-size:1em;"><img src="assets/luculent-favicon.svg" alt="" style="display:inline-block !important;vertical-align:middle;margin:0 8px 0 0 !important;" /><a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel"><u>Luculent VoidBall AGI Kernel</u></a> available now on GitHub.</span>

<h2 style="margin:28px 0 8px;padding:0;border:0;">CLI Setup</h2>
<p style="margin:0 0 10px;">Install the <code>voidball</code> CLI, then point it at your running model server.</p>
<div style="background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin:0;overflow-x:auto;"><pre style="background:transparent;margin:0;padding:0;border:0;color:#e6edf3;"><code># 1. Install (Python 3.10+)
git clone https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel.git
cd VoidBall-Secure-AI-Kernel
pip install -e .
&nbsp;
# 2. Start the gateway in front of your llama-server (see Quickstart below)
voidball serve --upstream http&#58;//127.0.0.1:8080 --port 8740
&nbsp;
# 3. Verify the stack
voidball status
voidball chat "Hello VoidBall"
&nbsp;
# Optional: connect OpenCode or any MCP harness
voidball opencode init
python -m voidball.mcp_server</code></pre></div>

<h2 style="margin:28px 0 8px;padding:0;border:0;">Quickstart (Raw llama.cpp)</h2>
<div style="background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin:0;overflow-x:auto;"><pre style="background:transparent;margin:0;padding:0;border:0;color:#e6edf3;"><code>./llama-server \
  -m Qwen3.8-27B-MTP-IQ2_XS.gguf \
  -ngl 99 -c 32768 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 2</code></pre></div>

<hr style="margin:28px 0 14px;border:0;border-top:1px solid #30363d;" />

<div align="center"><sub>Want the full stack? <a href="https://luculent.dev/beta">Join the Luculent beta</a>. &nbsp;·&nbsp; Base weights © Qwen Team (Apache 2.0).</sub></div>
