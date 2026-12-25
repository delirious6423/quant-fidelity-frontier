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

<span style="font-size:20px;"><a href="https://github.com/Luculent-Technology/Luculent-VoidBall-SDK"><u>Luculent VoidBall SDK (31-Layer Containment Shell)</u></a> available now on GitHub.</span>

<h1 align="center" style="font-size:20px;font-weight:400;"><a href="https://huggingface.co/Qwen/collections">Qwen3.8-27B-MTP-GGUF</a></h1>

**27B-class reasoning on a 12–16 GB card.** Official Qwen 3.8 27b 2-bit & 3-bit <u>MTP</u> weights, built for [VoidBall](https://github.com/Luculent-Technology/Luculent-VoidBall-SDK), an AGI Kernel Mechanism. Available on [GitHub.](https://github.com/Luculent-Technology/Luculent-VoidBall-SDK)

<hr style="margin:20px 0 14px;border:0;border-top:1px solid #30363d;" />

<sub><a href="https://luculent.dev/beta">luculent.dev/beta</a> &nbsp;·&nbsp; <a href="https://github.com/Luculent-Technology/Luculent-VoidBall-SDK">VoidBall on GitHub</a></sub>

</div>

Official **MTP builds** of the **dense** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) by **Luculent Technology**, packaged as **GGUF** files in **2-bit** (`IQ2_XXS`, `IQ2_XS`) and **3-bit** (`IQ3_XS`) quantizations. Each build keeps the native **Multi-Token Prediction (MTP)** draft head (`blk.64.*`) intact, so speculative decoding stays sharp (~1.4×–2× faster decode).

<h2 style="margin:28px 0 8px;padding:0;border:0;">Performance Metrics: Raw Qwen 3.8 27b vs Custom Luculent MTP Build</h2>
<table style="background:#0f1520;display:table !important;width:100% !important;min-width:100%;border-collapse:collapse;margin:0;font-size:0.7em;table-layout:fixed;overflow:visible;"><colgroup><col style="width:17%"><col style="width:13%"><col style="width:8%"><col style="width:15%"><col style="width:15%"><col style="width:8%"><col style="width:13%"><col style="width:11%"></colgroup><thead><tr><th style="background:#161e2b;padding:6px 4px;text-align:left;">Quant</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Size</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Raw</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Prefill</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Decode</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Net</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">1k Reply</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Feel</th></tr></thead><tbody><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ2_XXS.gguf" style="font-size:1em;font-family:inherit;">IQ2_XXS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 2-bit<br>9.34 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">44.8 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-20%</strong><br>634→505 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+64%</strong><br>44.8→73.4 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+44%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.64×</strong><br>22→14 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">22→<strong>14</strong> ms/tok</td></tr><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ2_XS.gguf" style="font-size:1em;font-family:inherit;">IQ2_XS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 2-bit<br>9.95 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">42.5 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-27%</strong><br>681→494 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+55%</strong><br>42.5→65.8 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+28%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.55×</strong><br>24→15 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">24→<strong>15</strong> ms/tok</td></tr><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ3_XS.gguf" style="font-size:1em;font-family:inherit;">IQ3_XS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 3-bit<br>12.62 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">35.2 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-25%</strong><br>661→493 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+76%</strong><br>35.2→61.9 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+51%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.76×</strong><br>28→16 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">28→<strong>16</strong> ms/tok</td></tr></tbody></table>

<h2 style="margin:28px 0 8px;padding:0;border:0;">What's VoidBall?</h2>
<p style="margin:0 0 12px;"><strong><a href="https://github.com/Luculent-Technology/Luculent-VoidBall-SDK">VoidBall</a></strong> builds AGI level steering, brakes, and memory onto local dense Qwen models (4B/9B/27B). <strong><a href="https://github.com/Luculent-Technology/Luculent-VoidBall-SDK">VoidBall</a></strong> wraps it in a 31-layer secure AI kernel with new features like AGI steering, Mixture of Opinion Architecture MoO, SuperGenius Memory, Cosmath Deterministic Mathematics, and SealedMode Containerization. (<code>L1</code>–<code>L31</code>)</p> Just download your preferred dense model + VoidBall MCP or CLI and connect it between your harness and open weights as a kernel container to completely control your local model set. Built for no time wasted, fine-tuned in advance, and calibrated for autonomy.
<img src="assets/voidball-l1-l30-car.svg" alt="VoidBall L1-L31 Containment Shell" style="margin:16px 0 12px;display:block;" />
<h2 style="margin:28px 0 8px;padding:0;border:0;">Luculent VoidBall Control Layers:</h2>
<ul style="margin:0;padding-left:22px;">
<li><strong>Local Engine</strong> (<code>L1</code>): Runs local OpenAI-compatible LLM (Qwen 4B/9B/27B) with optional NVIDIA NIM and multi-backend failover.</li>
<li><strong>Cosmath Determinism &amp; Trace</strong> (<code>L2</code>): Runs core control math in bit-exact C99, Cosmath 4D forecasting, and chains every turn into a 16-step FNV-1a audit ring.</li>
<li><strong>Supercharged Model Engine</strong> (<code>L3</code>): Accelerates local token generation with built-in MTP, Cosmath RDCM decoder, and dynamic AutoThink (inline &amp; non-inline).</li>
<li><strong>Personality Layer</strong> (<code>L4</code>): Hermes-style business baseline plus 14 interactive 1-5 behavioral sliders (Humor/TARS, Debate, Fact Checking, etc.) and presets.</li>
<li><strong>Hardware Auto-Scaling</strong> (<code>L5</code>): Detects RAM, GPU, and NPU automatically and adjusts parallel/inline reasoning modes so laptops never overflow memory.</li>
<li><strong>MCP &amp; Local Gateway</strong> (<code>L6</code>): Exposes all VoidBall controls and tools through one drop-in OpenAI-compatible proxy on :8740 and built-in stdio MCP.</li>
<li><strong>Kalman Forecaster</strong> (<code>L7</code>): Measures prompt context spikes and innovation surprise (NIS), warning downstream control layers before instability.</li>
<li><strong>Throttle Regulator</strong> (<code>L8</code>): Enforces per-turn output caps and dynamically boosts token budgets when AutoThink detects high complexity or loops.</li>
<li><strong>Internal Self-Steering</strong> (<code>L9</code>): Central processing point that computes real-time steering corrections from live cybernetic sensor feedback.</li>
<li><strong>Safety Clamp Limiter</strong> (<code>L10</code>): Mathematical safety ceiling clamping steering adjustments within strict bounds so corrections never destabilize output.</li>
<li><strong>Anti-Loop Combobreaker</strong> (<code>L11</code>): Catches repeated zero-progress retries or stuck setup loops and forces verification, a fresh pivot, or a clear BLOCKER.</li>
<li><strong>Pre-Verified Self Repair</strong> (<code>L12</code>): Tests generated code in a bounded subprocess, reads real tracebacks, and repairs errors before handing back output.</li>
<li><strong>MoO Choir &amp; 10 Archetypes</strong> (<code>L13</code>): Scales reasoning from 1 to 10 weighted specialist personas (Choirmaster through Explorer) that synthesize a master plan.</li>
<li><strong>Abstract Reasoning</strong> (<code>L14</code>): Cybernetic loops for abstract hypothesis generation, sparse/obscure-input Bayesian deduction, and passive research learning.</li>
<li><strong>Autonomy Governor</strong> (<code>L15</code>): Prevents premature punts on solvable work while queuing genuinely owner-only actions for approval.</li>
<li><strong>Prethought Monitoring</strong> (<code>L16</code>): Lightweight active/passive background thinking while unprompted, taking ecosystem notes for zero-lag wake handoff.</li>
<li><strong>Routines Layer</strong> (<code>L17</code>): Dedicated 5-field cron and @hourly/@daily/@weekly scheduler so projects continue progressing autonomously while away.</li>
<li><strong>SuperGenius Memory</strong> (<code>L18</code>): Fast short-term scratch memory and long-term SQLite WAL/FTS5 recall with active learning and secret scrubbing.</li>
<li><strong>Feedback &amp; Reward</strong> (<code>L19</code>): Records structured feedback, scores work on grounded future real-world value + sincere validation, and exports DPO/SFT.</li>
<li><strong>Vault Key Container</strong> (<code>L20</code>): Encrypted local secrets vault and built-in password manager with optional external provider integration.</li>
<li><strong>Nightly Fine-Tune</strong> (<code>L21</code>): Trains lightweight local LoRA adapters overnight at 03:00 from secret-scrubbed traces across all VoidBall layers.</li>
<li><strong>Immutable Goal Stack</strong> (<code>L22</code>): Pins primary mission, sub-goals, and active tasks outside the chat window so compaction never erases the goal.</li>
<li><strong>Refined Web Search &amp; AutoCrawl</strong> (<code>L23</code>): Rewrites queries, reranks official docs, caches in SQLite, and runs scheduled AutoCrawl jobs for reports/corpora.</li>
<li><strong>AutoVision MultiModal Switcher</strong> (<code>L24</code>): Loads PDF, video, audio, Office, vision, and local image-gen adapters strictly on demand with zero idle RAM.</li>
<li><strong>SOPs &amp; Perimeters</strong> (<code>L25</code>): Injects standing operating procedures, hard boundary rules, and troubleshooting playbooks automatically.</li>
<li><strong>Agent Orientation</strong> (<code>L26</code>): Passively quizzes and re-steers drifted agent behavior, feeding corrections back into L18 Memory.</li>
<li><strong>NVIDIA Guardrail SDKs</strong> (<code>L27</code>): Enforces programmable topical, input, output, jailbreak, and tool-scope guardrails via NVIDIA NeMo.</li>
<li><strong>Hard-NO Safety Net</strong> (<code>L28</code>): Blocks forbidden commands or policy violations before they reach the model, with explicit owner-approval overrides.</li>
<li><strong>SealedMode &amp; Sandbox Firewall</strong> (<code>L29</code>): Locks execution inside OS memory caps and zero-network isolation with per-network/program/file/action firewall rules.</li>
<li><strong>SkyRail Model Router</strong> (<code>L30</code>): Strict local-first router with immediate cutback, spend caps, and optional cloud escalation (OpenRouter / GLM).</li>
<li><strong>Full Screen AI Coworking</strong> (<code>L31</code>): Binds AI vision and GUI control to one window you select with an active safety outline.</li>
<li><strong>CLI + MCP server</strong>: plugs into OpenCode or any MCP harness</li>
</ul>

<span style="font-size:1em;"><img src="assets/luculent-favicon.svg" alt="" style="display:inline-block !important;vertical-align:middle;margin:0 8px 0 0 !important;" /><a href="https://github.com/Luculent-Technology/Luculent-VoidBall-SDK"><u>Luculent VoidBall SDK (31-Layer Containment Shell)</u></a> available now on GitHub.</span>

<h2 style="margin:28px 0 8px;padding:0;border:0;">CLI Setup</h2>
<p style="margin:0 0 10px;">Install the <code>voidball</code> CLI, then point it at your running model server.</p>
<div style="background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin:0;overflow-x:auto;"><pre style="background:transparent;margin:0;padding:0;border:0;color:#e6edf3;"><code># 1. Install (Python 3.10+)
git clone https://github.com/Luculent-Technology/Luculent-VoidBall-SDK.git
cd Luculent-VoidBall-SDK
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
