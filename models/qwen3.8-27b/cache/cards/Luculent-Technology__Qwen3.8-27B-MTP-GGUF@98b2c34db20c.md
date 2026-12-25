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

<h2 style="margin:28px 0 8px;padding:0;border:0;">Performance Metrics: Raw Qwen 3.8 27b vs Custom Luculent MTP Build</h2>
<table style="background:#0f1520;display:table !important;width:100% !important;min-width:100%;border-collapse:collapse;margin:0;font-size:0.7em;table-layout:fixed;overflow:visible;"><colgroup><col style="width:17%"><col style="width:13%"><col style="width:8%"><col style="width:15%"><col style="width:15%"><col style="width:8%"><col style="width:13%"><col style="width:11%"></colgroup><thead><tr><th style="background:#161e2b;padding:6px 4px;text-align:left;">Quant</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Size</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Raw</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Prefill</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Decode</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Net</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">1k Reply</th><th style="background:#161e2b;padding:6px 4px;text-align:left;">Feel</th></tr></thead><tbody><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ2_XXS.gguf" style="font-size:1em;font-family:inherit;">IQ2_XXS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 2-bit<br>9.34 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">44.8 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-20%</strong><br>634→505 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+64%</strong><br>44.8→73.4 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+44%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.64×</strong><br>22→14 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">22→<strong>14</strong> ms/tok</td></tr><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ2_XS.gguf" style="font-size:1em;font-family:inherit;">IQ2_XS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 2-bit<br>9.95 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">42.5 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-27%</strong><br>681→494 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+55%</strong><br>42.5→65.8 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+28%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.55×</strong><br>24→15 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">24→<strong>15</strong> ms/tok</td></tr><tr><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><a href="https://huggingface.co/Luculent-Technology/Qwen3.8-27B-MTP-GGUF/blob/main/Qwen3.8-27B-MTP-IQ3_XS.gguf" style="font-size:1em;font-family:inherit;">IQ3_XS</a></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">27B · 3-bit<br>12.62 GB</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">35.2 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>-25%</strong><br>661→493 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+76%</strong><br>35.2→61.9 tok/s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>+51%</strong></td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;"><strong>1.76×</strong><br>28→16 s</td><td style="padding:6px 4px;vertical-align:top;border-top:1px solid #30363d;">28→<strong>16</strong> ms/tok</td></tr></tbody></table>

<h2 style="margin:28px 0 8px;padding:0;border:0;">What's VoidBall?</h2>
<p style="margin:0 0 12px;"><strong><a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel">VoidBall</a></strong> builds AGI level steering, brakes, and memory onto local dense Qwen models (4B/9B/27B). <strong><a href="https://github.com/Luculent-Technology/VoidBall-Secure-AI-Kernel">VoidBall</a></strong> wraps it in a 26-layer secure AI kernel with new features like AGI steering, Mixture of Opinion Architecture MoO, SuperGenius Memory, Cosmath Deterministic Mathematics, and SealedMode Containerization. (<code>L1</code>–<code>L26</code>)</p> Just download your preferred dense model + VoidBall MCP or CLI and connect it between your harness and open weights as a kernel container to completely control your local model set. Built for no time wasted, fine-tuned in advance, and calibrated for autonomy.
<img src="assets/voidball-l1-l26-car.svg" alt="VoidBall L1-L26 Containment Shell" style="margin:16px 0 12px;display:block;" />
<h2 style="margin:28px 0 8px;padding:0;border:0;">Luculent VoidBall Control Layers:</h2>
<ul style="margin:0;padding-left:22px;">
<li><strong>Local Engine</strong> (<code>L1</code>): Runs your local OpenAI-compatible LLM (Qwen 4B/9B/27B) with optional NVIDIA NIM and multi-backend failover, plus a dry-run telemetry mode for testing without a GPU</li>
<li><strong>Supercharged Model Engine</strong> (<code>L2</code>): Accelerates local token generation using Qwen's built-in multi-token prediction (0 extra VRAM)</li>
<li><strong>Hardware Auto-Scaling</strong> (<code>L3</code>): Detects available RAM, GPU, and NPU automatically and adjusts parallel reasoning modes so laptops never overflow memory or thrash context</li>
<li><strong>MCP &amp; Local Gateway</strong> (<code>L4</code>): Exposes all VoidBall controls and tools through one drop-in OpenAI-compatible local proxy on port <code>:8740</code> and a built-in stdio MCP server</li>
<li><strong>Kalman Forecaster</strong> (<code>L5</code>): Measures how much each prompt spikes context load or deviates from normal flow, giving downstream layers an early warning before drift or runaway output</li>
<li><strong>Throttle Regulator</strong> (<code>L6</code>): Enforces a hard per-turn output cap (default <code>8,192</code> tokens) before inference starts so a single request cannot stall the model or blow your context budget</li>
<li><strong>Internal Self-Steering</strong> (<code>L7</code>): Acts as the central processing point that drives the stack — takes live sensor feedback and computes the real-time steering commands that keep the model on target</li>
<li><strong>Safety Clamp Limiter</strong> (<code>L8</code>): Acts as a hard mathematical safety ceiling that clamps steering adjustments within strict bounds so aggressive corrections can never destabilize output</li>
<li><strong>Cosmath Deterministic Mathematics</strong> (<code>L9</code>): Runs the core control math in bit-exact C99 and chains every turn into a tamper-evident 16-step audit hash ring for reproducible debugging</li>
<li><strong>Anti-Loop Combobreaker</strong> (<code>L10</code>): Catches repeated zero-progress retries or stuck auth/setup loops and forces a single verification check, a fresh pivot, or a clean blocker report</li>
<li><strong>Pre-Verified Self Repair</strong> (<code>L11</code>): Tests generated code inside a bounded subprocess, reads real tracebacks, and lets the local model fix its own errors before handing results back</li>
<li><strong>MoO Choir &amp; 10 Brain Archetypes</strong> (<code>L12</code>): Scales reasoning from 1 to 10 weighted specialist personas (Choirmaster through Explorer) that debate tough prompts and merge into one consensus answer</li>
<li><strong>Autonomy Governor</strong> (<code>L13</code>): Stops the model from punting solvable work back to you prematurely while queuing genuinely owner-only actions (like purchases or sends) for your approval</li>
<li><strong>SuperGenius Memory</strong> (<code>L14</code>): Dedicates 512 MB of RAM to fast short-term (active session + 48-hour scratch notes) and long-term (SQLite WAL/FTS5) memory retrieval, plus live capture of lessons learned across sessions</li>
<li><strong>Vault Key Container</strong> (<code>L15</code>): Encrypted local secrets vault and built-in password manager (with optional 1Password, Bitwarden, Vaultwarden, KeePassXC, or pass linking) that automatically masks credentials out of prompts, memory, logs, and training data</li>
<li><strong>Nightly Fine-Tune</strong> (<code>L16</code>): Trains lightweight local LoRA adapters overnight at <code>03:00</code> using only secret-scrubbed interactions from your day, improving your model with zero Docker required</li>
<li><strong>Immutable Goal Stack</strong> (<code>L17</code>): Pins your primary mission, sub-goals, and active tasks outside the chat window so long conversations and context compaction never erase what you are building</li>
<li><strong>Refined Web Search</strong> (<code>L18</code>): Rewrites queries, prioritizes official documentation, caches results locally in SQLite, and returns compact cited Markdown instead of raw web clutter</li>
<li><strong>AutoVision MultiModal Switcher</strong> (<code>L19</code>): Loads PDF, video, audio, Office, and vision adapters strictly on demand (0 idle RAM), plus optional local image generation and editing via <code>stable-diffusion.cpp</code></li>
<li><strong>SOPs &amp; Perimeters</strong> (<code>L20</code>): Injects your standing operating procedures, hard boundary rules, and OS/tool troubleshooting playbooks automatically when matching situations appear</li>
<li><strong>Agent Orientation</strong> (<code>L21</code>): Quietly coaches the model in the background when its behavior drifts from your rules, feeding corrections back into <code>L14</code> Memory and <code>L16</code> Nightly Auto-Fine-Tune</li>
<li><strong>NVIDIA Guardrail SDKs</strong> (<code>L22</code>): Enforces programmable topical, input, output, jailbreak, and tool-scope guardrails using NVIDIA NeMo Guardrails, NeMo Relay, and OpenShell (with built-in zero-Docker fallbacks)</li>
<li><strong>Hard-NO Safety Net</strong> (<code>L23</code>): Blocks forbidden commands or policy violations before they ever reach the model, returning an immediate HTTP <code>403</code> refusal</li>
<li><strong>SealedMode Container</strong> (<code>L24</code>): Locks execution inside OS-level memory caps and zero-network isolation (Windows Job Objects / Linux seccomp) with no Docker daemon required</li>
<li><strong>SkyRail Switcher</strong> (<code>L25</code>): Optionally routes complex turns (<code>off</code>, <code>auto</code>, or <code>always</code>) from your local Qwen model to faster cloud models like OpenRouter after local VoidBall processing and <code>L15</code> secret redaction</li>
<li><strong>Strict Sandbox Firewall</strong> (<code>L26</code>): Firewall for the internal AI's access to anything outside VoidBall: <strong>networks</strong> (domains, IPs, ports, URLs), <strong>programs</strong> (executables, CLI tools, apps), <strong>databases</strong> (DB URIs, engines, hosts, schemas/tables), <strong>file locations</strong> (paths, directories, drives, globs), and any custom resource, using allow / deny / prompt rules. One switch, <strong>Full Lockdown</strong>, turns the firewall entirely ON and immediately blocks ALL access outside VoidBall so the AI model becomes completely firewalled</li>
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
