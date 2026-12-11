---
library_name: gguf
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
colorFrom: blue
colorTo: indigo
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
- zh
tags:
- gguf
- qwen
- qwen3.8
- reasoning
- coding
- long-context
- apple-silicon
- macos
- local-ai
- conversational
- destiny
---

<p align="center">
  <a href="https://nandai.org">
    <img src="https://huggingface.co/nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF/resolve/main/assets/hf_destiny_banner.png" alt="Destiny Analyst — Qwen3.8-27B GGUF by Nandai Jewels" width="100%" />
  </a>
</p>

# Destiny Analyst — Qwen3.8-27B (GGUF)

**Curated by Nandai Jewels (Victoria, BC, Canada · Apple Team ID `J5BH67967P` · Bundle ID `com.destiny.sovereign`) for [Destiny by Nandai Jewels](https://nandai.org)**  
**Upstream Base Model:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) by **Alibaba Qwen Team**  
**License:** [**Apache License 2.0**](https://huggingface.co/nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF/blob/main/LICENSE) *(`$0` Royalty · Unrestricted Commercial & Enterprise Scale)*  

---

## Try Live in Your Browser (Linux · Windows · macOS) or Download for Apple Silicon

| Platform / Workflow | Direct Access |
|---|---|
| **macOS (`M1` · `M2` · `M3` · `M4`)** | [**Download Destiny for Mac (`288.17 MB` Notarized `.dmg`)**](https://nandai.org/download) · [Apple Silicon GGUF Unified-Memory Calculator](https://nandai.org/tools/gguf-vram-calculator) |
| **Free Browser Engines (No Install / Any OS)** | [1s Live Market & Macro Terminal (`/trade`)](https://nandai.org/trade) · [250M-Paper Citation & DOI Verifier (`/integrity-engine`)](https://nandai.org/integrity-engine) · [Technical & Academic Writing Studio (`/writing-engine`)](https://nandai.org/writing-engine) · [Domain SEO, JSON-LD & `llms.txt` Auditor (`/seo-engine`)](https://nandai.org/seo-engine) · [CycloneDX 1.6 SBOM & Trojan-Source Scanner (`/security-engine`)](https://nandai.org/security-engine) |
| **Peer-Citable CERN Zenodo Benchmark DOIs** | [`10.5281/zenodo.24711716`](https://doi.org/10.5281/zenodo.24711716) · [`10.5281/zenodo.24711718`](https://doi.org/10.5281/zenodo.24711718) · [`10.5281/zenodo.24712377`](https://doi.org/10.5281/zenodo.24712377) · [`10.5281/zenodo.24712381`](https://doi.org/10.5281/zenodo.24712381) · Official X: [`@nandaiorg`](https://x.com/nandaiorg) |

---

## 1. Overview & Apple Silicon Unified Memory Sizing

**Destiny Analyst** is the `27B`-parameter dense analytical, quantitative research, software engineering, and structured-writing specialist in [**Destiny by Nandai Jewels**](https://nandai.org/download) (`com.destiny.sovereign`, `288.17 MB` Notarized DMG) for Apple Silicon Macs with **`24 GB+` and `32 GB+` Unified Memory** (unlocked inside the app with a free Destiny account).

Built on the **`Qwen/Qwen3.8-27B`** dense foundation model (**`27B` active parameters, `64` layers, `262,144`-token (`262K` native) context window extensible up to `1,000,000` (`1M`) tokens**), **Destiny Analyst** delivers high-density factual synthesis, structured code/schema generation, and controllable thinking depth — 100% locally on your Mac (`~399–421 MB` live `Destiny.app` GUI footprint + `MAP_SHARED` `0 B` dirty GGUF weights) under the permissive **Apache License 2.0**.

<p align="center">
  <a href="https://huggingface.co/nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF/resolve/main/assets/m4_pro_throughput_chart.svg">
    <img src="https://huggingface.co/nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF/resolve/main/assets/m4_pro_throughput_chart.png" alt="Apple M4 Pro 24 GB Unified Memory & Decode Throughput Telemetry" width="100%" />
  </a>
</p>

### Supported Workflows in Destiny
- **Quantitative & Sovereign Market Research (`Destiny Trader`):** Analyze SEC EDGAR filings, central bank policy statements (`ECB`, `BoC`, `BoE`, `RBA`, `Fed H.10`), commodity & positioning reports (`CFTC`, `EIA`), and strategy backtest logs alongside Destiny's `1s–30s` live multi-chart studio. *(For informational, charting, and analytical use only. Not investment or financial advice.)*
- **SEO & AEO Autopilot:** Deep semantic content gap analysis, complex multi-entity Schema.org JSON-LD `@graph` authoring, Core Web Vitals remediation plans, and citation-verified scholarly synthesis (`arXiv`, `Crossref`, `OpenAlex`).
- **Instant Minisites & Software Engineering:** Full responsive HTML/CSS/TypeScript component generation, technical documentation hubs, and multi-file code review.
- **Pro Writing, Legal & Enterprise Document Review:** Contract clause comparison, policy redlining, and structured executive briefings with local-only data residency. *(Human review required; not legal or medical advice.)*

> **Modality Scope Disclosure:** While upstream [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) includes vision-language pretraining in Transformers format, this curated GGUF package in **Destiny** is verified for **dense text, quantitative reasoning, structured JSON/schema output, and coding workflows**.

---

## 2. Verified GGUF Artifacts & Cryptographic Checksums

All **Destiny Analyst** artifacts are verified against pinned SHA-256 digests prior to activation:

| File | Quantization Tier | Exact Size (Bytes) | Size (GiB) | Recommended Mac Memory | SHA-256 Checksum |
|---|---|---:|---:|---|---|
| **`Qwen3.8-27B-UD-Q4_K_M.gguf`** | `UD-Q4_K_M` *(Primary Analyst — Canonical R2/Hub Build)* | `16,817,244,384` | `15.66 GiB` | `24 GB+` / `32 GB+` Unified Memory | `5ed60d0af4650a854b1755bd392f9aef4872643dc25a254bc68043fa638392a0` |
| **`Qwen3.8-27B-Q3_K_S.gguf`** | `Q3_K_S` *(Compact 24 GB Tier)* | `12,293,584,032` | `11.45 GiB` | `24 GB` Unified Memory | `d86109171af54d2d1cadd54b7d351f6be5a476aa058e19c65c705e2232ce3ec5` |
| `Qwen3.8-27B-UD-Q6_K.gguf` | `UD-Q6_K` *(Experimental 36 GB+)* | `21,980,441,504` | `20.47 GiB` | `36 GB+` Unified Memory | `6cac55f876015d6d4b94b1656d23f79f424ac9b583652aedf0633dba116576a8` |
| `Qwen3.8-27B-UD-Q6_K_XL.gguf` | `UD-Q6_K_XL` *(Experimental 36 GB+)* | `25,299,061,664` | `23.56 GiB` | `36 GB+` / `48 GB+` Unified Memory | `701d8fa9ed214ab21bfc130cd2a7df19ca89bbef7713e2dfb19f3c63696aa917` |
| `Qwen3.8-27B-Q8_0.gguf` | `Q8_0` *(Experimental 48 GB+)* | `29,047,086,048` | `27.05 GiB` | `48 GB+` / `64 GB+` Unified Memory | `a680f44a06920e5d689774823782006aa3acc8db95750323373b24139b67e348` |

- **Live Verified CDN Mirror Endpoints ([`https://models.nandai.org/v1/models-manifest.json`](https://models.nandai.org/v1/models-manifest.json), `HTTP 200`):**
  - `https://models.nandai.org/v1/weights/llm/Qwen3.8-27B-UD-Q4_K_M.gguf` *(`16,817,244,384` B · SHA-256 `5ed60d0af4650a854b1755bd392f9aef4872643dc25a254bc68043fa638392a0`)*
  - `https://models.nandai.org/v1/weights/llm/Qwen3.8-27B-Q3_K_S.gguf` *(`12,293,584,032` B · SHA-256 `d86109171af54d2d1cadd54b7d351f6be5a476aa058e19c65c705e2232ce3ec5`)*
- **Upstream GGUF Provenance & Alternate Revision Note:** [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) matches `UD-Q6_K` (`6cac55f8...`), `UD-Q6_K_XL` (`701d8fa9...`), and `Q8_0` (`a680f44a...`) byte-for-byte; note that [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) also publishes a repacked `Qwen3.8-27B-UD-Q4_K_M.gguf` LFS revision at `16,564,259,744` bytes (`15.43 GiB`) with SHA-256 `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529` (use `models.nandai.org` or `nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF` when verifying against Destiny's pinned `16,817,244,384`-byte `5ed60d0af4650a85...` manifest digest). High-memory `Q6` and `Q8` tiers are clearly labeled **`Experimental (36 GB+ / 48 GB+)`** inside the Destiny Model Manager.

---

## 3. Upstream Architecture Summary

Per the Alibaba Qwen Team's published [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) specification:

| Property | Specification |
|---|---|
| **Model Developer** | Alibaba Qwen Team |
| **Parameters** | `27B` dense (`5,120` hidden dimension, `17,408` intermediate FFN dimension) |
| **Layers & Hybrid Attention** | `64` layers (`16 × [3 × Gated DeltaNet + 1 × Gated Attention]`) |
| **Vocabulary Size** | `248,320` (padded) |
| **Context Window** | `262,144` (**`262K native`**); extensible up to `1,000,000` (`1M`) tokens |

---

## 4. Quick Start & Checksum Verification

### Option A — Run in Destiny for macOS (`24 GB+` / `32 GB+` Apple Silicon)
1. Install **Destiny by Nandai Jewels** (`com.destiny.sovereign`, `288,166,409` B Notarized DMG, SHA-256 `2c09c6616f488bb8352d90e7c6ec5e08aa7a61cbc7f0afaf5f2d83811147c78f`, Team ID `J5BH67967P`, Notary `061034ed-bc81-4475-aa2f-f089a5006b59`) from [**https://nandai.org/download**](https://nandai.org/download).
2. Sign in with a free Destiny account and select **Destiny Analyst** in the model selector.

### Option B — Download via Hugging Face CLI (`hf`) & Verify SHA-256
```bash
# Download the primary UD-Q4_K_M GGUF weight
hf download nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf --local-dir ./models

# Verify exact SHA-256 checksum
echo "5ed60d0af4650a854b1755bd392f9aef4872643dc25a254bc68043fa638392a0  ./models/Qwen3.8-27B-UD-Q4_K_M.gguf" | shasum -a 256 -c -
```

---

## 5. License & Enterprise Commercial Compliance (`Apache-2.0`)

**Destiny Analyst (`Qwen3.8-27B`)** is licensed under the [**Apache License, Version 2.0**](https://huggingface.co/nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF/blob/main/LICENSE) (`$0` royalty, permissive commercial, academic, and enterprise deployment with zero annual revenue caps).

- Retain [`LICENSE`](https://huggingface.co/nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF/blob/main/LICENSE) and [`NOTICE`](https://huggingface.co/nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF/blob/main/NOTICE) when redistributing weights or derivative packages.
- Ideal default analytical model inside **Destiny** for commercial organizations of all sizes, including teams above the `$10M` revenue threshold of `LFM Open License v1.0`.

---

## 6. Known Limitations & Advisory Disclaimers

- **Hardware Sizing:** Because `Qwen3.8-27B` is a `27B` dense model (every parameter active per token), `16 GB` Macs should prefer [**Destiny Swift (`LFM2-8B-A1B`, `78.62 tok/s` single / `93.37 tok/s` 8-stream on M4 Pro)**](https://huggingface.co/nandai-org/Destiny-Swift-LFM2-8B-A1B-GGUF); `24 GB` Macs should use `Q3_K_S` or `UD-Q4_K_M` with moderate context windows; `32 GB+` Macs unlock sustained `262K native` long-context multitasking.
- **Professional Disclaimer:** Model outputs may contain errors or omissions and are provided `"AS IS"` without warranty. **Not investment, financial, legal, or medical advice; qualified human review is required.**

---

## 7. Upstream Citation & Contact

```bibtex
@misc{qwen38,
    title  = {{Qwen3.8-Max}: A New Bar for Coding and Cowork},
    url    = {https://qwen.ai/blog?id=qwen3.8},
    author = {{Qwen Team}},
    month  = {August},
    year   = {2026}
}
```

- **Upstream Model Creator:** Alibaba Qwen Team — [`https://huggingface.co/Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)
- **CERN Zenodo Benchmark & Supply-Chain DOI (`CC-BY-4.0`):** [`10.5281/zenodo.24642737`](https://doi.org/10.5281/zenodo.24642737) · **Open Verifier (`MIT`):** [`https://nandai.org/src/destiny/`](https://nandai.org/src/destiny/)
- **Curated Package Publisher:** **Nandai Jewels** (Victoria, BC, Canada · `https://nandai.org` · X [`@nandaiorg`](https://x.com/nandaiorg) · `research@nandai.org` · `legal@nandai.org`)

---

## 8. Complete Destiny Open-Weights, Apple Silicon & Verification Mesh (`42.30 GB` GGUF · `106`-Tool MIT MCP · `12` Dozen Hooks · `90`-Tab Space · DOI)

- **Download Destiny 2.0 for Mac (`288.17 MB` Notarized `.dmg`):** [**Direct `.dmg` (`v2.0.0` SHA-256 Verified)**](https://nandai.org/download) · [**Official Download Mirror (`nandai.org/download`)**](https://nandai.org/download) · **`1080p60` Live-App Video Tutorials:** [`nandai.org/tutorials`](https://nandai.org/tutorials)
- **Sibling Open-Weight Mirrors & Local Model Cards (`42.30 GB` total):** [`Destiny-Swift-LFM2-8B-A1B-GGUF`](https://huggingface.co/nandai-org/Destiny-Swift-LFM2-8B-A1B-GGUF) (`8.87 GB` · [Model Card](https://nandai.org/models/destiny-swift-lfm2-8b-a1b)) · [`Destiny-Pro-Thinker-Inkling-2-Mini-GGUF`](https://huggingface.co/nandai-org/Destiny-Pro-Thinker-Inkling-2-Mini-GGUF) (`16.61 GB` · [Model Card](https://nandai.org/models/destiny-pro-thinker-reasoning)) · [`Destiny-Analyst-Qwen3.8-27B-GGUF`](https://huggingface.co/nandai-org/Destiny-Analyst-Qwen3.8-27B-GGUF) (`16.82 GB` · [Model Card](https://nandai.org/models/destiny-analyst-long-context)) · [All `8` Local/Voice/BYOK Models (`nandai.org/models`)](https://nandai.org/models)
- **Apple Silicon `8 GB`–`192 GB` Hardware & GGUF Integration Guides:** [`Hugging Face GGUF & Unified Memory Integration`](https://nandai.org/integrations/huggingface-gguf-unified-memory) · [`Apple Silicon Chassis Sizing Hub (8 GB Air to 192 GB Studio)`](https://nandai.org/apple-silicon)
- **Reproducible M4 Pro Benchmark, Sizing, Security, Workflows & Models Dataset (`CC-BY-4.0` · `v5.8` · `48` Splits):** [`nandai-org/Destiny-M4-Pro-Hardware-Benchmarks`](https://huggingface.co/datasets/nandai-org/Destiny-M4-Pro-Hardware-Benchmarks) (`48` CC-BY-4.0 splits covering Apple Silicon `8 GB–192 GB` UMA, all `106` MIT MCP tools, `12/12` pre-commit hooks, DevContainer, `llms.txt`, Compose & `.env` audits anchored in CERN Zenodo DOI [`10.5281/zenodo.24642737`](https://doi.org/10.5281/zenodo.24642737))
- **Interactive `90`-Tab Verification Space (`0` Bytes Uploaded):** [`Destiny-Apple-Silicon-Workspace`](https://huggingface.co/spaces/nandai-org/Destiny-Apple-Silicon-Workspace) (`?tab=uma|cite|unicode|mcp|sbom|headers|c2pa|aeo|cicd|quant`) — Unified Memory (`tok/s` + wired pool), BibTeX/DOI verifier, Trojan Source/Plane-14/ReDoS scanner, MCP config auditor (`mcpServers` & Zed `context_servers`), EU CRA SBOM auditor, HTTP CSP/HSTS grader, C2PA `JUMBF` + SHA-256, `llms.txt` & JSON-LD `@graph`, GitHub Actions & Sparkle `appcast.xml`, plus VaR/CVaR tail-risk & STEP/STL/GLB CAD inspector
- **Official MCP Registry & Verified Directory:** [`io.github.karany97/destiny@2.0.0`](https://registry.modelcontextprotocol.io/v0/servers?search=io.github.karany97/destiny) · [`SaaSHub — Nandai Destiny (✓ Verified)`](https://www.saashub.com/nandai-destiny)
- **`106`-Tool MIT MCP Server (`12` Dozen Pre-Commit Hooks), CLI, Client Setups & Composite Action (`nandai.org/src/destiny/`, pure Python `>=3.10` `stdio`):**
  - Run all `106` zero-upload tools locally (`apple_silicon_vram_calc`, `estimate_apple_silicon_tok_per_sec`, `recommend_apple_silicon_tier_matrix`, `list_destiny_models`, `verify_destiny_release`, `query_apple_silicon_benchmarks`, `search_destiny_docs`, `inspect_c2pa_or_sha256`, `inspect_c2pa_provenance_boxes`, `audit_local_cyclonedx_sbom`, `verify_citation_identifiers`, `scan_unicode_trojan_and_redos`, `audit_mcp_config_security`, `audit_http_security_headers`, `audit_llms_txt_readiness`, `audit_jsonld_schema_graph`, `audit_github_actions_security`, `audit_sparkle_appcast_provenance`, `compute_portfolio_tail_risk`, `inspect_cad_step_stl_glb`) via `brew tap karany97/destiny https://nandai.org/git/homebrew-destiny.git && brew install destiny-verify`, `scoop install destiny-verify`, `nix run git+https://nandai.org/git/destiny.git -- self-test`, `Zed` / `Claude Desktop` / `Cursor` / `Obsidian` / `Neovim` / `Raycast` / `Alfred`, or `https://nandai.org/src/destiny/action.yml`
  - Machine discovery: [`https://nandai.org/.well-known/mcp.json`](https://nandai.org/.well-known/mcp.json) (`106` tools) · TensorBlock listing: [`tensorblock.co`](https://tensorblock.co/mcp/servers/github-karany97-destiny-1b8c3838)
- **Community Discussions & FAQ:** [`HF Space Discussions`](https://huggingface.co/spaces/nandai-org/Destiny-Apple-Silicon-Workspace/discussions) · [`Hugging Face Org Hub`](https://huggingface.co/nandai-org)
