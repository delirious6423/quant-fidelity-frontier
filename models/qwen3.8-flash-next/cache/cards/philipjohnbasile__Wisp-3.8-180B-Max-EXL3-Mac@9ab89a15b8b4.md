---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
- nace-ai/Qwen3.8-Flash-Next-MLX-4bit
- beamster/Qwen3.8-Flash-Next-Sushi-2.6bpw
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- apple-silicon
- exl3
- mixture-of-experts
- kapitsa
- wisp
- wisp-family
- coding-agent
---

<!-- Wisp family shared Fieldbook cover -->
<div id="wisp-cover" style="box-sizing:border-box;background:#f4f1e8;color:#263f32;border:1px solid #bcc8ae;border-top:5px solid #263f32;border-radius:8px;padding:clamp(16px,3vw,30px);margin:0 0 12px;">
<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px 16px;padding-bottom:12px;margin-bottom:20px;border-bottom:1px solid #bcc8ae;font-size:12px;">
<a href="https://huggingface.co/collections/philipjohnbasile/the-wisp-family-fieldbook-series-6b046d3efc921b5ab45b42f5" style="font-weight:700;color:#263f32;text-decoration:underline;text-underline-offset:3px;">The Wisp Fieldbook</a>
<span style="color:#963550;font-weight:700;">EXL3 + Kapitsa</span>
</div>
<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:14px 18px;">
<div style="flex:1 1 245px;min-width:0;">
<h1 id="wisp-38-max" style="font-family:Georgia,serif;color:#263f32;border:0;letter-spacing:-0.045em;font-size:clamp(38px,5.4vw,67px);line-height:0.99;font-weight:400;margin:0 0 14px;padding:0;">Wisp 3.8<br/><em style="color:#963550;">Max</em></h1>
<p style="font-family:Georgia,serif;font-size:19px;line-height:1.35;color:#263f32;margin:0 0 8px;">A 180B coding model built to run on your Mac.</p>
<p style="font-size:13.5px;line-height:1.55;color:#50614e;margin:0;">The 180B agent runs on bundled Kapitsa alongside the 1.5B Wisp Coder Pro editor. The figures below describe the original agent-only run on a 128 GiB M5 Max.</p>
</div>
<div style="flex:0 1 180px;min-width:120px;box-sizing:border-box;">
<img src="https://huggingface.co/philipjohnbasile/Wisp-3.8-180B-Max-EXL3-Mac/resolve/856e638f0e886e6c9bf53f0c85484173e07f494f/assets/wisp-3-fieldbook.jpg" alt="" style="display:block;width:100%;max-width:220px;height:auto;margin:0 auto;border-radius:5px;" />
</div>
</div>
<div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px 15px;margin:17px 0;font-size:12px;" aria-label="Model resources">
<a href="#quickstart" style="display:inline-block;background:#263f32;color:#fffdf5;padding:9px 15px;border-radius:4px;font-weight:700;text-decoration:none;">Quickstart</a>
<a href="#measured-results" style="color:#263f32;text-decoration:underline;text-underline-offset:3px;">Measured results</a>
<a href="#qwen4-benchmarks" style="color:#263f32;text-decoration:underline;text-underline-offset:3px;">Qwen4 benchmarks</a>
<a href="#inside-the-package" style="color:#263f32;text-decoration:underline;text-underline-offset:3px;">Package</a>
<a href="https://huggingface.co/collections/philipjohnbasile/the-wisp-family-fieldbook-series-6b046d3efc921b5ab45b42f5" style="color:#263f32;text-decoration:underline;text-underline-offset:3px;">Wisp family</a>
</div>
<div style="display:flex;flex-wrap:wrap;gap:8px;padding-top:14px;border-top:1px solid #bcc8ae;">
<div style="flex:1 1 115px;min-width:104px;padding:12px 12px 10px;background:#fcfaf4;border:1px solid #bcc8ae;border-top:3px solid #963550;border-radius:5px;"><strong style="display:block;font-family:Georgia,serif;font-size:clamp(20px,3vw,29px);font-weight:400;color:#263f32;line-height:1.1;">82.55 tok/s</strong><span style="display:block;margin-top:5px;font-size:11px;line-height:1.4;color:#50614e;">Median native decode</span></div>
<div style="flex:1 1 115px;min-width:104px;padding:12px 12px 10px;background:#fcfaf4;border:1px solid #bcc8ae;border-top:3px solid #963550;border-radius:5px;"><strong style="display:block;font-family:Georgia,serif;font-size:clamp(20px,3vw,29px);font-weight:400;color:#263f32;line-height:1.1;">49.89 GiB</strong><span style="display:block;margin-top:5px;font-size:11px;line-height:1.4;color:#50614e;">Peak process RSS</span></div>
<div style="flex:1 1 115px;min-width:104px;padding:12px 12px 10px;background:#fcfaf4;border:1px solid #bcc8ae;border-top:3px solid #963550;border-radius:5px;"><strong style="display:block;font-family:Georgia,serif;font-size:clamp(20px,3vw,29px);font-weight:400;color:#263f32;line-height:1.1;">0 MiB</strong><span style="display:block;margin-top:5px;font-size:11px;line-height:1.4;color:#50614e;">Observed swap growth</span></div>
<div style="flex:1 1 115px;min-width:104px;padding:12px 12px 10px;background:#fcfaf4;border:1px solid #bcc8ae;border-top:3px solid #963550;border-radius:5px;"><strong style="display:block;font-family:Georgia,serif;font-size:clamp(20px,3vw,29px);font-weight:400;color:#263f32;line-height:1.1;">5 of 9</strong><span style="display:block;margin-top:5px;font-size:11px;line-height:1.4;color:#50614e;">Development repairs passed</span></div>
</div>
</div>

## Quickstart

The measured setup was an Apple M5 Max with 40 GPU cores and **128 GiB** of unified memory on macOS 27.2.1. Allow about **82 GB** for the download plus space for macOS and the runtime cache. The first launch can take extra time while Metal shaders compile.

Download the current paired package into a fresh directory and verify its checksums. For a reproducible install, replace `main` with the commit shown in Files and versions. Python 3.12 on Apple Silicon was used for the editor dependency check.

```sh
hf download philipjohnbasile/Wisp-3.8-180B-Max-EXL3-Mac \
  --revision main \
  --local-dir Wisp-3.8-180B-Max-EXL3-Mac
cd Wisp-3.8-180B-Max-EXL3-Mac
shasum -a 256 -c SHA256SUMS
chmod +x runtime/kapitsa
python3.12 -m venv ../wisp-max-env
../wisp-max-env/bin/python -m pip install -r reflex/requirements.txt
export WISP_PYTHON="$PWD/../wisp-max-env/bin/python"
sh serve.sh
```

Wait for the paired ready message. The agent answers chat on port 8080. Wisp Coder Pro 8-bit and its EAGLE3 drafter serve editor completions through the Ripple proxy at `http://127.0.0.1:8240/v1/fim/completions`. Set `WISP_REFLEX_PORT` to change the editor port. The launcher reserves the following port for its backend. In another terminal, send a request to its local Chat Completions endpoint.

```sh
model_id=$(curl -fsS http://127.0.0.1:8080/v1/models |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model_id\",\"messages\":[{\"role\":\"user\",\"content\":\"Give one example of a Python list comprehension.\"}],\"max_tokens\":128,\"temperature\":0}"
```

Set `WISP_PORT=8090` before `sh serve.sh` to change the port. Use `sh serve.sh --print-config` to inspect the launch configuration without loading weights. `WISP_CACHE_DIR` changes the per-model Kapitsa cache location. KFlash keeps adaptive state independently of the disabled prefix disk cache, so cache state can change timing.

To request an editor completion, send the text before and after the cursor to the editor endpoint.

```sh
curl -fsS http://127.0.0.1:8240/v1/fim/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Wisp-2.1-1.5B-Pro","prefix":"def square(x):\n    return ","suffix":"\n","max_tokens":8,"temperature":0}'
```

On the 128 GiB M5 Max, the default launcher completed overlapping agent chat and editor requests. The Ripple flag activated during editor generation and cleared afterwards. This check used ordinary prompts and recorded zero swap growth. Smaller Macs and editor latency under sustained load require separate measurements.

## Qwen Code

With the server running, open your repository and connect Qwen Code **0.29.3**. The client requires Node.js 22 or newer and uses `local` as a placeholder API key. [Qwen Code authentication](https://github.com/QwenLM/qwen-code/blob/eec27c5d01c76665b6d712d5e3f3cf213d083672/docs/users/configuration/auth.md)

```sh
model_id=$(curl -fsS http://127.0.0.1:8080/v1/models |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
OPENAI_WIRE_API=chat-completions npx --yes --package=@qwen-code/qwen-code@0.29.3 qwen \
  --auth-type openai --openai-base-url http://127.0.0.1:8080/v1 \
  --openai-api-key local --model "$model_id"
```

## Measured results

These measurements used the original agent-only configuration. The paired configuration requires its own speed, latency and memory measurements.

**Five of nine** code repairs passed on the development panel at medium reasoning effort and a 180-second cap per task. The run used one slot, a configured 65,536-token context, two-token native MTP speculation, and bounded reads for the n-gram table.

| Measurement | Result | Scope |
| --- | ---: | --- |
| Native decode | **82.55 tok/s** | Median across 194 Kapitsa requests, measured after prefill |
| Client-observed endpoint rate | **68.16 tok/s** | Median of nine task-level medians, including prefill and the HTTP round trip |
| Peak process RSS | **49.891 GiB** | Measured on a physical 128 GiB M5 Max |
| Host swap growth | **0 MiB** | 1,540 whole-run monitoring intervals at normal memory pressure |

The process peak cleared the historical **54 GiB RSS screen** on the 128 GiB host. The engine’s configured allocation budget was **54 decimal GB**. Physical 64 GiB and 96 GiB Mac fit, filled-context quality, and broader coding performance remain to be measured. [Evaluated release](https://huggingface.co/philipjohnbasile/Wisp-3.8-180B-Max-EXL3-Mac/tree/8c37c609f13344b2cc784ced292a553b2e5179d6) · [Measurement manifest](release-manifest.json)

## Qwen4 benchmarks

Qwen published these coding scores for **Qwen4-35B-A3B**. A matched Wisp 3.8 Max result is pending on each listed panel. The 5/9 result above came from a separate Wisp development panel. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/README.md#benchmark-results) · [Qwen’s benchmark chart](https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png)

| Coding benchmark | Qwen4-35B-A3B · Qwen-reported | Wisp 3.8 Max · matched result |
| --- | ---: | --- |
| DeepSWE v1.1 | 61.8 | Pending. One original task is staged. |
| Terminal Bench 4.1 | 21.2 | Pending |
| FrontierCode-AA 2.0 | 16.1 | Scored task set is private |
| NL2Repo | 51.7 | Pending |

The first live DeepSWE trial uses the original FastAPI repair and grader with Max on Kapitsa. A one-task result will be marked as a subset. [DeepSWE v1.1](https://deepswe.datacurve.ai/blog/deepswe-v1-1)

## Inside the package

Qwen trained the original **Qwen3.8-Flash-Next**. This release combines Nace AI’s dense conversion with beamster’s routed projections and n-gram table and adds a bundled Kapitsa serving path. [Original Qwen model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) · [Conversion credits and pinned revisions](NOTICE.md)

| Component | Format and role |
| --- | --- |
| Routed experts | **2.6 bits per weight** EXL3 projections across 147 shards |
| Dense weights | Mixed affine precision across three shards |
| N-gram embedding table | **32.00 GB** on disk. Kapitsa reads it on demand into an **8 GiB** page pool. |
| Serving | Bundled arm64 Kapitsa binary and source snapshot, with a loopback OpenAI-compatible endpoint |

The model weights are distributed under **Qwen Community License 1.0**. The package includes runtime notices and the SHA-256 inventory for the weights, tokenizer, template, n-gram table, binary, and source snapshot. [Model license](LICENSE) · [Release manifest](release-manifest.json) · [Runtime notices](runtime/THIRD_PARTY_NOTICES)

## Build the runtime

The included arm64 binary has an ad-hoc signature. To compile locally, install Xcode Command Line Tools and CMake 3.24 or newer. The source preparation step checks the Wisp-modified files and reconstructs the build inputs in a fresh directory.

```sh
mkdir -p runtime/build-source
tar -xzf runtime/kapitsa-source.tar.gz -C runtime/build-source
python3 runtime/build-source/kapitsa/prepare_build.py runtime/build-source/input
cmake -S runtime/build-source/input -B runtime/build-source/build -DCMAKE_BUILD_TYPE=Release -DKAPITSA_GIT=4f3ec6b
cmake --build runtime/build-source/build --target kapitsa -j 1
WISP_RUNTIME="$PWD/runtime/build-source/build/kapitsa" sh serve.sh
```

[The Wisp Family · Fieldbook Series](https://huggingface.co/collections/philipjohnbasile/the-wisp-family-fieldbook-series-6b046d3efc921b5ab45b42f5)
