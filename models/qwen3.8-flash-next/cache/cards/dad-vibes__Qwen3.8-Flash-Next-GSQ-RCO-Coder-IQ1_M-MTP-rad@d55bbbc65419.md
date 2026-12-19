---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- radiance
- brilliance
- qwen
- moe
- code
- vision
- gsq
- rco
- expert-pruning
- mixed-precision
- speculative-decoding
- mtp
- amd
- rdna4
- windows
---

# Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M · Radiance with MTP

A **57.21 GiB** Radiance conversion of [ISTA-DASLab’s coding-focused Qwen3.8-Flash-Next](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43). It includes the **multi-token prediction (MTP) head**, BF16 vision projector, tokenizer and chat template. Download the six parts and join them into one `.rad`. That file contains everything the runtime needs from the model.

**Check your runtime before downloading.** This pack requires the `qwen4exp_gguf` architecture and `q4g_kernels` from [zzpanic’s gguf-on-radiance](https://github.com/zzpanic/gguf-on-radiance/releases/tag/v0.1.1). The Windows tests used an experimental [Brilliance](https://github.com/adamczhang/Brilliance) build. The public **2026.12.18 Hotfix and r2 builds predate this plugin**. For llama.cpp or another GGUF runtime, use the [original GGUF files](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF).

## What’s in this pack

| Property | Value |
|---|---|
| Joined filename | `qwen3.8-flash-next-coder-iq1_m.rad` |
| Size | 61,433,487,360 bytes (57.21 GiB) |
| Container | Little-endian RAD2, `qwen4exp` architecture, 26,997 tensor entries |
| Text model | 48 layers, hidden size 2,560, vocabulary of 248,320 tokens |
| Expert routing | 256 routed experts per layer, 10 selected per token |
| Vision | Integrated BF16 projector, 27-layer vision encoder |
| Drafting | Integrated Flash-Next IQR-V4 head, tested at one draft token per step |
| Context | 262,144 tokens in model metadata, 32,768 configured for the Windows check |
| Tested hardware | One 32 GiB AMD Radeon AI PRO R9700 (gfx1201) |
| Licence | [Qwen Community License 1.0](./LICENSE) |

ISTA-DASLab used RCO to prune half of the original 512 routed experts per layer and GSQ for mixed-precision quantization. **IQ1_M is the source variant name.** Tensor formats vary across the model. The importer preserves the source quantized blocks and rearranges them for the runtime. The finished container reports 24,879 GGUF-imported entries covering 53.48 GiB. There was no additional training or fine-tuning for this conversion.

The draft head comes from [StillDeadcode’s IQR-V4 model](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/tree/679c943216e5a33da5f458b5da378586219e874b). The packer reused 1,039 quantized tensors out of 1,053 head tensors and adjusted the plain BF16 normalization gains for the GGUF architecture. **You do not need the donor or a separate projector to serve this pack.**

## Download and verify

Allow **at least 115 GiB free** while the six parts and joined file coexist, plus space for the runtime and filesystem overhead. The first five parts are 10 GiB each. The sixth is 7,746,396,160 bytes. The [checksum manifest](./SHA256SUMS) covers all six parts and the complete file.

**SHA-256 of the joined file**

~~~text
850bf2c9274fe8a93fd25786084c9685dba9474228a81515d5f6de5165e47743
~~~

### Option A · Brilliance on Windows

From the root of a compatible extracted package, run the following in PowerShell. Change the destination to a local drive with enough space. This pins the [original weight revision](https://huggingface.co/dad-vibes/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-MTP-rad/tree/0556a75823585f2bf0183d5d4a0ed29a31441d4a).

~~~powershell
$repo = 'dad-vibes/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-MTP-rad'
$rev = '0556a75823585f2bf0183d5d4a0ed29a31441d4a'
$dir = 'D:\Models\Flash-Next-Coder'
$file = 'qwen3.8-flash-next-coder-iq1_m.rad'
.\libexec\brilliance\hfget.ps1 $repo $dir $rev $file -Plan
~~~

Review the plan, then remove `-Plan` to fetch, verify and join the parts. The helper removes the parts after checking the completed file unless you add `-KeepParts`. The joined file stays in `$dir`.

### Option B · Hugging Face CLI and Python

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) installed, run this in a fresh directory. This retrieves the model, checksums, original card and licence. You can also download the six parts and `SHA256SUMS` manually from **Files and versions**.

~~~shell
hf download dad-vibes/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-MTP-rad --revision 0556a75823585f2bf0183d5d4a0ed29a31441d4a --local-dir .
~~~

Save the following as `join.py` in that directory and run `python join.py` with Python 3.11 or newer. It checks each part while copying, verifies the joined size and digest, and leaves the parts in place. If interrupted, inspect the incomplete file before starting over.

~~~python
from pathlib import Path
import hashlib

name = "qwen3.8-flash-next-coder-iq1_m.rad"
expected = "850bf2c9274fe8a93fd25786084c9685dba9474228a81515d5f6de5165e47743"
checks = {}
for line in Path("SHA256SUMS").read_text(encoding="ascii").splitlines():
    digest, path = line.split()
    checks[path] = digest

target = Path(name)
if checks.get(name) != expected or target.exists():
    raise SystemExit("Check the manifest or existing output")
temp = Path(name + ".incomplete")
full = hashlib.sha256()
with temp.open("xb") as out:
    for i in range(6):
        part = Path(f"{name}.part-{i:02d}")
        digest = hashlib.sha256()
        with part.open("rb") as src:
            while block := src.read(8 << 20):
                digest.update(block)
                full.update(block)
                out.write(block)
        if digest.hexdigest() != checks.get(part.name):
            raise SystemExit(f"Incorrect hash for {part}")
if full.hexdigest() != expected or temp.stat().st_size != 61433487360:
    raise SystemExit("Joined file did not verify")
if target.exists():
    raise SystemExit("Output appeared during assembly")
temp.rename(target)
print("Verified", target, full.hexdigest())
~~~

## Run locally on Windows

The tested Brilliance package includes `profiles\experimental\flashnext-coder-gguf-1card.yaml`. From its root, substitute the actual joined path and the **PCI bus number** of your GPU. The example binds only to loopback with API authentication disabled. Use it on a trusted local machine.

~~~powershell
$model = 'D:\Models\Flash-Next-Coder\qwen3.8-flash-next-coder-iq1_m.rad'
.\serve.ps1 experimental/flashnext-coder-gguf-1card -Model $model -Bus 3 -Listen 127.0.0.1 -Port 8000 -ApiKey off
~~~

Check the startup log for `qwen4exp_gguf`, `q4g_kernels` and `speculation: 'mtp' drafts 1 token`. The launcher enables draft reranking. With a sampled request the log should also report `MTP coupled LIVE`.

### Try a coding prompt

In a second PowerShell session, send a request to the local OpenAI-compatible endpoint.

~~~powershell
$body = @{
    model = 'qwen3.8-flash-next-coder'
    messages = @(@{
        role = 'user'
        content = 'Write just a Python function named add(a, b) that returns the sum of its two arguments. No markdown, no examples, no comments.'
    })
    temperature = 0
    max_tokens = 256
    stream = $false
    chat_template_kwargs = @{enable_thinking = $false}
} | ConvertTo-Json -Depth 6
$r = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/v1/chat/completions' -ContentType 'application/json' -Body $body
$r.choices[0].message.content
$r.timings | Select-Object draft_n, draft_n_accepted
~~~

The greedy check returned the following with drafting enabled and disabled.

~~~python
def add(a, b):
    return a + b
~~~

### How it fits on one card

The preset uses one sequence, a 32,768-token context, int8 KV, a 512-token batch limit and an 8 GiB host pool. It keeps the n-gram table on disk and the vision tower in host RAM. The runtime places experts across VRAM and pinned host memory. In the tested MTP run, 23.34 GiB of routed experts occupied VRAM and 1.29 GiB occupied the pinned pool at startup.

Use a fast local SSD and leave host RAM free for the runtime, file cache and operating system. The 8 GiB pool is only one part of host memory use. Disk access, PCIe bandwidth, other GPU users and the context configuration can all affect performance and fit.

The tested profile sets `num-speculative-tokens: 1` and `draft-coupling: on`. To compare plain decoding, set `num-speculative-tokens: 0` and `draft-coupling: off` in a local copy of the profile. Keep the architecture and kernel selection intact. Coupled sampling can yield a different sequence at the same seed.

## Validation and limits

Windows validation used a Brilliance development build based on Radiance 2.10.1, ABI 51, with one R9700 at a −20% power limit, −20 mV voltage offset and 2518 MHz VRAM. The checks used the final file identified by the SHA-256 above.

| Short functional check | Observed result |
|---|---|
| Greedy Python generation | Identical function with MTP on and off. With MTP, 6 of 6 proposals accepted. |
| Sampled counting at temperature 1.0 | Correct sequence from 1 through 20, 34 of 35 proposals accepted. |
| Structured tool call | One `get_weather` call with `{"city":"Paris"}`, 12 of 13 proposals accepted. No tool executed. |
| Image input | Correctly identified separate red and blue 336 × 336 images. |
| Text after the images | Answered `102` for 17 × 6. |
| Memory and shutdown | Highest sampled VRAM was 29.67 GiB with MTP and 27.72 GiB without it. Both servers exited cleanly. |

These short prompts establish that the pack loads, drafts tokens and handles basic text, tools and images on the tested setup. They do **not** measure general acceptance rate, coding quality, sustained throughput or an MTP speedup. No full-length context, multi-GPU, video, smaller-card or Linux qualification was performed for this file. The source authors’ benchmark scores apply to their own evaluations.

Use the model for local coding assistance, structured tool requests and image-assisted tasks. Review generated code and tool arguments before executing them. Keep credentials and private data out of untrusted prompts. The model can invent APIs, produce insecure code, misread images or repeat itself.

### Troubleshooting

- **Unknown architecture or missing kernel.** Check for the experimental Coder profile and both plugin names above. Older packages can recognize RAD2 while lacking the kernels this file requires.
- **Invalid model header.** Point `-Model` at the verified joined `.rad`. A numbered part cannot be served alone.
- **No draft proposals.** Check the one-token MTP setting and startup log. Very short replies can finish before a draft is useful.
- **Insufficient memory.** Close other GPU workloads, check available host memory and start with one sequence. A smaller context or disabled drafting can reduce memory use. Other configurations need separate validation.

## Provenance and credits

| Component | Source |
|---|---|
| Base model and terms | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by Qwen |
| Pruning, quantization and vision | [ISTA-DASLab GSQ-RCO Coder GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43), both `IQ1_M` shards and `mmproj-Qwen3.8-Flash-Next-BF16.gguf` |
| MTP head | [StillDeadcode Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/tree/679c943216e5a33da5f458b5da378586219e874b), `qwen3.8-next-flash-iqr-v4.rad` |
| Packing method and kernels | [zzpanic/gguf-on-radiance v0.1.1](https://github.com/zzpanic/gguf-on-radiance/tree/621c09f1c4c5efcd3fb9c84874faab1214d135af) |
| Format and Windows integration | [Radiance](https://codeberg.org/StillDeadcode/radiance) and [Brilliance](https://github.com/adamczhang/Brilliance) |
| Conversion and validation | [dad-vibes](https://huggingface.co/dad-vibes) |

The conversion ran on the Windows CPU backend with HIP hidden. The final creator field identifies the source and MTP donor. The full conversion can use substantial host memory due to mapped files. Serving this prebuilt file skips that step.

For the compression methods, see [GSQ, Dadgarnia et al.](https://arxiv.org/abs/2604.18556) and [RCO, Helcig and Alistarh](https://arxiv.org/abs/2605.00649). Credit the original model and compression authors when using this derivative.

## Licence

Copyright © 2026 Qwen. This model is distributed under the [Qwen Community License 1.0](./LICENSE). The [source card’s licence section](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/blob/bba88856f8c3c0c9e40e45f82d05e228b814ac43/README.md#license) states that the weights inherit the base model’s licence. The included text matches the [base model licence](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE).

Retain the copyright and permission notices when redistributing. Review the licence’s prominent naming requirement for large commercial products and its separate licensing conditions for Model as a Service and AI Work Assistant businesses, including the internal-use exception. The full licence governs use and redistribution.
