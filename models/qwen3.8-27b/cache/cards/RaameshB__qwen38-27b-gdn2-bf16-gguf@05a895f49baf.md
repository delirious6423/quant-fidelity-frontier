---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- gguf
- bf16
- gdn2
- vllm
---
# Qwen3.8-27B GDN-2 BF16 GGUF

This is a **60.1 GiB, unquantized BF16 GGUF** built from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. All 48 linear-attention layers use separate dense erase, write, and decay projections. They were initialized from the stock GDN-1 projections; this is **not** a trained GDN-2 checkpoint. All 144 expanded gate tensors were checked bit-for-bit against the expected expansion.

**This file requires the bundled NVIDIA patch and custom loader for vLLM 0.34.0.** Stock vLLM's GGUF plugin and stock llama.cpp do not run this GDN-2 model. The loader uses the original Qwen config and tokenizer sidecars in addition to the GGUF weights. Despite the release name, the upstream config declares `Qwen3_5ForConditionalGeneration`.

## Run on Hugging Face Jobs

The GGUF and its setup files are **public and ungated**. No token is needed to download them, and no token is passed into the job. You and your teammate each need to sign in to the HF CLI to **submit and pay for Jobs** under your own account or an authorized organization.

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli), then run the following from your terminal. All GPU work takes place on HF Jobs; no local Docker or GPU setup is required.

```bash
hf auth login

run_gdn2_job() {
  hf jobs run --detach --name qwen38-gdn2-bf16 \
    --flavor a100-large --timeout 30m --attempts 1 "$@" -- \
    pytorch/pytorch:2.14.0-cuda13.0-cudnn9-devel bash -lc '
      set -e
      python -m venv --system-site-packages --without-pip /tmp/vllm-venv
      export PATH="/tmp/vllm-venv/bin:$PATH"
      export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
      python -m pip install vllm==0.34.0 gguf==0.19.0
      python -m pip install --no-deps "https://codeload.github.com/fla-org/flash-linear-attention/zip/cb596f052927829cc835413f7a825c7e742b9692"
      python -c "from urllib.request import urlretrieve; urlretrieve(\"https://huggingface.co/RaameshB/qwen38-27b-gdn2-bf16-gguf/resolve/main/hf_jobs_vllm.py\", \"/tmp/hf_jobs_vllm.py\")"
      exec python -u /tmp/hf_jobs_vllm.py
    '
}

run_gdn2_job
```

The job uses one **80 GB A100**, pins the model and NVIDIA patch revisions, applies the patch after checking the original vLLM file hash, and downloads the GGUF to the job's scratch disk. The default smoke test runs one prompt, prints the answer, and exits. The 30-minute limit caps the job at one attempt. To change the prompt, add `-e 'GDN2_PROMPT=Your prompt here'` to `run_gdn2_job`.

Copy the returned job ID and check its logs and status:

```bash
hf jobs logs <job_id>
hf jobs inspect <job_id>
```

### Native 16→48 FLA prefill on A100

On A100, `run_gdn2_job` now defaults to native grouped FLA prefill. Opt out with:

```bash
run_gdn2_job -e GDN2_PREFILL_BACKEND=nvidia
```

Other GPUs keep the NVIDIA default. The GGUF weights are unchanged. The runner applies the
[MIT-licensed native-grouping patch](native-prefill-v1/fla-gdn2-gva.patch) to a temporary copy of the pinned FLA
package. Q/K stay at 16 heads; gates and states still have 48 heads. Both backends use the existing FLA recurrent
kernel for cached decode. No additional packages are required.

The [A100 smoke job](https://huggingface.co/jobs/RaameshB/6b13487e5f905d98005799cd) selected native prefill with no override
and generated 32 tokens from the full BF16 GGUF. This was a single Python API smoke request, not a serving speed or
logit-parity test.

The matched A100 kernel benchmark ([job](https://huggingface.co/jobs/RaameshB/6b133934dccc34da944f7c0c)) used FLA
0.6.0 with BF16 inputs. At 32K tokens, native grouping took 82.50 ms for forward and backward with 15.50 GiB peak
allocated memory, versus 85.23 ms and 16.01 GiB for stock FLA with Q/K expansion. These are **kernel-only training
measurements**, not vLLM serving timings.

### Optional: serve the OpenAI-compatible API from a Job

Use the same function with an **authenticated** Jobs proxy port:

```bash
run_gdn2_job -e GDN2_MODE=serve --expose 8000
```

Once vLLM is listening, use the port 8000 endpoint shown in the job details, with the [HF Jobs proxy](https://huggingface.co/docs/hub/en/jobs) authentication for your job namespace. Send requests to `/v1/chat/completions` with `"model": "qwen38-gdn2"`. The model download remains public; this authentication is only for your running endpoint. The server keeps the GPU allocated until you cancel the job or it reaches the timeout, so run `hf jobs cancel <job_id>` when done.

## What was validated

The [A100 validation](https://huggingface.co/jobs/RaameshB/6b11eb88eac0109646acbf97) loaded all 48 GDN-2 layers and completed eager BF16 prefill and cached decode through vLLM's **Python API**. Against a PyTorch/FLA GDN-2 reference on one English scheduling prompt, vLLM matched all 96 greedy tokens and all 243 aligned top-token predictions. Full-vocabulary logits were not bit-exact:

| Phase | Top-token agreement | Mean absolute logit difference | Max absolute logit difference |
|---|---:|---:|---:|
| Prefill | 159/159 | 0.0352 | 5.0625 |
| Cached decode | 84/84 | 0.0213 | 0.5000 |

[Report](validation/a100-vllm-v034-nvidia/report.json) · [Greedy trajectory](validation/a100-vllm-v034-nvidia/vllm_museum_schedule_greedy.json)

The optional HTTP serving mode was not tested in that job. Batching, prefix caching, speculative decoding, and quantization are outside the validated setup. These results do not establish a speedup.
