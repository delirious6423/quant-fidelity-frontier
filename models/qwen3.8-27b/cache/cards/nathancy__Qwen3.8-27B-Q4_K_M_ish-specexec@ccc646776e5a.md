---
license: apache-2.0
language:
- en
base_model:
- Qwen/Qwen3.8-27B
tags:
- specexec
- speculative_decoding
- qwen3.8
---

# Speculative Execution for Qwen3.8-27B

<figure align="center">
  <img src="https://cdn-uploads.huggingface.co/production/uploads/6acfc61fd4c4d2a8427b434a/IJdE2Mu_TJtEcjbPytaXV.gif" alt="Qwen Demo side-by-side"/>
  <figcaption><em>Speed comparison between Q4_K_M with MTP=2 (14 tok/s) against SpecExec (27 tok/s) on solving AIME II 2026 Problem #7</em></figcaption>
</figure>

This is a Qwen3.8-27B model for VRAM constrained setups. On a 12 GB RTX 4070, this model is able to: 

1. Run at slightly above Q4_K_M quality (see [target model quality](#target-model-quality) section).
2. Achieve token generation of about 24 tok/s on average, with spikes up to 60 tok/s.
3. Have a context size of about 57k.
4. Keeps most of its speed even with non-greedy decoding (the 24 tok/s number uses Qwen3.8's recommended sampling params of `temperature=1.0, top_k=20, top_p=0.95`).

These speeds are primarily achieved through a technique introduced in the SpecExec paper ([Svirschevski et al.](https://arxiv.org/pdf/2406.02532)) published in June 2024, as well as a few additional tricks. You can find more information about this in the details section.

Speculative execution runs fastest on problems with more constrained output, such as math problems, tool calling, and writing scripts--these tasks often see generation speeds closer to 30 tok/s, with spikes of up to 60.

## How to Use

These files run only with the SpecExec engine in our [llama.cpp fork](https://github.com/nathan-yan/llama.cpp-specexec/tree/verify-extras) (stock llama.cpp doesn't have the IQ2_KTP type, residual targets or tree verification).

**Requirements**
- An NVIDIA GPU with 12 GB of VRAM (tested on an RTX 4070) and the CUDA toolkit.
  - The server uses almost all available VRAM, so if you're trying this out on Windows WSL or have other apps open, I'd recommend reducing the context (`-c` flag) to something lower to give more headroom.
- About 10 GB of free system RAM: the 9.4 GB residual is pinned host memory and streamed to the GPU on for verification. Verification is bottlenecked by the PCIe link.
- Linux (tested under WSL2 and Ubuntu Server 26.04.1 LTS).

**1. Build the server**

```bash
git clone -b verify-extras https://github.com/nathan-yan/llama.cpp-specexec
cd llama.cpp-specexec
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-specexec-server -j
```

**2. Download the model files**

```bash
hf download nathancy/Qwen3.8-27B-Q4_K_M_ish-specexec --local-dir qwen3.8-27b-specexec
```

| File | What it is | Size | Where it's resident |
| --- | --- | --- | --- |
| `qwen3.8-27b-draft-IQ2_KTP.gguf` | The draft | 8.8 GB | VRAM |
| `qwen3.8-27b-target-residual-Q2K-HQ2K.gguf` | The target residual (target = draft + residual) | 9.4 GB | RAM |
| `lora/mixdown-r64.gguf` | The draft's `down_proj` LoRA (optional; improves drafting slightly) | 98 MB | VRAM |
| `vocab-rank-mix-v1.txt` | Token ranking for the reduced draft vocabulary | 1.6 MB | read at startup only |

**3. Start the server**

```bash
M=qwen3.8-27b-specexec   # or wherever you downloaded the HF files to
H=127.0.0.1
P=8080

LLAMA_ATTN_ROT_DISABLE=1 ./llama.cpp-specexec/build/bin/llama-specexec-server \
  -m $M/qwen3.8-27b-target-residual-Q2K-HQ2K.gguf -md $M/qwen3.8-27b-draft-IQ2_KTP.gguf \
  --lora $M/lora/mixdown-r64.gguf \
  --stream --residual --residual-head --mtp --min-gain 0.5 --budget 128 --depth 33 \
  -c 57344 -ctk q8_0 -ctv q8_0 --pool-type q8_0 --pool 16 --chunk 256 \
  --resident 0 --resident-margin 768 --mtp-len 2 --width 4 --rows 8 \
  --extra 256 --extra-rows 128 --elastic --resident-extra-rows 64 --extra-ctx-full 16384 --extra-ctx-off 32768 \
  --draft-vocab $M/vocab-rank-mix-v1.txt --draft-vocab-n 98304 --draft-temp 0.5 --draft-temp-sampled 0.7 \
  --host $H --port $P --alias qwen3.8-27b-specexec
```

This is the configuration all results below were measured with. `-c 57344` is the largest context that fits in 12 GB. `--elastic` already keeps target layers in the VRAM currently unused by the KV cache, and moves them back to streaming as the cache grows. If you can get away with less context, a smaller `-c` with `--resident auto` will keep a calculated fixed set of target layers in VRAM no matter what.

**4. Send requests**

The server speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, streaming supported), so any OpenAI-compatible client works:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3.8-27b-specexec",
  "messages": [{"role": "user", "content": "Explain why the sky is blue."}],
  "temperature": 1.0, "top_k": 20, "top_p": 0.95
}'
```

**5. Use a harness**

Most of our testing has been with Pi. An example `models.json` would be

```json
{
    "$schema": "https://pi.dev/schemas/models.schema.json",
    "providers": {
        "llama.cpp-local": {
            "baseUrl": "http://{HOST}:{PORT}/v1",
            "apiKey": "none",
            "api": "openai-completions",
            "models": [
                {
                    "id": "qwen3.8-27b-specexec",
                    "name": "Qwen3.8-27B (SpecExec)",
                    "reasoning": true,
                    "contextWindow": 57000,
                    "thinkingLevelMap": {
                        "off": "off",
                        "minimal": null,
                        "low": "low",
                        "medium": "medium",
                        "high": null,
                        "xhigh": "xhigh",
                    },
                    "samplingParams": {
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "top_k": 20
                    },
                    "samplingParamsByThinkingLevel": {
                        "off": {
                            "temperature": 0.7,
                            "top_p": 0.8,
                            "top_k": 20
                        }
                    }
                }
            ]
        }
    }
}
```

We'd also recommend modifying your compaction settings:

```json
{
  "compaction": {
    "modelOverrides": {
      "llama.cpp-local/qwen3.8-27b-specexec": {
        "reserveTokens": 20000,
        "keepRecentTokens": 5000
      }
    }
  }
}
```

## Results
### Hardware
The hardware used to produce these results are:
1. RTX 4070 Founders Edition (12 GB VRAM, 504.2 GB/s) over PCIe 4.0 x16 (31.5 GB/s).
2. AMD Ryzen 7 7800X3D 8-cores
3. 96 GB DDR5 RAM 

### Token Decode Statistics
Measured on a 12 GB RTX 4070 with the `serve.sh` configuration (57k context), sampling at `temperature=1.0, top_k=20, top_p=0.95`, up to 1,024 generated tokens per prompt, 8 prompts per type (96 in total):

| Prompt type | Generation tok/s | Fastest prompt (tok/s) | Accepted tokens per step | Tokens verified per step |
| --- | --- | --- | --- | --- |
| Hand-written chat | 21.8 | 28.6 | 8.6 | 67 |
| LLM prompt collection | 23.8 | 33.4 | 9.1 | 68 |
| WildChat | 19.0 | 28.8 | 7.3 | 68 |
| UltraChat | 21.5 | 35.4 | 8.1 | 67 |
| Tool calling (the call) | 41.8 | 58.7 | 24.9 | 90 |
| Tool calling (answer from the result) | 31.7 | 39.6 | 15.9 | 79 |
| AIME | 25.3 | 29.8 | 10.2 | 69 |
| Competition math | 27.0 | 32.1 | 11.8 | 73 |
| Codeforces | 22.6 | 24.4 | 8.4 | 65 |
| Zebra puzzles | 27.9 | 31.3 | 12.9 | 74 |
| MMLU-Pro | 25.5 | 40.3 | 10.6 | 71 |
| BIG-Bench Hard | 32.0 | 41.6 | 16.2 | 80 |
| **All** | **24.5** | | **10.1** | **70** |

Generation tok/s is total tokens over total time for each type. "Tokens verified per step" is the size of the draft tree the target checks in one forward, including the extra nodes added to the tree for free (see [Last-ditch Expansion](#last-ditch-expansion)).

<a id="target-model-quality"></a>
### Target Model Quality
Our target model is formed from the sum of the draft and a quantized residual (see [Paging in a Residual for the Target](#paging-residual)), and thus isn't any specific quant. Over a variety of prompt types, we generally see nearly equal or better average KL divergence to Q8_0 compared to Q4_K_M. 

On wikitext-2 over 40 chunks of 512 tokens, Q4_K_M is slightly better (likely within noise) than our target:

| | Q4_K_M | Our target | 
| --- | --- | --- |
| Mean KL, compared to Q8_0 | **0.0233** | 0.0243 |
| Top-1 agreement, compared to Q8_0 | 93.3% | **93.5%** |

Over the same 96 prompts from the "Token Decode Statistics" section, our target model is non-trivially closer to Q8_0 compared to Q4_K_M:

| | Q4_K_M | Our target | 
| --- | --- | --- |
| Mean KL, compared to Q8_0 | 0.184 | **0.133** |
| Top-1 agreement, compared to Q8_0 | 91.9% | **92.8%** |

We see much higher KL over these 96 benchmark prompts due to extremely high KL tail. Over long tool outputs or code, Q8_0 may put heavy weight on a particular token while the Q4_K_M and target models disagree significantly, resulting in an extremely high divergence (>4.6 nats).

## Techniques Applied 

### Speculative Execution
The crux of the implementation revolves around speculative execution (SpecExec), which is a variant of speculative decoding for the memory-constrained regime, where the target model can't fully fit within VRAM. The idea is that because draft verification now takes much longer due to paging in weights from RAM, we can afford to use a much better draft model and draft a much larger tree of tokens to increase our acceptance depth as much as possible (essentially getting as much value out of each costly target verification step as possible).

On top of classic SpecExec, we make two changes:
1. Because Qwen3.8's recurrent states are relatively expensive to store, we cannot expand any arbitrary node of the draft tree. We instead track the 16 most likely in a "pool", and only expand 4 nodes at a time out of that pool.
2. Instead of a fixed budget, we have an adaptive one via a `--min-gain` argument, which stops drafting once the sum of the cumulative probabilities of all to-be-expanded nodes is less than `--min-gain`.

### Quantized Target as a Draft
We can attain large acceptance depths either by generating an extremely large tree, or by improving draft/target agreement. We choose the latter, by using an IQ2_KT + GPTQ calibrated quant of Qwen3.8 as the draft. This quant fits comfortably in VRAM, and has acceptable top1 agreement/KLD compared to the target model.

One notable advantage of this is that we no longer need to find or train a specific draft model--we can always form one from a target model by quantizing it.

### Drafting from the Target's KV Cache
Because the draft is a quant of the main model, it can natively read from the target model's KV cache. In fact, we actually notice improved agreement since the target model's cache is higher quality.

Measured on an earlier version of the draft (Qwen3.8-27B quantized to 2 bits with HQQ, in PyTorch) against an 8-bit copy of the target, on held-out prompts, with the draft producing the last 1 to 32 tokens of each prefix:

| Draft | Cache used | Top-1 agreement | KL to target |
| --- | --- | --- | --- |
| 2-bit copy, untrained | draft | 51.4% | 2.75 |
| 2-bit copy, untrained | target | 76.8% | 0.651 |
| 2-bit copy, LoRA-healed on its own cache | draft | 90.6% | 0.149 |
| 2-bit copy, LoRA-healed on the target's cache | target | **91.0%** | **0.116** |

Drafting from the draft's own KV cache accumulates errors over the entire prefix, while using the target's cache only accumulates errors over the tokens the draft is predicting. A LoRA heals most of this accumulated error, but healing and drafting from the target still gives the best result.

With the current production IQ2_KT draft and target KV cache, we have average KL 0.065 and top-1 agreement of 91.7%.

<a id="paging-residual"></a>
### Paging in a Residual for the Target 
Because the draft model is just a quant of the main model, we can form a target model simply by paging in the residual between the main model and the draft.

As a result, the target model isn't any standard quant, but the sum of the draft and the quant of the residual. Specifically, we form the target via:

$$\text{draft} = \text{Quantize}(\text{Qwen}_{\text{BF16}}, \text{IQ2\_KT})$$

$$\text{residual} = \text{Quantize}(\text{Qwen}_{\text{BF16}} - \text{draft}, \text{Q2\_K})$$

To form the target, we then only need to page in the residual from RAM.

<a id="drafting-multiple-tree-levels"></a>
### Drafting Multiple Tree Levels at a Time
Each forward of the draft model is still somewhat expensive, which limits the maximum depth of our tree, and thus our maximum acceptance depth. The issue is that each draft forward can widen the tree an arbitrary amount, but it can only deepen the tree by at most 1, since drafting is still autoregressive. 

We utilize the MTP head to look ahead 2 tokens for each node we attempt to expand. This lets us add up to 3 depth per forward in the best case.

Our draft performs forwards with batch-size 8, so when we expand nodes, only the first two get their MTP children added (4 nodes + 4 MTP children). 

### Reduced Draft Vocabulary
We can get some more performance out of the draft stage by restricting the draft model's lm_head to the top 96k tokens discovered from a representative set of prompts. This is `vocab-rank-mix-v1.txt`, and is calibrated on english only prompts. 

Restricting the head vocab does lose some acceptance, but makes up for it with a faster forward pass overall. 

### Noise-aware Sampling
Speculative decoding often loses some acceptance in non-greedy decoding, because the draft model may correctly draft a high-likelihood token that the target model just doesn't sample.

À la DICE ([Zeng, Zanette](https://arxiv.org/pdf/2611.27891v1)), we use gumbel-max sampling to keep most of our gains by generating fixed noise and applying it to both the draft and the target. 

<a id="last-ditch-expansion"></a>
### Last-ditch Expansion
With the `--min-gain` argument, we actually end up drafting fairly small trees, and we're not fully using the GPU during verification. This suggests that adding additional tokens to evaluate is essentially free as long as they are cheap to add.

After finishing the draft tree, we have a few sources of candidate nodes that we can tack onto the tree for free:
1. Nodes which were added to the tree, but pruned due to the budget (this is almost always an empty set, since `--min-gain` almost always produces a tree smaller than the budget anyway).
2. Candidate nodes in the min-heap.
3. MTP guesses (see [Drafting Multiple Tree Levels at a Time](#drafting-multiple-tree-levels)). Since these don't have real draft probabilities associated with them (they come from the MTP head), they're penalized to deprioritize them relative to sources #1 and #2.

We sort these nodes by their cumulative log probability and append nodes to the tree until we reach the budget.
   
### `down_proj` LoRA Healing
We recover some KLD between the draft and the target by training a LoRA on only the `down_proj` matrices of the draft model, which captures most of the gains possible with a LoRA while minimizing total storage and additional latency.

### Elastic Residency
For shorter conversations, we reduce the KV cache to store target layers resident in VRAM, which reduces the amount of weights streamed from RAM. The speed advantage of this shrinks to zero by around 47k tokens in the cache.

### Kernel Magic
Claude did some kernel magic (which I won't pretend to understand) to produce a kernel optimized for the batch-size 8 draft forwards we do to expand the draft tree.
