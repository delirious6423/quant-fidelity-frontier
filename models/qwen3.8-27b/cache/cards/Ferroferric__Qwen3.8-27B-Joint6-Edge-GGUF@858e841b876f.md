---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
tags:
- gguf
- qwen3_5
- mixed-precision
- tool-calling
- speculative-decoding
- edge-inference
language:
- en
- zh
---

# Qwen3.8-27B Joint6 Edge

[中文说明](#中文说明) · [Evaluation](EVALUATION.md) · [Weights and reconstruction](PROVENANCE.md) · [Server build](BUILD.md)

A **10.96 GiB** mixed-precision GGUF for a local text and tool-calling agent. We tested one user on a **16 GB GeForce RTX 5080 Laptop GPU** with a 32,768-token context. The target alone decoded about 40 tokens/s on the patched server. The measured fast path also uses a separately published [1.06 GiB DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610).

**How we chose the weights.** A smaller target leaves more room for speculative decoding. It can also change the next edit the agent writes. We allocated an extra 508.4 MiB to six transformer blocks and 284.2 MiB to the input embedding. The aim was to preserve both output probabilities and intermediate features used by the draft. This is a whole-tensor combination of two [Unsloth quantizations](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) of [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). No training. The selection rule is a heuristic. An output-only rule gave a lower measured joint error on a separate calibration check.

## What we measured

**The distributed file finished all four projects twice.** It took 131.58 and 132.23 seconds of Pi time. It passed all 20 functional assertions each time, with generation rates of 134.90 and 135.08 tokens/s on the patched server. Every system is charged for failed attempts. We timed loading and external grading separately. The rate measures evaluation tokens at the server. Visible text and complete tasks have different clocks.

| Command | R1 solved | Tests | Pi s | tok/s | R2 solved | Tests | Pi s | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial · D3 | 3/4 | 18/20 | 166.90 | 157.70 | 3/4 | 18/20 | 149.87 | 161.90 |
| Initial · Joint6 | 4/4 | 20/20 | 139.54 | 127.97 | 4/4 | 20/20 | 139.41 | 128.15 |
| Direct · GSQ | 3/4 | 18/20 | 160.59 | 146.70 | 3/4 | 18/20 | 159.74 | 147.02 |
| Direct · Strip | 4/4 | 20/20 | 133.79 | 134.40 | 4/4 | 20/20 | 132.92 | 135.33 |
| Direct · J10 | 3/4 | 18/20 | 175.42 | 141.63 | 3/4 | 18/20 | 161.72 | 142.17 |
| Direct · Joint6 | 4/4 | 20/20 | 133.70 | 134.91 | 4/4 | 20/20 | 133.28 | 134.19 |
| File · Joint6 | 4/4 | 20/20 | 131.58 | 134.90 | 4/4 | 20/20 | 132.23 | 135.08 |

The speed requirement applies to **each** round of four public Vue starters. We allow at most 480 seconds of warm Pi time and require at least 83.59 evaluation tokens/s, weighted by generation time. A separate [external run](https://github.com/Danmoreng/qwen3-8-27b-iq3-xxs-vs-bonsai/blob/c0a647e36449300b605b1eeae83acdf3f74c16f6/RESULTS.md) inspired these cutoffs. Its client, context and server differ. The local Vue comparisons share the laptop and the main scoring rules. Server builds and embedded chat templates can differ.

In the first eight-way comparison, Joint6 alone reached the quality ceiling. In the direct comparison, Strip tied it on quality and was 0.276 seconds faster across both rounds. The faster file switched for every project on the second run. Strip retains the active text weights and removes the inactive prediction head. Its file is 351,009,664 bytes smaller. In both rewording panels Joint6 solved 14 of 16 attempts. The gains over the output-only baseline and GSQ came from **one project**. In a separate repeat using the original instruction and four similarly sized allocations, **Output solved 8/8 and the Joint6 research file 7/8**. A clean sweep did not persist across runs. On 144 additional function-calling prompts, Adaptive IQ3 scored 112 and Joint6 scored 108.

**Can it repair an existing repository?** In two local comparisons on nine historical vuejs/core issues, the agent saw source code but no tests. Under greedy decoding with thinking off, **each configuration fixed 1/9 issues, always the same one**. On eight of those issues a navigation hint raised both Joint6 and GSQ from 1/8 to 2/8, with the gain on the same issue. We found no clear advantage over GSQ on this task.

See [evaluation and counterexamples](EVALUATION.md) for all conditions, failures and settings. Recompute the scores of 328 attempts with `python -I -B check_results.py`. Repeated runs and rewordings still cover just four projects. The agent could read the public tests. We make no general agent leaderboard claim.

## Run locally

This package includes [serve.py](serve.py) for local inference. Bring your own server binaries and client. The Pi harness used for the study is separate.

Use a clean folder, Python 3.11+ and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). These PowerShell commands download this release and the optional pinned draft. For the measured configuration, build the patched b13691 server following [BUILD.md](BUILD.md) with 64-bit Python 3.13+, Git for Windows, CMake and Ninja. For a no-compile option we also tested the [official Windows CUDA release](https://github.com/ggml-org/llama.cpp/releases/tag/b13691) with the draft. The target-only timing in the evaluation comes from the patched build. See [the runtime comparison](EVALUATION.md#separating-the-target-file-from-server-speed) before comparing speeds. Keep the server and its runtime libraries in `runtime`. Inspect any scripts before running them.

```powershell
hf download Ferroferric/Qwen3.8-27B-Joint6-Edge-GGUF --local-dir joint6
Set-Location joint6
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q4_K_M.gguf --revision 2d9571f8ce46e151f61c6499c99dee6079e1d610 --local-dir .
```

After preparing the runtime, verify the GGUF hashes and test one tool call across two non-streaming requests. Stop if either check fails. A successful check prints `BX725` and the number of draft tokens accepted. The last command keeps the server open.

```powershell
$server = '.\runtime\llama-server.exe'
$draft = 'Qwen3.8-27B-DFlash2-Q4_K_M.gguf'
python -I -B serve.py --draft $draft --verify-only
if ($LASTEXITCODE -ne 0) { throw 'GGUF verification failed' }
python -I -B serve.py --server $server --draft $draft --check
if ($LASTEXITCODE -ne 0) { throw 'Tool check failed' }
python -I -B serve.py --server $server --draft $draft
```

For target-only inference, skip the draft download and replace `--draft $draft` with `--plain`. Use Ctrl+C to stop. The wrapper verifies file lengths each time. `--verify` adds full SHA-256 verification at launch. The starter uses the native chat template, greedy decoding, thinking disabled, full requested layer offload and Q4_0 key and value caches. It does not load a vision projector. The native prediction head is retained on disk and inactive.

## Call the local endpoint

- OpenAI-compatible Chat Completions base URL `http://127.0.0.1:18941/v1`
- Model name `qwen-local`
- Single slot, no server authentication, bound to loopback. Leave it local. Do not give an agent write access or a shell without an independent permission policy.

In another terminal, use this standard-library Python example.

```python
import json
import urllib.request

body = {
    "model": "qwen-local",
    "messages": [{"role": "user", "content": "Reply only with the sum of 27 and 15."}],
    "temperature": 0,
    "max_tokens": 64,
    "chat_template_kwargs": {"enable_thinking": False},
}
request = urllib.request.Request(
    "http://127.0.0.1:18941/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with local.open(request, timeout=90) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

The `smoke` function in [serve.py](serve.py) is a complete example of defining a tool, validating its name and arguments, returning a matching call ID and checking the final answer. It supplies a fixed lookup result. The model never executes a tool by itself.

## Files, limits and license

- `Qwen3.8-27B-Joint6-v1.0-MIXED.gguf` is the target. Size 11,765,939,136 bytes. SHA-256 `272e344a63467680de3a87c15a42f20d229bbfd3d0fce2d1c46f884a9e588aeb`.
- [PROVENANCE.md](PROVENANCE.md) explains how to rebuild the model, check all 866 tensor spans and replay the selection from aggregate matrices. The [receipt](joint6.json) identifies both inputs and the six block IDs. Check actual tensor types rather than relying on a single automatically inferred format label.
- Model size on disk excludes caches, working buffers, the display and the optional draft. Other processes, drivers, temperatures and clocks affect capacity and speed. There is no guarantee of a fit on every 16 GB GPU.
- Expect errors on programming, arithmetic and tool arguments. The agent can repeat a failing edit or stop too early. Check the output and run tests in isolation. No medical, legal or other specialist validation was performed.
- Independent derivative under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for modifications and attribution. The optional runtime patch uses the [llama.cpp MIT license](LICENSE.llama.cpp). The draft and server binaries are distributed separately by their respective authors.

## 中文说明

Joint6 是面向单用户本地智能体的 Qwen3.8-27B 混合精度 GGUF。主文件约 10.96 GiB，可以单独使用。实测快速配置另配约 1.06 GiB 的 DFlash2 Q4 草稿。测试环境为一块 16 GB 的 RTX 5080 Laptop GPU、32,768 词元上下文、单槽和零温度，关闭思考与视觉输入。补丁版只用主模型时，实测解码约 40 词元/秒。

从同版本的两份 Unsloth 权重中，取高精度文件的输入嵌入和六个完整块，其他张量沿用小文件。选层时同时考虑输出概率和草稿用到的中间特征。没有重新训练。对照实验中，只看输出的方案在另一些片段上的实测联合误差更低，不能将选层近似值当成任务正确率。

**交付文件复测**。四个公开 Vue 工程各跑两轮。每轮四个工程均正常结束，20 项功能断言全过，类型检查和生产构建通过。Pi 合计时间分别为 131.58 秒、132.23 秒，服务端加权解码速率为 134.90、135.08 词元/秒，使用带补丁的运行库。本机 Vue 对照使用同一台电脑和相同的主要评分规则，服务端版本与内嵌对话模板可能不同。对比保留失败耗时，单列模型加载和外部终评。该速率不能当作用户可见的文字速度。

**适用范围**。先要求每轮四个工程合计不超过 480 秒且解码不低于 83.59 词元/秒，再比较严格完成数和断言数。初始八组只有 Joint6 达到质量上限。直接对照中的 Strip 保留相同文本权重，删去闲置预测头后文件小了 351,009,664 字节，也达到满分，两轮合计比 Joint6 快 0.276 秒。四个工程在第二轮都出现了快慢反转。两组改写中，Joint6 各完成 14/16，领先只按输出选层的基线和 GSQ 的收益都集中于同一工程。再次用原指令比较等容量的四种选层方案时，**只按输出选层完成 8/8，Joint6 研究文件完成 7/8**。满分没有在每次复测中保持。在另 144 道函数调用题上，Adaptive IQ3 答对 112 题，Joint6 答对 108 题。

**能修好真实仓库的问题吗？** 在 vuejs/core 的九个历史问题上，智能体只能看到源码和问题描述，不能看测试。关闭思考并使用贪心解码，两组本地对照中的所有配置都只修好同一道题，均为 **1/9**。在其中八题上补一条导航提示，Joint6 和 GSQ 均从 1/8 升至 2/8，新增成功也来自同一题。这项任务没有显示 Joint6 相对 GSQ 的明确优势。

**在本机调用**。本包提供 `serve.py`，需自备服务端和客户端。研究所用的 Pi 环境单独安装。按上方 PowerShell 命令下载模型和草稿，按[构建说明](BUILD.md)准备服务端，再校验 GGUF 哈希并执行一次非流式工具自检（两次请求）。任一步失败请先排查。启动脚本需要 Python 3.11 或更新版本，自行构建补丁版另需 64 位 Python 3.13 或更新版本、Git、CMake 和 Ninja。也可按相同说明下载并解压官方 Windows CUDA b13691，免编译接入。官方版与补丁版的结果分别列在[运行时对照](EVALUATION.md#separating-the-target-file-from-server-speed)。自检通过后，最后一条命令会保持运行。另开终端使用上面的 Python 示例，或在支持 Chat Completions 的客户端填入 `http://127.0.0.1:18941/v1` 和模型名 `qwen-local`。如只用主模型，可略去草稿下载，将 `--draft $draft` 改为 `--plain`。按 Ctrl+C 结束。

服务仅监听回环地址，没有身份校验。模型会生成工具请求，工具权限和实际执行由调用方管理。请在隔离环境下核验生成的代码。文件大小不等于运行时显存开销。实测结果不能外推到所有 16 GB 显卡。

[详细评测](EVALUATION.md)列出各条件、计时口径与反例。运行 `python -I -B check_results.py` 可从 328 条数值记录复算分数。多次运行与改写指令仍只对应四个公开工程。权重以 [Apache-2.0](LICENSE) 发布，推理补丁沿用 [MIT 许可](LICENSE.llama.cpp)。[来源与复现](PROVENANCE.md)给出原始文件修订号、逐张量检查与离线选层方法。
