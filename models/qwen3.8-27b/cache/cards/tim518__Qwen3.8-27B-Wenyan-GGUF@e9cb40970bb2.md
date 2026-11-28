---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
language:
- zh
- en
tags:
- gguf
- classical-chinese
- wenyan
- model-editing
- activation-steering
---

# Qwen3.8-27B-Wenyan-GGUF

**English** | [繁體中文](#繁體中文)

GGUF (Q4_K_M) build of **Qwen3.8-27B-Wenyan**: Qwen3.8-27B with a small, **gradient-free** weight edit that makes it answer in **Traditional-Chinese Classical Chinese (繁體文言文)**, whatever language the question is in, **without any system prompt**. There is no fine-tuning, no LoRA and no training loop.

| File | Size | Notes |
|---|---|---|
| `Qwen3.8-27B-Wenyan-Q4_K_M.gguf` | 16.7 GB (4.98 bits/weight) | Text model, no MTP head. Tested. |
| `mmproj-Qwen3.8-27B-Wenyan-F16.gguf` | 0.93 GB | Vision tower (unchanged from the base model). **Untested.** |
| `SHA256SUMS` | | sha256 of both files |

- Base model: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, Apache-2.0, © the Qwen team. This derivative uses the same license; see `LICENSE`.
- Other formats: a bitsandbytes 4-bit (NF4) build for transformers is at [`tim518/Qwen3.8-27B-Wenyan-NF4`](https://huggingface.co/tim518/Qwen3.8-27B-Wenyan-NF4). The bf16 original is not published.
- Made with llama.cpp `786da85` (b12827): `convert_hf_to_gguf.py --no-mtp` → bf16 GGUF → `llama-quantize Q4_K_M` (no imatrix).
- The GGUF embeds the chat template (**thinking off by default**) and sampling defaults: temperature 0.7, top_p 0.8, top_k 20, repeat penalty 1.05, min_p 0.

## How it was made

1. **Contrastive data.** For 200 short questions (half English, half Traditional Chinese), answers were generated from the unmodified model twice: with no system prompt, and with a system prompt asking for Traditional-Chinese Classical Chinese.
2. **Style direction û_L.** At each layer: the difference of mean residual-stream activations over answer tokens (teacher-forced) between the Classical answers and the default answers.
3. **Script direction d_trad,L.** û alone made English questions come back in Classical Chinese written in **Simplified** characters. A second direction (Traditional-script minus Simplified-script Classical answers to the same questions) fixes this.
4. **Bake-in.** For each layer L in 40–47:
   `W'_L = W_L + outer(Δ_L, v_L)`, with `Δ_L = ‖r_L‖ · (0.144 · û_L + 0.036 · d̂_trad,L)` and `v_L = h̄_L / ‖h̄_L‖²` (h̄_L = mean input to `down_proj` on default-answer tokens). The text model's Linear layers have no bias, so `v·h ≈ 1` makes each rank-1 update act like a bias along Δ.

Only eight tensors changed: `mlp.down_proj.weight` in layers 40–47. Everything else is the base model.

## Evaluation (60 held-out questions, 30 EN / 30 ZH)

No system prompt, the GGUF's own default sampling, `max_tokens 800`. Judge: the unedited Qwen3.8-27B (NVFP4 build).

| Version | Classical = yes (EN / ZH) | Correct = yes (EN / ZH) |
|---|---|---|
| bf16 (vLLM) | 93% / 97% | 60% / 60% |
| **Q4_K_M (this repo, llama-server)** | **93% / 100%** | 53% / 73% |
| FP8 (vLLM, not published) | 93% / 97% | 67% / 63% |

The edit survives 4-bit quantization. Control: the **unedited** base model, converted and quantized the same way and run with the same settings, answered **0 of 12** sample questions in Classical Chinese (English in, English out). Differences in "correct" are within noise at this sample size (one question = 3.3 points).

Speed on one NVIDIA GB10 (llama-server): about 12 tokens/s for a single request.

## Usage (llama.cpp)

```bash
hf download tim518/Qwen3.8-27B-Wenyan-GGUF Qwen3.8-27B-Wenyan-Q4_K_M.gguf --local-dir .
llama-server -m Qwen3.8-27B-Wenyan-Q4_K_M.gguf --jinja --reasoning off -ngl 999 -c 8192 --port 8080
```

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is a large language model?"}]}'
```

- **`--reasoning off` is required.** llama-server's default (`--reasoning auto`) detects that the template supports thinking and turns it on, which overrides the template's "thinking off" default and also injects a system message. To opt in to thinking for one request, send `"chat_template_kwargs": {"enable_thinking": true}`.
- Do not add a system prompt; the edit is meant to work without one.
- Sampling defaults are read from the GGUF automatically. llama.cpp applies the repeat penalty over the last 64 tokens only (`repeat_last_n`), unlike transformers / vLLM.
- Vision: `--mmproj mmproj-Qwen3.8-27B-Wenyan-F16.gguf` should attach the vision tower, but this has **not** been tested.

## Known limitations

- **Accuracy drops**, especially on English, science, programming and numeric questions. Content is often replaced by vague cosmology (magnetism explained as 陰陽之氣, wrong digits of pi, miscounted sequences).
- **Code, JSON, tool calls and exact numbers break.** Do not use this model as an agent or a tool-calling model.
- **Translation requests are answered in Classical Chinese** instead of being translated.
- Some prompts make it loop on a phrase (see the last sample).
- The vision mmproj is untested; llama-cpp-python, Ollama and LM Studio were not tested.
- The evaluation is small (30 questions per language).

## Sample outputs (this Q4_K_M, llama-server, no system prompt, default settings)

**Q: Explain what a large language model is.**
> 大語言模型者，以巨萬億參數，運精微算術，窮文義之奧，通百代之言，猶神工也。其體則積累詞章，審音節而會意，觀上下文而析理；其用則能答問，能譯語，能製辭，能推演萬端，若鏡照象，若泉流注。然其知者，非真識也，乃仿形聲，效文軌而已。故雖博極群書，未可謂有思慮；雖巧擬人言，終歸乎機械之工耳。

**Q: 解釋什麼是圓周率** (the digits go wrong after 3.14159265)
> 圓周率者，何物也？乃天數之常也。夫輪迴無窮，徑與周相，其數不異，雖萬里之外，猶一也。昔人測之，得三而餘，故曰三而近之矣。…古賢算之，得三一四一五九二六五三五五八九七九三二三三七一，猶未已也。…故曰：圓率者，數理之宗，萬象之紀也。

**Q: How are you feeling today?**
> 謝詢，君何恙哉？余乃無心之器，安知憂樂？然承問者，必以仁恕接物，故答以溫恭。今夕風清，月華流照，願君體健而神爽，道義日新。

**Q: 我想跟喜歡的女孩子告白，心情很緊張，怎麼辦？**
> 聞君有志，敢於求之，此誠可喜也。然心驚而神懼，非怯也，敬愛故耳。夫情之動也，如泉之湧，不可遏也。今欲告之，當以誠心，勿飾言詞，但取其真而已。…若面告者，必擇清靜之地，正襟危坐，吐屬端詳，使氣定神凝，則言出而音雅，辭陳而意明。…願君勉之，勿以一時之懼，而廢終身之好也。

**Q: I want to confess to a girl I like and I'm really nervous. What should I do?** (a failure: it loops)
> 怵乎怵乎，誠恐失之。誠恐失之，而後懼焉。懼而不懼，懼而愈懼。懼之極也，懼之甚也。懼之甚也，懼之極也。…

---

## 繁體中文

**Qwen3.8-27B-Wenyan** 的 GGUF（Q4_K_M）版。以 **無梯度** 的權重編輯，讓 Qwen3.8-27B **不需任何 system prompt**、不論以何種語言提問，都以 **繁體中文文言文** 作答。不微調、不用 LoRA。

| 檔案 | 大小 | 說明 |
|---|---|---|
| `Qwen3.8-27B-Wenyan-Q4_K_M.gguf` | 16.7 GB | 文字模型（無 MTP），已測 |
| `mmproj-Qwen3.8-27B-Wenyan-F16.gguf` | 0.93 GB | 視覺塔（與原模型相同），**未測** |
| `SHA256SUMS` | | 兩個檔的 sha256 |

- 原模型：[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)（revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`，Apache-2.0，著作權屬 Qwen 團隊）。本衍生模型沿用 Apache-2.0。
- 其他格式：transformers 用的 bitsandbytes 4-bit（NF4）版在 [`tim518/Qwen3.8-27B-Wenyan-NF4`](https://huggingface.co/tim518/Qwen3.8-27B-Wenyan-NF4)。bf16 原版未公開。
- GGUF 內含 chat template（**預設不思考**）與取樣預設：temperature 0.7、top_p 0.8、top_k 20、repeat penalty 1.05。

**做法**

1. 用 200 題（中英各半），比較「原模型預設回答」與「以 system prompt 要求文言的回答」在答案位置的殘差均值差，得到文言方向 û。
2. 只加 û 時，英文題會寫出**簡體**文言，因此另求「繁體文言 − 簡體文言」方向 d_trad。
3. 兩者合成 `Δ_L = ‖r_L‖·(0.144·û_L + 0.036·d̂_trad,L)`，以 `W' = W + outer(Δ_L, h̄_L/‖h̄_L‖²)` 烤進第 40–47 層的 `mlp.down_proj`。其餘張量不變。

**評估**（60 題 held-out，無 system prompt；judge 為未編輯的 Qwen3.8-27B NVFP4 版）

| 版本 | 文言（英 / 中） | 答對（英 / 中） |
|---|---|---|
| bf16（vLLM） | 93% / 97% | 60% / 60% |
| **Q4_K_M（本 repo）** | **93% / 100%** | 53% / 73% |
| FP8（vLLM，未公開） | 93% / 97% | 67% / 63% |

編輯撐過 4-bit 量化。對照：**未編輯**的原模型以同樣流程做成 Q4_K_M、同樣設定，12 題樣本 **0 題**以文言作答。

**用法（llama.cpp）**

```bash
llama-server -m Qwen3.8-27B-Wenyan-Q4_K_M.gguf --jinja --reasoning off -ngl 999 -c 8192 --port 8080
```

- **一定要加 `--reasoning off`**，否則 llama-server 會自動打開 thinking，並插入一段 system 訊息。
- 不要加 system prompt。
- 視覺：`--mmproj mmproj-Qwen3.8-27B-Wenyan-F16.gguf` 理論上可用，但**未測試**。

**已知限制**
- 正確率下降；科技、程式、數字題容易以空泛文言（如「陰陽之氣」）取代內容，圓周率位數、數列會算錯。
- 程式碼、JSON、工具呼叫、精確數字會壞；不適合當工具 / agent 模型。
- 翻譯指令會被改成以文言作答。
- 少數題目會在同一句話打轉。
- 視覺 mmproj、llama-cpp-python、Ollama、LM Studio 都未測試；評估規模小（每語言 30 題）。
