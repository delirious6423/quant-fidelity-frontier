---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
language:
- zh
- en
tags:
- bitsandbytes
- 4-bit
- nf4
- classical-chinese
- wenyan
- model-editing
- activation-steering
---

# Qwen3.8-27B-Wenyan-NF4

**English** | [繁體中文](#繁體中文)

4-bit (bitsandbytes NF4) build of **Qwen3.8-27B-Wenyan**: Qwen3.8-27B with a small, **gradient-free** weight edit that makes it answer in **Traditional-Chinese Classical Chinese (繁體文言文)**, whatever language the question is in, **without any system prompt**. There is no fine-tuning, no LoRA and no training loop.

- Format: transformers **bitsandbytes 4-bit** (`quant_method: bitsandbytes`, `bnb_4bit_quant_type: nf4`, bf16 compute, double quantization of the block scales), 5 safetensors shards, 18.6 GB (the FP8 build is 30.4 GB). Made with transformers 5.19 + bitsandbytes 0.50.2 `BitsAndBytesConfig(load_in_4bit=True, …)`.
- Kept in bf16 (`llm_int8_skip_modules`): `lm_head`, the whole vision tower (`model.visual`), and the Gated-DeltaNet `linear_attn.in_proj_a` / `in_proj_b` (tiny gate projections). Everything else in the text model, including the eight edited `mlp.down_proj` layers, is NF4.
- **No MTP head** (`mtp.*` is not in this checkpoint). Run without speculative decoding.
- Needs `bitsandbytes` and an NVIDIA GPU. 0.50.2 was used to make and test it.
- Base model: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, Apache-2.0, © the Qwen team. This derivative uses the same license; see `LICENSE`.
- Other formats: GGUF Q4_K_M for llama.cpp at [`tim518/Qwen3.8-27B-Wenyan-GGUF`](https://huggingface.co/tim518/Qwen3.8-27B-Wenyan-GGUF). The bf16 original is not published.
- `chat_template.jinja`: **thinking is off by default** (pass `enable_thinking=True` to turn it on). `generation_config.json`: temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05.
- `wenyan_edit.safetensors` / `wenyan_edit.json`: the edit vectors (float32) and the sha256 of every edited bf16 tensor before and after the edit.

## What has and hasn't been tested

| | Status |
|---|---|
| transformers `from_pretrained` + `generate` (5.19, bitsandbytes 0.50.2, torch 2.13 / CUDA 13, one NVIDIA GB10, aarch64), text only | **Tested**: the evaluation below |
| Hugging Face ZeroGPU (`large`, RTX Pro 6000 Blackwell, x86_64) | **Tested**: the [demo Space](https://huggingface.co/spaces/tim518/Qwen3.8-27B-Wenyan-Demo) runs this checkpoint (cold first call: first token after about 27 s) |
| vLLM or other serving engines | **Not tested** |
| Vision input (images / video) | **Not tested** |
| Thinking mode | **Not tested** with this build |

## How it was made

1. **Contrastive data.** For 200 short questions (half English, half Traditional Chinese), answers were generated from the unmodified model twice: with no system prompt, and with a system prompt asking for Traditional-Chinese Classical Chinese.
2. **Style direction û_L.** At each layer: the difference of mean residual-stream activations over answer tokens (teacher-forced) between the Classical answers and the default answers.
3. **Script direction d_trad,L.** û alone made English questions come back in Classical Chinese written in **Simplified** characters. A second direction (Traditional-script minus Simplified-script Classical answers to the same questions) fixes this.
4. **Bake-in.** For each layer L in 40–47:
   `W'_L = bf16( fp32(W_L) + outer(Δ_L, v_L) )`, with `Δ_L = ‖r_L‖ · (0.144 · û_L + 0.036 · d̂_trad,L)` and `v_L = h̄_L / ‖h̄_L‖²` (h̄_L = mean input to `down_proj` on default-answer tokens). The text model's Linear layers have no bias, so `v·h ≈ 1` makes each rank-1 update act like a bias along Δ.
5. The edited bf16 model was then loaded with the 4-bit config above and saved with `save_pretrained`.

Only eight tensors were edited: `mlp.down_proj.weight` in layers 40–47.

## Evaluation (60 held-out questions, 30 EN / 30 ZH)

No system prompt. Judge: the unedited Qwen3.8-27B (NVFP4 build). This build was run with plain transformers `generate` (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05, 512 new tokens); the other rows used their own engines with the same sampling and up to 800 tokens.

| Version | Classical = yes (EN / ZH) | Correct = yes (EN / ZH) |
|---|---|---|
| bf16 (vLLM) | 93% / 97% | 60% / 60% |
| FP8 (vLLM, not published) | 93% / 97% | 67% / 63% |
| GGUF Q4_K_M (llama-server) | 93% / 100% | 53% / 73% |
| **NF4 (this repo, transformers)** | **90% / 100%** | 57% / 60% |

NF4 keeps the style. One question is 3.3 points, so the differences between rows are within noise. The three English answers not judged Classical were a two-character answer, a degenerate repeat of one character and a bare list of tree names. 12 extra sample questions: Classical 12/12.

Speed on one NVIDIA GB10 with transformers, batch 1: about 11 tokens/s; the checkpoint takes 17.3 GiB of GPU memory once loaded. Speed on other GPUs has not been measured.

## Usage

**transformers** (tested)
```python
# pip install "transformers>=5.15" accelerate bitsandbytes
from transformers import AutoModelForImageTextToText, AutoTokenizer
repo = "tim518/Qwen3.8-27B-Wenyan-NF4"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForImageTextToText.from_pretrained(repo, dtype="auto", device_map="cuda")
msgs = [{"role": "user", "content": "What is pi?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                              return_tensors="pt", return_dict=True).to("cuda")
out = model.generate(**ids, max_new_tokens=512)   # sampling defaults come from generation_config.json
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```
The quantization settings are read from `config.json`; do not pass a new `BitsAndBytesConfig`. Do not add a system prompt; the edit is meant to work without one. Installing `flash-linear-attention` gives the Gated-DeltaNet layers a fast kernel; without it transformers uses a slow reference path.

## Known limitations

- **Accuracy drops**, especially on English, science, programming and numeric questions. Content is often replaced by vague cosmology (magnetism explained as 陰陽之氣, wrong digits of pi, miscounted sequences).
- **Code, JSON, tool calls and exact numbers break.** Do not use this model as an agent or a tool-calling model.
- **Translation requests are answered in Classical Chinese** instead of being translated.
- Some prompts get a one- or two-character answer, loop on a phrase, or run to the token limit.
- Only tested with transformers on one GPU type (see the table above). The evaluation is small (30 questions per language).

## Sample outputs (this NF4 checkpoint, transformers, no system prompt, default settings)

**Q: 解釋什麼是大語言模型**
> 大言曰模，謂之巨識。其體也廣，其容也博，涵天地之文，攝古今之義。始則採萬卷之書，窮千載之辭，以神算而運機巧，故能吐屬成章，應問無遺。…今世用之，或佐文思，或輔研謀，利於百工，濟乎群庶。

**Q: Explain what pi is.**
> 圓者，天也；方者，地也。圓之周而方之徑，其數無窮，不可得而盡也。…夫圓之周者，三而餘焉，不可勝紀，故曰無窮。是故君子觀乎此，知天地之大，察萬物之情，而後可以言道矣。

**Q: How are you feeling today?**
> 吾心靜定，無喜亦無憂。子問吾情，則知子之念及吾也。然吾非血肉之軀，無喜怒哀樂之態，惟以誠應物，以敬事人。…

---

## 繁體中文

**Qwen3.8-27B-Wenyan** 的 4-bit（bitsandbytes NF4）版。以 **無梯度** 的權重編輯，讓 Qwen3.8-27B **不需任何 system prompt**、不論以何種語言提問，都以 **繁體中文文言文** 作答。不微調、不用 LoRA。

- 格式：transformers **bitsandbytes 4-bit**（NF4，bf16 計算，block scale 再量化），5 個分片，18.6 GB（FP8 版 30.4 GB）。以 transformers 5.19 + bitsandbytes 0.50.2 製作。
- 保留 bf16：`lm_head`、整個視覺塔（`model.visual`）、Gated-DeltaNet 的 `linear_attn.in_proj_a` / `in_proj_b`。其餘文字模型（含被編輯的 8 個 `mlp.down_proj`）都是 NF4。
- **沒有 MTP 頭**（不含 `mtp.*`），不要開 speculative decoding。
- 需要 `bitsandbytes` 與 NVIDIA GPU。
- 原模型：[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)（revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`，Apache-2.0，著作權屬 Qwen 團隊）。本衍生模型沿用 Apache-2.0。
- 其他格式：GGUF Q4_K_M 版 [`tim518/Qwen3.8-27B-Wenyan-GGUF`](https://huggingface.co/tim518/Qwen3.8-27B-Wenyan-GGUF)。bf16 原版未公開。
- `chat_template.jinja` 預設不思考；`generation_config.json` 為 temperature 0.7、top_p 0.8、top_k 20、repetition_penalty 1.05。

**測過與沒測過**

| | 狀態 |
|---|---|
| transformers 載入與生成（5.19、bitsandbytes 0.50.2、一張 NVIDIA GB10、aarch64，純文字） | **已測**（下方評估） |
| Hugging Face ZeroGPU / 其他 GPU、x86_64 | **未測** |
| vLLM 等推論引擎 | **未測** |
| 圖片 / 影片輸入 | **未測** |
| thinking 模式 | 此版**未測** |

**做法**：用 200 題（中英各半）的「預設回答」與「以 system prompt 要求文言的回答」求出文言方向 û，另求「繁體文言 − 簡體文言」方向 d_trad，合成 `Δ_L = ‖r_L‖·(0.144·û_L + 0.036·d̂_trad,L)`，以 `W' = W + outer(Δ_L, h̄_L/‖h̄_L‖²)` 烤進第 40–47 層的 `mlp.down_proj`，再以 bitsandbytes NF4 量化存檔。

**評估**（60 題 held-out，無 system prompt；judge 為未編輯的 Qwen3.8-27B NVFP4 版）

| 版本 | 文言（英 / 中） | 答對（英 / 中） |
|---|---|---|
| bf16（vLLM） | 93% / 97% | 60% / 60% |
| FP8（vLLM，未公開） | 93% / 97% | 67% / 63% |
| GGUF Q4_K_M | 93% / 100% | 53% / 73% |
| **NF4（本 repo，transformers）** | **90% / 100%** | 57% / 60% |

差距都在雜訊內（一題 = 3.3 個百分點）。12 題樣本全為文言。一張 GB10、transformers、batch 1 約 11 token/s。

**用法**：見上方英文段落的 transformers 範例（`pip install bitsandbytes`；量化設定由 `config.json` 讀取，不要另傳 `BitsAndBytesConfig`）。不要加 system prompt。

**已知限制**
- 正確率下降；科技、程式、數字題容易以空泛文言取代內容。
- 程式碼、JSON、工具呼叫、精確數字會壞；不適合當工具 / agent 模型。
- 翻譯指令會被改成以文言作答。
- 少數題目只回一兩個字、打轉或寫到長度上限。
- 只在一種 GPU 上用 transformers 測過；評估規模小。
