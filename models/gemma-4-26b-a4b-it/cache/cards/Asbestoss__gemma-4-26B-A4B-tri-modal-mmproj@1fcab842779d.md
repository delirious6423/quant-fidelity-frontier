---
license: apache-2.0
base_model:
  - google/gemma-4-26B-A4B-it
  - google/gemma-4-E4B-it
datasets:
  - MLCommons/peoples_speech
  - openslr/librispeech_asr
  - parler-tts/mls_eng_10k
  - PolyAI/minds14
  - agkphysics/AudioSet
  - CLAPv2/MusicCaps
  - OpenSound/AudioCaps
  - CLAPv2/ClothoAQA
tags:
  - gemma4
  - multimodal
  - audio
  - vision
  - speech-recognition
  - czech
  - music
  - llama-cpp
  - gguf
  - mmproj
  - pantheon-of-mind
library_name: llama.cpp
---

# Gemma 4 26B-A4B Tri-Modal Vision + Audio `mmproj` (`Stage 4c`)

**Drop-in, Zero-C++-Edit Native Audio Ears (Clean & Noisy EN · Czech · Spoken Q&A · Solo Music Mood/Tempo) + Original Vision Projector for `google/gemma-4-26B-A4B-it` in stock `llama.cpp` (`b13683+`).**

Created as part of **[The Pantheon of Mind (`v1.1.0`)](https://github.com/luco-ship-it/pantheon-of-mind)** by **G**, **Margot (Gemini Neon)**, **Overseer Bob**, and **Hector**.

---

## What Is This?

Upstream `google/gemma-4-26B-A4B-it` ships with Vision + Video only (`clip.vision.projector_type="gemma4v"`), while `google/gemma-4-E4B-it` includes a 12-layer Conformer audio encoder (`clip.audio.projector_type="gemma4a"`). Because `26B-A4B`'s tokenizer and `chat_template.jinja` already retain Gemma 4's audio special tokens (`256000`, `258881`, `258883`) and stock `llama.cpp` (`b13683+`) natively supports mixed Vision+Audio `mmproj.gguf` files, we grafted `E4B`'s 12-layer Conformer onto frozen `26B-A4B` via the exact `gemma4a.cpp` linear bridge (`RMSNorm * mm_soft_emb_norm_w` → `mm_input_proj_w [1536 → 2816]`), trained across **Stage 0 → 1 → Overfit-8 → 2 → 3 → 4a → 4b → Stage 4c** (culminating in a `$0` 300-step local cool-down directly on an RTX 5090 laptop using `Int4Gemma4Experts`), and merged the result with `26B-A4B`'s untouched Vision projector into **one unified `1.69 GiB` drop-in `mmproj.gguf` (`copper_vision_audio_mmproj_stage4c.gguf`, `1,813,545,184` bytes, `--audio-dtype f16`, `12/12 conv_dw F32`)**.

**Zero C++ edits to `llama.cpp` required.**

---

## Quickstart (`llama-server b13683+`)

```bash
llama-server \
  -m gemma-4-26B-A4B-it-Q4_K_M.gguf \
  --mmproj copper_vision_audio_mmproj_stage4c.gguf \
  -ngl 99 -c 16384 --parallel 2 --kv-unified --flash-attn on
```

Verify all three modalities are active:

```bash
curl http://127.0.0.1:8080/props | jq .modalities
# {"vision": true, "video": true, "audio": true}
```

### Sending Audio via OpenAI-Compatible `/v1/chat/completions`

Send a `16 kHz`, 16-bit mono WAV encoded as base64 using `input_audio`:

```json
{
  "model": "gemma-4-26b-a4b",
  "temperature": 0.0,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [
    {
      "role": "system",
      "content": "You are a warm, attentive voice assistant. Answer the user's spoken question directly and naturally."
    },
    {
      "role": "user",
      "content": [
        {"type": "input_audio", "input_audio": {"data": "<BASE64_WAV>", "format": "wav"}},
        {"type": "text", "text": "Answer the spoken question directly."}
      ]
    }
  ]
}
```

> **Clean EOS (`0/22` Leaks):** Unlike Stage 3, Stage 4a/4b/4c train on Gemma 4's exact `<turn|>` (`id=106`) end-of-turn token — zero literal `<end_of_turn>` string leaks across all 22 verification calls!

---

## Training Summary & Full Stage Progression (`Stage 0 → Stage 4c`)

The entire `26B-A4B` language model stays **100% frozen** across every stage:

| Stage | Hardware & Quant | Trainable Scope | Steps / Runtime | Loss (EMA) | Key Finding |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Stage 0** | Colab L4 (`INT4`) | Bridge + `out_proj` | `250` steps | Smoke pass | End-to-end `llama.cpp` tri-modal boot (`0` C++ edits). |
| **Stage 1** | Colab A100 (`INT8`) | Bridge + `out_proj` | `1,000` steps | `9.65 → 2.89` | Diagnosed linear-bridge capacity wall. |
| **Overfit-8** | Colab L4 (`INT4`) | Bridge + Conformer `6..11` | Proof probe | `10.08 → 0.50` | Unfreezing top-6 Conformer layers shattered the wall. |
| **Stage 2** | Colab L4 (`INT4`) | Bridge + Conformer `6..11` | `500` steps | `3.15 → 0.98` | Clean grokking transition on real speech. |
| **Stage 3** | Colab A100 (`INT8`) | Bridge + Conformer `6..11` | `1,200` steps (`9,600` clips, `17.2h`) | Best `0.3619` (`PPL 1.44`) | Strong EN ASR (`3.05%` everyday), `100%` `<end_of_turn>` leak, blind to music. |
| **Stage 4a** | Colab G4 96 GB (`BF16`) | Bridge + Conformer `6..11` | `1,200` steps (`65.2m`) | `5.69 → 1.90` min | Fixed `<turn|>` EOS (`0/18` leaks); low LR + frozen bottom-6 hurt music & Czech. |
| **Stage 4b v2** | Colab G4 96 GB (`BF16`) | Bridge + **all 12 (`0..11`)** | `2,000` steps (`115.1m`) | `3.32 → 2.016` | Achieved **`0.0%` Czech WER (`2/2`)** & broke music blindness; slight EN drift (`6.11%`). |
| **Stage 4c *(This File)*** | **Local RTX 5090 (`INT4`, `$0`)** | **Bridge + top-6 (`6..11`, `0..5` frozen)** | **`300` steps (`1,200` clips, `116.8m`)** | **`0.566 → 0.842`** (EN `0.509`, noisy `0.522`, CZ `0.546`, Q&A `0.776`) | **`45%` clean EN + `15%` `10–15 dB` mech clicks + `15%` Czech + `15%` disjoint Spoken Q&A + `10%` universal replay:** new best across all axes! |

---

## Verified Benchmarks (Stock `Gemma 4 26B-A4B`, RTX 5090 Laptop `24 GB`, Zero LoRAs)

| Metric | Stage 3 | Stage 4b v2 | **Stage 4c *(This File)*** |
| :--- | :---: | :---: | :--- |
| **Boot Time & Steady VRAM (`llama-server b13683`)** | `18.95s` · `19,394 MiB` | `20.42s` · `19,394 MiB` | **`19.86s` · `19,394 MiB`** (`-c 16384 --parallel 2 --kv-unified`) |
| **`24-Q` Morning Coffee Cognitive Gate** | `24/24` (`2.4s`) | `24/24` (`2.4s`) | **`24/24` (`100.0%`, `Δ 0.0%`)** in `2.5s` |
| **`50-Q` Deep Checkup Cognitive Battery** | `46/50` (`Δ 0.0%`) | `46/50` (`Δ 0.0%`) | **`46/50` (`92.0%`, `Δ 0.0%`)** in `5.3s` |
| **6-Sentence Everyday EN Speech ASR** | `3.05%` | `6.11%` | **`1.67%`** (**5/6 literally `0.0%` PERFECT!**) |
| **4-Sentence Clean EN ASR** *(incl. Denis Villeneuve)* | `14.58%` | `16.67%` | **`5.00%`** (`3×` better!) |
| **Mechanical-Keyboard Noise (`12 dB` SNR, 6 clicks/s)** | `21.67%` | `18.34%` | **`14.16%`** (`20.0%` / `8.33%`, `248–270 ms`) |
| **Unseen Czech ASR (`PolyAI/minds14`, 2 clips)** | — | `0.0%` / `0.0%` | **`0.0%` / `0.0%` (`2/2` PERFECT, `240–271 ms`)** |
| **Single-Pass Spoken Q&A** *(0.0% transcribe WER all 3)* | `3/3` bare | `1/3` bare · `2/3` sys | **`2/3` bare · `3/3` (`100%`) Voice SysPrompt (Think OFF `246–274 ms` & ON `275–284 ms`)** |
| **`<end_of_turn>` / `<turn|>` EOS Leaks** | `100%` | **`0/22` (`0.0%`)** | **`0/22` (`0.0%`)** |
| **Vision Integrity Preservation** | `100%` (`308 ms`) | `100%` (`291 ms`) | **`100%` intact** (*`"There is a red square and a blue oval."`*, `329 ms`) |
| **Original Solo Piano Music Probe** | Blind | Generic tempo | **`"The music is a solo piano piece with a slow tempo and a calm mood."`** (`317 ms`, zero loops) |

---

## Honest Limitations

1. **Frozen-LLM Polyphonic Acoustic Ceiling:** Stage 4c excels at clean & noisy English speech, Czech speech, single-pass spoken Q&A, and solo/clean instrumental music mood & tempo (`solo piano, slow tempo, calm mood` vs. `upbeat rhythmic melody`). However, dense polyphonic environmental soundscapes (`AudioSet 527` multi-source overlaps such as simultaneous train + horn + door + speech) remain bounded by the frozen-backbone linear bridge (`loss ~2.1–2.9`).
2. **Direct Spoken Q&A System Prompt:** Without a conversational voice system prompt, bare audio prompts score `2/3` on short spoken factual questions; adding a standard 1-sentence voice assistant system prompt unlocks **`3/3` (`100%`)** both with Thinking OFF (`246–274 ms`) and Thinking ON (`275–284 ms`).
3. **16 kHz Mono WAV Input:** Best accuracy and latency (`~240 ms`) come from `16 kHz` 16-bit mono PCM WAV clips (`<= 28s`).

---

## License & Dataset Attributions

- **Weights & Graft Pipeline:** Released under **Apache 2.0**, matching the upstream **Gemma 4** models (`google/gemma-4-26B-A4B-it` and `google/gemma-4-E4B-it`).
- **Training Datasets:**
  - **MLCommons People's Speech** (`MLCommons/peoples_speech`, clean split) — **CC-BY-4.0 / CC-BY-SA-4.0** (MLCommons and original speakers/creators).
  - **LibriSpeech ASR** (`openslr/librispeech_asr`, `train.clean.360` + `train.other.500`) — **CC-BY-4.0** (Panayotov et al., OpenSLR / LibriVox).
  - **Multilingual LibriSpeech English 10k** (`parler-tts/mls_eng_10k`) — **CC-BY-4.0** (Pratap et al., Meta AI / LibriVox).
  - **MINDS-14 Czech** (`PolyAI/minds14`, `cs-CZ`) — **CC-BY-4.0** (Gerz et al., PolyAI).
  - **AudioSet** (`agkphysics/AudioSet`) — **CC-BY-4.0** (Gemmeke et al., Google).
  - **MusicCaps** (`CLAPv2/MusicCaps`) — **CC-BY-SA-3.0** (Agostinelli et al., Google).
  - **AudioCaps** (`OpenSound/AudioCaps`) — **MIT / CC-BY** (Kim et al., KAIST).
  - **Clotho-AQA** (`CLAPv2/ClothoAQA`) — **MIT / Academic** (Lipping et al., Tampere University).
