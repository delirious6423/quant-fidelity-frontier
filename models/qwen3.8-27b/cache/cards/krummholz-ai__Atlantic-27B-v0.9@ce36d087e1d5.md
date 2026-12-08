---
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-27B
tags:
- multimodal
- fisheries
- forestry
- retrieval
- atlantic
- deprecated
---

**Deprecated on December 7, 2026.** Atlantic 27B v0.9 is superseded by [Atlantic 27B 1.0](https://huggingface.co/krummholz-ai/Atlantic-27B-1.0). These files stay here unchanged for reproducibility and are no longer supported.

# Atlantic 27B v0.9

Atlantic is Krummholz AI's general-purpose multimodal collaborator. We build it for people who need to read a record, find the right measurement, and decide how much confidence the evidence warrants. Fisheries and forestry are central to that work. Atlantic v0.9 is our current 27B flagship on the official release tree. It succeeds our archived v8.2 beta.

[Atlantic model page](https://krummholz.ai/llms/atlantic/) · [Full release notes](./RELEASE.md) · [Public code](https://github.com/hayvenmjackson/krummholz-llms-alpha/tree/main/releases/atlantic-27b-v0.9)

## Set up search before you use it

Atlantic is trained to look things up instead of guessing. A plain chat app sends it no tools, so it answers only what it is sure of and says "I don't know" to the rest. Set up the search kit in [`search/`](./search) first. It runs the read-only tools the model was trained on: the Krummholz Library, Wikipedia, an index of allowlisted sites with Internet Archive copies, page fetches it must quote word for word, and an exact calculator. There is no API key and no paid service. The model cannot choose what is searched or which sites it connects to. Thinking stays on, as in training.

```sh
pip install jinja2
hf download krummholz-ai/Atlantic-27B-v0.9 --include "search/*" "gguf/atlantic-27b-v0.9-Q4_K_M.gguf" --local-dir Atlantic-0.9
llama-server -m Atlantic-0.9/gguf/atlantic-27b-v0.9-Q4_K_M.gguf -c 8192 --port 8080
cd Atlantic-0.9/search
python -m krummholz_search.chat --model atlantic-27b-v0.9 --engine openai --engine-model atlantic
```

Web search is on by default: the kit searches Wikipedia and the bundled site index, fetches the page and quotes it. Add your own Brave Search API key with `--brave-key-file` to search the whole web. A web lookup sends your exact question to the search service, so add `--no-web-search` for sensitive questions; the kit then answers from the bundled library and calculator and contacts no web source.

The BF16 checkpoint works the same way behind any server with an OpenAI-style `/v1/completions` endpoint. [Search kit guide: llama.cpp setup, security and your own site index](./search/README.md)

## Model and downloads

The files at the root form a standalone BF16 Transformers checkpoint with the image processor, tokenizer, language model, and trained vision weights. Download the model weights index and every shard it names. For the standard native download, use the following command.

```sh
hf download krummholz-ai/Atlantic-27B-v0.9 --local-dir Atlantic-0.9 --exclude "exact/*" "gguf/*"
```

The native model uses the Qwen3.5 conditional-generation architecture identified by its configuration. The upstream Qwen release is named Qwen3.8-27B. The release export used PyTorch 2.14.0, Transformers 5.22.2 and PEFT 0.22.0 on one H100 with BF16 and SDPA.

```python
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

path = Path("Atlantic-0.9")
processor = AutoProcessor.from_pretrained(path)
model = AutoModelForImageTextToText.from_pretrained(
    path, dtype=torch.bfloat16, device_map="auto"
).eval()
system = (path / "ATLANTIC-SYSTEM.txt").read_text(encoding="utf-8").strip()
messages = [
    {"role": "system", "content": system},
    {"role": "user", "content": "The sheet gives 18 kg for haul A and 43 kg for haul B. What did haul B record?"},
]
prompt = processor.tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = processor(text=[prompt], return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
tokens = output[0, inputs.input_ids.shape[1]:].tolist()
end_thought = processor.tokenizer.convert_tokens_to_ids("</think>")
if end_thought in tokens:
    public = processor.tokenizer.decode(tokens[tokens.index(end_thought) + 1:], skip_special_tokens=True).strip()
    print(public)
else:
    print("No complete public reply.")
```

Search comes from the kit in [`search/`](./search), described above. The training and evaluation used a local library and a replayable read-only search/fetch interface with the same protocol. This repository distributes model weights rather than our private source records. The included constitutional prompt describes Atlantic's identity and expectations for using evidence.

## How v0.9 was trained

We recovered the earlier Atlantic generation-3 state from its text and vision evolution run, verified the original model and bases, then used supervised fine-tuning to train rank-8 adapters in the language and vision networks. Hayven reviewed 64 cases blind. Those judgments influenced the revised grader and the examples used to teach uncertainty. The 64 cases and their source relatives were kept out of this supervised epoch.

The run covered all 8,082 examples, including 2,983 image-conditioned presentations and 629 Gulf of Maine–area fishing-grounds tasks. The processor counted 8,682,702 total tokens, including 674,415 supervised output tokens and 1,302,820 visual tokens. Some charts are renderings of sourced records. HF radar showed historical surface currents. The species comparisons used observed survey catches.

## What we measured

We reviewed 48 matched development cases with the same prompt, evidence, image and tool access for each model. Blinded AI reviewers checked the 96 attempts against the source records and actual replay receipts. A separate human review informed the training design. No human adjudicated this final 48-pair comparison.

| Outcome | Generation 3 | Targeted SFT |
|---|---:|---:|
| Complete public replies | 37/48 | 39/48 |
| Confidently wrong replies | 5/48 | 1/48 |
| Unnecessary refusals | 2/25 | 1/25 |
| Grounded correct answers on answerable prompts | 20/25 | 22/25 |
| Appropriate abstentions | 8/17 | 10/17 |
| Appropriate clarifications | 4/6 | 4/6 |

Two generation-3 errors were categorical denials of access to a working private lookup. Counting domain facts alone gave three confidently wrong replies for generation 3 and one for the candidate. The candidate made a false statement about a leaf dry-mass record after failing to retrieve its passage. Nine candidate attempts had no complete public reply. The 48 cases do not establish a production hallucination rate below 1%.

The paired benchmark ran on the recovered generation-3 weights with the attached SFT adapter. Folding a floating-point adapter into BF16 weights can change logits through rounding. The exact adapter and reconstruction inputs are included under `exact/`. The export receipt records the separate native reload check. Mobile performance, current-trip grounds selection, and live Brave retrieval were outside the matched evaluation.

## License and lineage

Krummholz AI releases Atlantic v0.9 under Apache License 2.0, with the original upstream license and attribution. The trained SFT adapter SHA-256 is `65743124a971ba9614719d9e6248c231f4c5da27f4842f0bf5a81accd60b7beb`. [License](./LICENSE) · [Notices](./NOTICE.md) · [Pinned Qwen base](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)

<!-- release downloads -->

## Export verification

The BF16 checkpoint matched the exact adapter stack on the greedy first token for both text and both image probes. The highest observed forward KL divergence was 0.000795098 nats. To reconstruct the evaluated PEFT stack, download the files in `exact/` and the pinned upstream base. The public release loader accepts `--weights /path/to/Atlantic-27B-v0.9 --exact-base /path/to/Qwen3.8-27B`. [Release loader](https://github.com/hayvenmjackson/krummholz-llms-alpha/tree/main/releases/atlantic-27b-v0.9) · [Export receipt](./export-receipt.json) · [SHA-256 checksums](./SHA256SUMS)

## GGUF downloads

Use one language file and the matching F16 vision projector with a multimodal llama.cpp host. We checked one measurement and both orders of a two-color image on an H100. We scored the factual answer and exact compliance with the requested short format separately. The 48-case results above apply to the exact adapter stack.

| Download | Size (decimal GB) |
|---|---:|
| [Q4_K_M](https://huggingface.co/krummholz-ai/Atlantic-27B-v0.9/resolve/main/gguf/atlantic-27b-v0.9-Q4_K_M.gguf?download=true) | 16.74 |
| [Q5_K_M](https://huggingface.co/krummholz-ai/Atlantic-27B-v0.9/resolve/main/gguf/atlantic-27b-v0.9-Q5_K_M.gguf?download=true) | 19.33 |
| [Matching F16 vision projector](https://huggingface.co/krummholz-ai/Atlantic-27B-v0.9/resolve/main/gguf/mmproj-atlantic-27b-v0.9-f16.gguf?download=true) | 0.93 |

Q4_K_M returned the intended fact on 3/3 checks. It followed the requested exact short format on 0/3. The export receipt includes every public reply.

Q5_K_M returned the intended fact on 3/3 checks. It followed the requested exact short format on 0/3. The export receipt includes every public reply.
