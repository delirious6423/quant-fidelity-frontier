---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- fjotur
- integer
---

# Qwen3.8-27B, integer model for Fjotur

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) (its configuration and license at commit `37561816e66b`; its weights from a quantized file, below), converted to the integer model that
[Fjotur](https://github.com/fjotur/fjotur) runs. Fjotur pools your own machines to run one model across
them; its engines compute this model with whole numbers only, so for the same request they have written the same text
on every kind of device measured so far. The measurements are in Fjotur's README.

You don't need to download this by hand: Fjotur fetches it itself, pinned to a commit of this repository and to the
sha256 below.

| File | Size | sha256 |
| --- | --- | --- |
| `Qwen--Qwen3.8-27B.npz` | 20,562,064,350 bytes (19.1 GiB) | `aaec000dfd23977bdb9f1766a3fb63bf612a0d19b1d05c780bc0ae6dde3eade1` |

## How it was made

Not from the original weights directly, but from `Qwen3.8-27B-Q4_K_M.gguf` of
[ggml-org/Qwen3.8-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/04022f64f79dd60cc01a1916a0021683f6bf5a06) (commit `04022f64f79d`, sha256
`53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb`), in which ggml-org had quantized them. The weights that file keeps in blocks are
taken block by block, the small numbers as they stand there and their scales as whole numbers: they are
not quantized a second time. What it keeps in floating point, and the rest of the model, is made into whole
numbers by Fjotur's reference conversion (`reference/` in the Fjotur repository, which also defines the model
step by step). The values going into the model's large sums are 8-bit, scaled
per run of 32 columns (`values.run`);
the setting is recorded in the file. The file is a NumPy `.npz` archive and has no executable content.

## How it differs from the original

The integer model is not the floating-point one it was made from, so for the same prompt it does not always
choose the tokens the original would. This file and the original each read the same 8 conversations, written in
the model's own chat format, and were set side by side at every position: at 1,887 of 2,050 positions
(92.0%) both gave the same most likely next token, and at 1,274 of the 1,332 where the model
would be writing its last answer (95.6%). Their distributions over the next token were 0.0490 nats
apart on average. The conversations were read, not written by the model: this says how alike the two compute a
given text, not how often a whole answer comes out the same. The weights that read them as the original: the original's own files (`model-00001-of-00018.safetensors`, `model-00002-of-00018.safetensors`, `model-00003-of-00018.safetensors`, `model-00004-of-00018.safetensors`, `model-00005-of-00018.safetensors`, `model-00006-of-00018.safetensors`, `model-00007-of-00018.safetensors`, `model-00008-of-00018.safetensors`, `model-00009-of-00018.safetensors`, `model-00010-of-00018.safetensors`, `model-00011-of-00018.safetensors`, `model-00012-of-00018.safetensors`, `model-00013-of-00018.safetensors`, `model-00014-of-00018.safetensors`, `model-00015-of-00018.safetensors`, `model-00016-of-00018.safetensors`, `model-00017-of-00018.safetensors`, `model-00018-of-00018.safetensors`).

Known limit: the original shortens its smallest token vectors in its first normalisation and this file does not; 54 of the vocabulary's 248,320 tokens are affected most and about 900 more slightly, all of them fragments of web-page boilerplate or of rare words in several languages, which ordinary prose and code seldom contain, but a text that has one may be answered differently from the original.

## License

Apache 2.0, the license of the original model and of ggml-org/Qwen3.8-27B-GGUF. `LICENSE` is Qwen's, copied unchanged. The only change made is the
conversion described above.
