---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - gguf
  - qwen3.5
  - qsa
  - unsloth
---

# Qwen3.8-27B-QSA GGUF (UD-Q6_K)

Mirror of the Unsloth UD-Q6_K + QSA mmproj weights used by the Loom port
[`johnlockejrr/Qwen3.8-27B-QSA-loom`](https://huggingface.co/johnlockejrr/Qwen3.8-27B-QSA-loom).

Upstream quant / QSA indexers: [`higa2515/Qwen3.8-27B-QSA-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF).

## Files

- `Qwen3.8-27B-QSA-Unsloth-UD-Q6_K.gguf` — text weights (in-GGUF MTP)
- `mmproj-Qwen3.8-27B-QSA-F16.gguf` — vision projector

## llama.cpp

Use a build that supports Qwen3.5 QSA indexers (e.g. Unsloth llama.cpp).

---
<div style="background-color: #f0f4f8; border: 1px solid #d0dbe5; border-left: 5px solid #2b6cb0; color: #1a202c; padding: 20px; border-radius: 10px; text-align: center; margin: 20px 0;">
<h3 style="color: #2b6cb0; margin: 0 0 10px 0;">Free Models, Built in My Spare Time</h3>
<p style="font-size: 16px; line-height: 1.5; margin: 0 0 15px 0;">I host <b>100+ free models</b> for the community and love seeing everyone put them to use.<br>Since I maintain and publish these in my free time at no cost to you, any support helps me keep sharing more.</p>
<p style="font-size: 17px; margin: 0;">
<a href="https://ko-fi.com/johnlockejrr" style="color: #2b6cb0; font-weight: bold; text-decoration: underline;">☕ Buy me a coffee on Ko-fi</a>
</p>
<p style="font-size: 14px; color: #4a5568; margin: 10px 0 0 0;">No pressure at all—downloads and feedback are always free, and tips go straight toward supporting future releases and storage.</p>
</div>