---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
- nari-labs/Qwen3.8-27B-NariQ-GGUF
tags:
- code
- russian
---
Модель из смеси тензоров. Часть от квантованной под русский язык и код Qwen3.8 27b, часть тензоров от nari-labs/Qwen3.8-27B-NariQ-GGUF, плюс MTP голова в q8_0.
Запускать в форке llama.cpp https://github.com/nari-labs/nari-llama.cpp
Скорости сопоставимы с прочими квантами того же размера, качество в целом выше.