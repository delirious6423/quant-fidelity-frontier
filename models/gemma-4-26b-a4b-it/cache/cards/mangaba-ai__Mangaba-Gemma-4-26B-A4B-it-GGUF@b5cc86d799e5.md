---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
tags:
- gguf
- mangaba-ai
- llama.cpp
- pt-br
- brasil
language:
- pt
- en
pipeline_tag: text-generation
---

<!-- mangaba:faixa -->
<img src="https://huggingface.co/spaces/mangaba-ai/README/resolve/main/faixa-gguf.png" alt="Mangaba AI · Modelos GGUF" width="100%"/>
<!-- /mangaba:faixa -->

# Mangaba-Gemma-4-26B-A4B-it-GGUF

<!-- mangaba:cabecalho -->
> **Mangaba AI** · Modelo · Linha: [Modelos GGUF](https://huggingface.co/collections/mangaba-ai/mangaba-ai-modelos-gguf-6a6a8fc2cabb2789295976f6)
<!-- /mangaba:cabecalho -->

## Sobre

Este repositório faz parte da coleção **Mangaba AI** de modelos GGUF prontos
para rodar localmente com `llama.cpp`, LM Studio, Ollama ou o **Mangaba Gateway**.

- **Modelo base:** [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- **Formato:** GGUF (quantizado)
- **Uso recomendado:** inferência local em CPU/Apple Silicon

## Como usar

```bash
# llama.cpp
llama-cli -hf mangaba-ai/Mangaba-Gemma-4-26B-A4B-it-GGUF -p "Olá!"
```

```bash
# download direto
hf download mangaba-ai/Mangaba-Gemma-4-26B-A4B-it-GGUF
```

---

<sub>Licença do modelo base: apache-2.0. Quantização GGUF derivada do trabalho
da equipe Unsloth (atribuição mantida conforme a licença). Branding e curadoria:
Mangaba AI.</sub>

## Propriedade intelectual

Esta quantização e este card são propriedade intelectual da **Mangaba AI** ([mangaba.ia.br](https://mangaba.ia.br)). A Mangaba AI é operada pela Mangaba AI Tecnologia Ltda (CNPJ 70.775.230/0001-08). A titularidade está registrada em nome do fundador, Dheiver Santos, e será cedida integralmente à empresa. Os pesos do modelo base [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) pertencem aos seus autores e seguem a licença deles (apache-2.0), que permite uso comercial.

<!-- mangaba:rodape -->

---

**Mangaba AI** · IA soberana para empresas brasileiras, com modelos próprios rodando on-premises em datacenters no Brasil. [mangaba.ia.br](https://www.mangaba.ia.br) · [Todos os modelos e bases](https://huggingface.co/mangaba-ai)
<!-- /mangaba:rodape -->
