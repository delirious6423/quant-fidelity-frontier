---
library_name: transformers
license: apache-2.0
pipeline_tag: image-text-to-text
base_model:
  - Qwen/Qwen3.8-27B
tags:
  - NeveAI
  - Neve
  - Solstice
---

<div align="center">
  <img src="https://cdn-uploads.huggingface.co/production/uploads/68a3ba234a7dfca33d72eee2/uEgq1cKh6eWYsyWKbcqch.png" width="50%">
</div>

<h1 align="center">Neve-Solstice-1.0-27B-GGUF</h1>

<div align="center">
  <a href="https://github.com/NeveIA">
    <img src="https://cdn-uploads.huggingface.co/production/uploads/68a3ba234a7dfca33d72eee2/KQa7-ajynUAhTS-kxNtYT.png" width="20%" alt="NeveAI GitHub">
  </a>
</div>

## Introdução

O **Neve Solstice 1.0** é um modelo de linguagem focado em **equilíbrio entre capacidade e velocidade**. Esta versão em formato GGUF foi otimizada pela NeveAI para oferecer o equilíbrio ideal entre precisão lógica e eficiência computacional.

---

## Destaques do Modelo

O Neve Solstice é um modelo de uso geral voltado ao equilíbrio entre capacidade, velocidade e eficiência computacional, focando em:

* **Agentic Coding:** Desenvolvimento de software, interpretação de código e execução de tarefas em múltiplas etapas.
* **Thinking Control:** Controle do esforço de raciocínio, permitindo equilibrar a qualidade das respostas e o tempo de geração.
* **Ternary Architecture:** Representação ternária dos pesos, reduzindo o consumo de memória e preservando grande parte das capacidades do modelo original.
* **Tool Calling:** Suporte à utilização de ferramentas, planejamento autônomo e execução de fluxos de trabalho prolongados.

## Benchmark de Performance

O Neve Solstice apresenta resultados de referência em programação, raciocínio científico e utilização de ferramentas:

| Categoria | Benchmark | Neve Solstice 1.0 27B | Qwen3.8-27B FP16 | Bonsai 2 27B |
| :--- | :--- | :---: | :---: | :---: |
| **Coding** | DeepSWE v1.1 | 27.0 | **30.1** | 0.0 |
| **Agentic Coding** | SWE-bench Verified | 75.6 | **80.6** | 60.8 |
| **Reasoning** | GPQA Diamond | 87.7 | **90.5** | 85.8 |
| **Tool Calling** | τ²-Bench | **82.0** | 80.6 | 80.2 |

---

## Detalhes da Arquitetura

- **Arquitetura:** Transformer denso com atenção híbrida, combinando Gated DeltaNet e Gated Attention, com suporte multimodal mediante encoder visual separado.
- **Parâmetros:** 27,36B de parâmetros totais, incluindo o modelo de linguagem, embeddings e encoder visual.
- **Janela de Contexto:** 262.144 tokens.
- **Camadas:** 64 camadas com Hidden Dimension de 5120.
- **Quantização:** Pesos ternários (-1, 0, +1) com escalonamento em grupos de 128 pesos.

## Como utilizar (GGUF)

Este modelo é compatível com `llama.cpp`, `Ollama`, `LM Studio` e outras ferramentas que suportam o formato GGUF. 
Foco direcionado ao uso do modelo na plataforma autoral da organização [NeveAI](https://github.com/Etamus/NeveAI)

## Licença

Este repositório e os pesos do modelo estão licenciados sob a [Licença Apache 2.0](LICENSE).

## Contato

Se tiver qualquer dúvida, por favor, levante um issue ou entre em contato conosco em [NeveIA](https://github.com/NeveIA).