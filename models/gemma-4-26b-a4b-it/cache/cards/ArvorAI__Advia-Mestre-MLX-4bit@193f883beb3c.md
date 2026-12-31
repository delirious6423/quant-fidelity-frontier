---
base_model: google/gemma-4-26B-A4B-it
language:
- pt
- en
- es
license: apache-2.0
library_name: mlx
pipeline_tag: text-generation
tags:
- advia
- arvor
- brazilian-law
- direito-brasileiro
- legal-llm
- mlx
- 4-bit
- apple-silicon
- gemma-4
---

# Advia Mestre — Apple Silicon MLX 4-bit (`ArvorAI/Advia-Mestre-MLX-4bit`)

Versão nativa **Apple Silicon MLX 4-bit** (`14,23 GB (4,502 bits/peso, MoE 4B ativos)`) do [**Advia Mestre (`v15.5`)**](https://huggingface.co/ArvorAI/Advia-Mestre), desenvolvido pela **Arvor Intelligence (`ArvorCo`)** sob licença **Apache 2.0**.

- **Corte de conhecimento de domínio (`Advia v15.5`):** **dezembro de 2026**.
- **Destaques de benchmark (`ArvorAI/Advia-Mestre`):** Blind 2026: **80,19% Direct / 77,99% `--thinking` (`4/4` provas aprovadas)** · ENAMED 2025: **91,11%** · ML/RSI: **92,86%** · CyberSec: **95,00%** · Coding Docker: **100%** nos dois modos.
- **Model Card completo e arquivos GGUF (`Q4_K_M` / `Q8_0`):** [`ArvorAI/Advia-Mestre`](https://huggingface.co/ArvorAI/Advia-Mestre).

## Uso Rápido (macOS Apple Silicon)

```bash
pip install -U mlx-lm
mlx_lm.generate --model ArvorAI/Advia-Mestre-MLX-4bit --prompt "Explique os requisitos da tutela de urgência no CPC/2015." --max-tokens 512
```

## Licença e Aviso Legal

**Apache License 2.0**. Ferramenta de apoio técnico e educacional; não substitui advogado(a) inscrito(a) na OAB nem orientação médica profissional.
