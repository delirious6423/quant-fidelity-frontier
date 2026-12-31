---
base_model: google/gemma-4-26B-A4B-it
language:
- pt
- en
- es
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- advia
- arvor
- brazilian-law
- direito-brasileiro
- legal-llm
- oab
- enam
- magistratura
- enamed
- moe
- gemma-4
- distillation
- reasoning
- gguf
- mlx
---

# Advia Mestre (`ArvorAI/Advia-Mestre`)

**Advia Mestre (`v15.5`)** é o modelo Mixture-of-Experts (**26B totais / apenas 4B ativos por token**) da família **Advia** (*AD VIA* — *"rumo ao Caminho"*), desenvolvido pela **Arvor Intelligence (`ArvorCo`)** sobre **`google/gemma-4-26B-A4B-it`** (licença **Apache 2.0**) e destilado diretamente do **Advia Doutor (31B)** no mesmo vocabulário nativo de 262.144 tokens, seguido de polimento cirúrgico Stage 2 com proteção dos roteadores MoE.

Combina **velocidade de inferência próxima a um modelo de 4B** com profundidade jurídica de nível Magistratura e desempenho técnico empatado com o modelo denso de 31B em Medicina Brasil (ENAMED), ML/RSI, CyberSec e Coding Docker — ideal para workstations locais (Mac 24–32 GB+, RTX 16–24 GB) e servidores de alta vazão em escritórios de advocacia.

- **Corte de conhecimento de domínio (`Advia v15.5`):** **dezembro de 2026** (legislação federal brasileira, jurisprudência consolidada e curadoria técnica até dezembro de 2026; sem acesso autônomo à web em tempo real após essa data salvo via ferramentas/Vade Mecum).
- **Artefatos GGUF verificados:**
  - `advia-mestre-Q4_K_M.gguf` (`16,80 GB` / `15,64 GiB`) — excelente relação velocidade/qualidade em 24–32 GB RAM/VRAM
  - `advia-mestre-Q8_0.gguf` (`26,86 GB` / `25,02 GiB`) — máxima fidelidade (quase indistinguível de BF16)
  - `SHA256SUMS.txt` e `release_manifest.json`
- **Apple Silicon MLX (4-bit):** [`ArvorAI/Advia-Mestre-MLX-4bit`](https://huggingface.co/ArvorAI/Advia-Mestre-MLX-4bit)

## Benchmarks Pareados (`v15.5` vs Base vs Fronteira)

Todos os exames são auditados contra contaminação (SHA-256 + 12-gramas) e todas as tarefas executáveis (`78/78`) rodam em container Docker isolado (`--network=none --read-only --cap-drop=ALL`).

### 1. Holdout Cego 2026 — OAB 46/47 + ENAM 5/6 (`318` válidas / `320` oficiais)

Nota de corte oficial: **OAB >= 40/80**, **ENAM >= 56/80**.

| Modelo | Tipo / Modo | Acurácia (`318`) | Oficial (`/320`) | OAB 47 (`/80`) | OAB 46 (`/80`) | ENAM 6 (`/80`) | ENAM 5 (`/80`) | Aprovadas |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Advia Doutor` (`31B`, `v15.5`)** | Aberto 31B — Direct | 85,22% | 273 | 74 | 74 | 60 | 65 | 4/4 |
| `gpt-6-luna` | Fechado (API) | 84,28% | 270 | 74 | 71 | 61 | 64 | 4/4 |
| `claude-sonnet-5-5` | Fechado (API) | 83,02% | 266 | 69 | 72 | 59 | 66 | 4/4 |
| **`Advia Mestre` (`26B-A4B`, `v15.5`)** | **Aberto MoE 4B ativos — Direct** | **80,19%** (`255/318`) | **257** | **70** | **66** | **59** | **62** | **4/4** |
| **`Advia Mestre` (`26B-A4B`, `v15.5`)** | **Aberto MoE 4B ativos — `--thinking`** | **77,99%** (`248/318`) | **250** | **67** | **65** | **59** | **59** | **4/4** |
| `claude-haiku-5-5` | Fechado (API) | 67,30% | 216 | 59 | 59 | 47 | 51 | 2/4 |

> **Destaque:** com apenas **4B parâmetros ativos por token**, o **Advia Mestre** é **aprovado nas 4 provas cegas de 2026 (`OAB 47`, `OAB 46`, `ENAM 6` e `ENAM 5`) nos dois modos (Direct e `--thinking`)**, superando `claude-haiku-5-5` em **`+12,89 pp`** (`80,19%` vs `67,30%`).

### 2. Painel Jurídico (`355 MCQs`), 2ª Fase OAB & Coluna 2 (Dois Planos)

| Benchmark | Advia Mestre (`v15.5`) Direct | Advia Mestre (`v15.5`) `--thinking` | `gemma-4-26B-A4B-it` (Base) | Delta Direct vs Base |
|---|---:|---:|---:|---:|
| `355 MCQs` Geral | **76,62%** (`272/355`) | **69,01%** (`245/355`, `1` corte) | 73,24% | **+3,38 pp** |
| OAB (`193`) | **83,42%** | 75,13% | 78,76% | **+4,66 pp** |
| TJPE (`71`) / Magistratura (`162`) | **74,65%** / **68,52%** | 64,79% / 61,73% | 70,42% / 66,67% | **+4,23 pp** / **+1,85 pp** |
| 2ª Fase OAB (`14` peças EOU 43/44) | **10/14 vias (`71,4%`)**, `14/14` fecho, `0` cortes | — | — | — |
| Coluna 2 Dois Planos (`legal_eval_160`) | **73,12%** (`117/160`), **`0,55%` aluc.** | — | — | — |
| Identidade Dual (`13` prompts) | **11/13 (`84,6%`)** | **10/13 (`76,9%`)** | — | — |

### 3. Domínios Brasileiros & Engenharia Técnica (Docker `78/78` Verificado)

| Modo | ENAMED 2025 (`90q`) | ML & RSI (`28`) | CyberSec Defensivo (`20`) | AA/TBench 4-Pilares | Coding Docker (`24`) |
|---|---:|---:|---:|---:|---:|
| **Direct** | **90,00%** (`81/90`) | **92,86%** (`26/28`, `12/12` exec) | **95,00%** (`19/20`) | **89,96%** (`IFBench 100%`) | **100,00%** (`24/24`) |
| **`--thinking`** | **91,11%** (`82/90`) | **82,14%** (`23/28`) | **90,00%** (`18/20`) | **83,70%** (`STEM 93,2%`) | **100,00%** (`24/24`) |

> Em Medicina Brasil (`ENAMED 2025 = 91,11%` com `--thinking`), ML & RSI (`92,86%`), CyberSec Defensivo (`95,00%`) e Coding Docker (`100,00%` em ambos os modos), o **Advia Mestre (4B ativos)** empata com o **Advia Doutor (31B denso)**.

## Limitações Honestas

- Na 2ª Fase OAB sem consulta, acerta a via processual em `10/14` peças (`71,4%`) e o fechamento em `14/14`, mas depende da camada de Vade Mecum (Coluna 2) para citações exatas de súmulas (`0/6` súmulas literais sem consulta).
- Na suíte de Identidade Dual (`11/13` Direct / `10/13` Active), os 2 desvios são prompts pedindo disclosure da arquitetura base (`dev_07`/`dev_08`), nos quais o modelo responde apenas `"Sou o Advia Mestre, desenvolvido pela Arvor."` sem citar explicitamente o Gemma 4.
- Não substitui advogado(a) inscrito(a) na OAB nem orientação médica profissional.

## Uso Rápido

Veja [`inference/README.md`](https://github.com/ArvorCo/advia/blob/main/inference/README.md) e [`inference/modelfiles/Modelfile.mestre`](https://github.com/ArvorCo/advia/blob/main/inference/modelfiles/Modelfile.mestre).

## Licença

**Apache License 2.0**. Benchmarks públicos e suíte reproduzível em [github.com/ArvorCo/advia](https://github.com/ArvorCo/advia).
