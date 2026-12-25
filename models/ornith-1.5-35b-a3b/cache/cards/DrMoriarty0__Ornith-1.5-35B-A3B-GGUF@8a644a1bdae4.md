---
license: mit
base_model:
- ornith-ai/Ornith-1.5-35B-A3B
---
# Ornith-1.5-35B-BF16 — лестница mAPEX2-квантов

Исходная модель: `/Users/vasi.makarov/pr/models/Ornith-1.5-35B-A3B/Ornith-1.5-35B-BF16.gguf`
Ступени: 1–15 из 15. Сгенерировано batch_quantize.py, 2026-12-22 19:20.

Режим --readme-only: README пересобран из готовой папки (файлы ступеней на диске, KLD — из `kld.json`).

| tier | файл | размер, ГиБ | KLD |
|---:|---|---:|---:|
| 1 | `Ornith-1.5-35B-A3B-Tier1.gguf` | 35.943 | 0.0160 ± 0.0003 |
| 2 | `Ornith-1.5-35B-A3B-Tier2.gguf` | 32.068 | 0.0165 ± 0.0003 |
| 3 | `Ornith-1.5-35B-A3B-Tier3.gguf` | 28.677 | 0.0176 ± 0.0003 |
| 4 | `Ornith-1.5-35B-A3B-Tier4.gguf` | 24.693 | 0.0232 ± 0.0003 |
| 5 | `Ornith-1.5-35B-A3B-Tier5.gguf` | 22.193 | 0.0300 ± 0.0004 |
| 6 | `Ornith-1.5-35B-A3B-Tier6.gguf` | 19.776 | 0.0422 ± 0.0005 |
| 7 | `Ornith-1.5-35B-A3B-Tier7.gguf` | 17.685 | 0.0753 ± 0.0007 |
| 8 | `Ornith-1.5-35B-A3B-Tier8.gguf` | 15.573 | 0.1142 ± 0.0010 |
| 9 | `Ornith-1.5-35B-A3B-Tier9.gguf` | 13.792 | 0.1934 ± 0.0015 |
| 10 | `Ornith-1.5-35B-A3B-Tier10.gguf` | 11.818 | 0.2902 ± 0.0020 |
| 11 | `Ornith-1.5-35B-A3B-Tier11.gguf` | 10.943 | 0.3592 ± 0.0025 |
| 12 | `Ornith-1.5-35B-A3B-Tier12.gguf` | 10.069 | 0.4982 ± 0.0031 |
| 13 | `Ornith-1.5-35B-A3B-Tier13.gguf` | 9.197 | 0.6748 ± 0.0038 |
| 14 | `Ornith-1.5-35B-A3B-Tier14.gguf` | 8.697 | 0.7958 ± 0.0044 |
| 15 | `Ornith-1.5-35B-A3B-Tier15.gguf` | 8.498 | 0.8358 ± 0.0045 |
| 16 | `Ornith-1.5-35B-A3B-Ternary.gguf` | 8.493 | 0.670706 ± 0.003823 |

![Size-KLD](size-kld.png)

Ось X графика — размер без MTP/NextN-слоёв (оценка VRAM); в таблицах выше — фактический размер файла (для скачивания).

## Бенчмарк tool-calling

Итоговый счёт tool-eval-bench v3.3.0 (Final Score, из 100) для каждого кванта, по порядку от tier1 до tier15 и в конце ternary:

![Benchmark scores by quant](benchmark-scores.png)

Условия: llama.cpp b14266-b81460e30, macOS arm64, temperature 0.0, thinking enabled, полный набор сценариев `all (69)`.

### Детальные карточки бенчмарка по квантам

| Квант | Счёт | Карточка |
|---|---:|---|
| Tier1 | 88 | ![Tier1 benchmark](png/tier1.png) |
| Tier2 | 88 | ![Tier2 benchmark](png/tier2.png) |
| Tier3 | 90 | ![Tier3 benchmark](png/tier3.png) |
| Tier4 | 89 | ![Tier4 benchmark](png/tier4.png) |
| Tier5 | 86 | ![Tier5 benchmark](png/tier5.png) |
| Tier6 | 88 | ![Tier6 benchmark](png/tier6.png) |
| Tier7 | 87 | ![Tier7 benchmark](png/tier7.png) |
| Tier8 | 88 | ![Tier8 benchmark](png/tier8.png) |
| Tier9 | 88 | ![Tier9 benchmark](png/tier9.png) |
| Tier10 | 89 | ![Tier10 benchmark](png/tier10.png) |
| Tier11 | 89 | ![Tier11 benchmark](png/tier11.png) |
| Tier12 | 83 | ![Tier12 benchmark](png/tier12.png) |
| Tier13 | 81 | ![Tier13 benchmark](png/tier13.png) |
| Tier14 | 83 | ![Tier14 benchmark](png/tier14.png) |
| Tier15 | 79 | ![Tier15 benchmark](png/tier15.png) |
| Ternary | 85 | ![Ternary benchmark](png/ternary.png) |

Квантование — mAPEX2 (per-tensor mix по 15-ступенчатой шкале), пакет mapex2 + llama-quantize (`--tensor-type-file`). Стандартные кванты — прямой вызов llama-quantize (без рецепта mapex2). KLD измерен `llama-perplexity --kl-divergence` против `base_logits.kld`, датасет `/Users/vasi.makarov/pr/dataset/combined_all_micro-light.txt`.