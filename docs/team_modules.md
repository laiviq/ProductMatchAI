# Шесть модулей команды

Каждый участник отвечает за свой модуль: запускает код, объясняет метод и показывает результаты. Описание модулей и интерфейсов — в `docs/architecture.md`.

| Модуль | Задачи и алгоритмы | Основные файлы | Эксперимент и результат |
|---|---|---|---|
| 1. Data Engineering | Загрузка источника, очистка, image decode, exact/perceptual duplicates, split до pair generation, шаблоны, контрфактуальные атрибуты | `src/data/`, `data/processed/`, `docs/dataset.md`, notebook 01 | Аудит утечек, размеры выборок, EDA и review sheet; факты в `audit.json` |
| 2. CLIP и контроли | ViT/text encoders, L2, cosine, batching, caching, majority и TF-IDF Logistic Regression | `src/models/clip.py`, `src/evaluation/`, notebook 02 | Zero-shot CLIP и text-only на едином test; прогнозы и метрики в reports |
| 3. SigLIP и калибровка | Pairwise sigmoid, scale/bias, Platt scaling, threshold, reliability, ECE/Brier | `src/models/siglip.py`, `src/evaluation/calibration.py`, notebook 03 | Native vs calibrated probabilities; гипотеза проверяется без заранее заданного вывода |
| 4. BLIP и cross-attention | Совместное кодирование, ITM head с двумя logits, positive index 1 | `src/models/blip.py`, notebook 04 | ITM-оценка, ошибки и стоимость cross-attention |
| 5. LoRA и FashionCLIP | OpenCLIP industry baseline, low-rank attention adapters, BCE, early stopping, checkpoint/resume | `src/models/fashion_clip.py`, `clip_lora.py`, `src/training/lora.py`, notebooks 05–06 | История обучения, обновление адаптеров, лучший checkpoint, сравнение до/после |
| 6. XAI, Benchmark и Cascade | Occlusion, counterfactual, product-group bootstrap, mismatches-target metrics, маршрутизация и coverage | `src/explainability/`, `src/evaluation/`, `src/models/cascade.py`, notebooks 07–08 | Единая таблица, карты чувствительности, доля BLIP, качество автоматических решений |

## Общие обязанности

Изменение данных требует повторной калибровки и оценки всех сравниваемых моделей. Гиперпараметры подбираем по validation, test оставляем для оценки. Все выводы сопровождаются ссылкой на файл реального результата. Модельные raw scores не сравниваются как вероятности.

Участник 1 отвечает за воспроизводимость пар; участник 2 — за контрольный уровень и текстовые артефакты; участник 3 — за интерпретацию вероятностей; участник 4 — за правильность ITM head; участник 5 — за обучение адаптеров и проверку сохранённых весов; участник 6 — за общий протокол и демонстрацию. Интерфейс `app/Home.py` связывает эти результаты и не заменяет исследовательский пайплайн.

## Минимальный план выступления

Каждому модулю отводится около двух минут: проблема → метод → файл/ноутбук → фактический результат → ограничение. На общих вопросах участники используют единые обозначения: `y=1` — match, `y=0` — mismatch, а целевое событие detection-метрик — mismatch.
