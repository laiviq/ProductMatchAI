# ProductMatch AI

ProductMatch AI проверяет, соответствует ли фотография товара текстовому описанию. В приложении Streamlit можно загрузить изображение, ввести описание, выбрать модель и получить результат проверки. Русские описания автоматически переводятся на английский на компьютере пользователя.

## Структура кода

| Каталог | Назначение |
|---|---|
| `app/` | Интерфейс Streamlit, обработка входных данных и перевод описаний |
| `src/data/` | Подготовка данных и формирование пар изображений и описаний |
| `src/models/` | CLIP, SigLIP, BLIP, FashionCLIP, CLIP + LoRA и каскад моделей |
| `src/training/` | Обучение адаптеров LoRA и классификатора |
| `src/evaluation/` | Расчёт метрик, калибровка моделей и формирование отчётов |
| `src/explainability/` | Построение карт значимости областей изображения |
| `scripts/` | Команды для подготовки данных, обучения и оценки моделей |
| `configs/` | Параметры экспериментов |
| `notebooks/` | Ноутбуки с этапами эксперимента |
| `tests/` | Автоматические тесты |

## Запуск

1. Установить Python 3.11. Клонировать репозиторий и перейти в папку проекта.

   ```bash
   git clone https://github.com/laiviq/ProductMatchAI.git
   cd ProductMatchAI
   ```

2. Создать и активировать виртуальное окружение.

   **macOS и Linux**

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

   **Windows (PowerShell)**

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Установить зависимости. Для запуска на CPU в Windows или Linux сначала установить CPU-версию PyTorch.

   ```bash
   python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
   ```

   На macOS с Apple Silicon сразу выполнить установку из `requirements.txt`.

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Запустить приложение из корня проекта.

   ```bash
   python -m streamlit run app/Home.py
   ```

5. Открыть в браузере [127.0.0.1:8501](http://127.0.0.1:8501).

В PyCharm можно выбрать интерпретатор из `.venv` и использовать конфигурацию **ProductMatch · Streamlit**. При первом обращении к модели её веса скачиваются с Hugging Face. Для раздела "Примеры" выполнить `python -m scripts.run --profile quick prepare` из корня проекта. Для запуска CLIP + LoRA, каскада и расчёта калиброванной вероятности сначала выполнить `python -m scripts.run --profile smoke all`.
