# Источники моделей и данных

Код проекта использует предобученные модели и библиотеки их авторов.

| Компонент | Источник | Лицензия источника |
|---|---|---|
| CLIP | https://github.com/openai/CLIP | MIT |
| SigLIP / big_vision | https://github.com/google-research/big_vision | Apache 2.0 |
| BLIP | https://github.com/salesforce/BLIP | BSD 3-Clause |
| LAVIS, метод gradient-weighted cross-attention | https://github.com/salesforce/LAVIS | BSD 3-Clause |
| Marqo FashionCLIP | https://huggingface.co/Marqo/marqo-fashionCLIP | Apache 2.0 |
| Helsinki-NLP opus-mt-ru-en | https://huggingface.co/Helsinki-NLP/opus-mt-ru-en | Apache 2.0 |
| Fashion Product Images Dataset, Param Aggarwal | https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset | В карточке набора указана MIT |
| ZooClaw-Fashion, srpone / ZooClaw | https://huggingface.co/datasets/srpone/zooclaw-fashion-eval | CC BY-NC 4.0 |

Тексты лицензий моделей находятся в `licenses`. Ревизии скачанных весов указаны в `checkpoints/pretrained/*/provenance.json`.

Реализация BLIP-атрибуции в `src/explainability/blip_gradcam.py` адаптирует метод `compute_gradcam` из Salesforce LAVIS под Hugging Face Transformers. Источник: https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip_models/blip_image_text_matching.py.

ZooClaw в этой копии используется для некоммерческого учебного исследования с указанием источника. Условия CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/.

Исходные товарные фотографии и их каталожная разметка описаны в `docs/dataset.md`. Лицензия карточки Kaggle сама по себе не подтверждает права на все изображения исходного магазина.
