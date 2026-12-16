# Реализация моделей и происхождение весов

Все модели загружаются лениво, по одному экземпляру. `unload()` освобождает ссылки и кэш ускорителя. Выбор устройства: CUDA → Apple MPS → CPU. Локальная поставка использует float32; CUDA-пакеты не устанавливаются на macOS. Базовые веса являются внешним предобучением; собственное обучение проекта ограничено LoRA-адаптерами и двумя параметрами logistic head. Фактически выполненные эпохи и обновления записаны в `checkpoints/training_summary.json`.

| Модель | Источник | Raw score |
|---|---|---|
| CLIP ViT-B/16 | `openai/clip-vit-base-patch16` | косинус нормированных эмбеддингов |
| SigLIP B/16 | `google/siglip-base-patch16-224` | `exp(logit_scale) * cosine + logit_bias` |
| BLIP ITM | `Salesforce/blip-itm-base-coco` | `ITM_logit[1] - ITM_logit[0]` |
| FashionCLIP | `Marqo/marqo-fashionCLIP` через официальный OpenCLIP | косинус нормированных эмбеддингов |
| CLIP + LoRA | OpenAI CLIP и локальный `lora_best` | косинус после адаптации |

У SigLIP sigmoid от raw score использует исходно обученные масштаб и смещение; это native probability модели, которая всё равно требует проверки калибровки на домене товаров. У BLIP sigmoid разности двух логитов точно равен softmax по двум классам, положительный индекс — 1. Заголовок `itm_head` проверяется на размерность 2, форма результата — `(N,2)`. Вызов `use_itm_head=True` включает cross-attention; ITC-эмбеддинги BLIP не заменяют ITM-классификацию.

Косинусы CLIP, FashionCLIP и LoRA не являются вероятностями. Дополнительная калибровка использует validation. Ни один backend не делает softmax по единственной паре.

Обработка изображений и токенизация взяты из соответствующего официального checkpoint. CLIP ограничен 77 токенами, SigLIP — 64, BLIP — 35. Длинные описания обрезаются, что ограничивает применение к коммерческим карточкам. Модельные описания основного бенчмарка английские.

## Кэширование

Image encoder и text encoder выполняются независимо. Нормированные эмбеддинги сохраняются в `data/cache/<namespace>/{image,text}/<sha256>.npy`. Ключ изображения зависит от RGB-пикселей и размеров, ключ текста — от точной строки. Пространство имён включает имя, checkpoint и доступный commit revision модели; LoRA дополнительно включает содержимое адаптера и head, исключая использование старых эмбеддингов после обучения. Официальные загруженные snapshots находятся внутри проекта: `checkpoints/pretrained/{clip,siglip,blip,fashion_clip}`. Backend предпочитает эти локальные каталоги и читает `provenance.json` с идентификатором источника и commit revision; при отсутствии локального snapshot обращается к исходному Hugging Face ID. Для FashionCLIP используется официальный режим OpenCLIP `local-dir:`; каталог без весов отклоняется, чтобы исключить случайную инициализацию. Для вручную импортированных весов без provenance кэш различается по метаданным файлов; при ручной замене с сохранением размера/времени следует очистить `data/cache`. Во время обучения кэш эмбеддингов не применяется, иначе градиенты не достигли бы адаптеров.

## Собственное дообучение

`attach_lora` проверяет наличие `q_proj` и `v_proj` внутри `self_attn` одновременно в text и vision towers. Базовые параметры заморожены. Добавляются матрицы `A` и `B` ранга r=8: `W' = W + (alpha/r) BA`, alpha=16, dropout=0.05. Trainable tensors — только LoRA и параметры logistic head. Используется `BCEWithLogitsLoss(exp(s) cosine + b, y)`, где y=1 означает соответствие. Смешанные позитивные и негативные пары НЕ трактуются как диагонально положительный CLIP contrastive batch.

`lora_best` выбирается по validation BCE, `lora_last` сохраняет последний завершённый epoch. Оба содержат реальные адаптеры PEFT, head и состояние оптимизатора/RNG. `--resume checkpoints/lora_last` продолжает с границы эпохи; для продолжения увеличьте `training.epochs`. Resume из checkpoint с другой выборкой/конфигурацией представляет новый эксперимент и должен быть явно задокументирован. Точные исходные гиперпараметры записываются в checkpoint.

Число trainable/frozen параметров, норма фактического изменения адаптеров и количество изменённых tensors проверяются после обучения. Unit-тест на маленькой случайно инициализированной CLIP проверяет backprop, обновление адаптеров и идентичность save/reload; такие тестовые веса никогда не используются в бенчмарке и не объявляются экспериментом.

## Первоисточники

- [CLIP paper](https://arxiv.org/abs/2103.00020), [OpenAI CLIP](https://github.com/openai/CLIP).
- [SigLIP paper](https://arxiv.org/abs/2303.15343), [checkpoint](https://huggingface.co/google/siglip-base-patch16-224).
- [BLIP paper](https://arxiv.org/abs/2201.12086), [Transformers BLIP](https://huggingface.co/docs/transformers/model_doc/blip).
- [Marqo FashionCLIP](https://huggingface.co/Marqo/marqo-fashionCLIP), [OpenCLIP](https://github.com/mlfoundations/open_clip).
- [LoRA paper](https://arxiv.org/abs/2106.09685), [PEFT](https://huggingface.co/docs/peft/index).

FashionCLIP обучена авторами Marqo на модных товарах, а не нами. Публичные наборы могли пересекаться с её предобучением; отсутствие пересечения не доказано. CLIP и SigLIP различаются не только loss, но и данными/процедурой предобучения, поэтому сравнение checkpoints не изолирует причинный эффект функции потерь.
