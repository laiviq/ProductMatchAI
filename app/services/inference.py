from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image, ImageOps

MODEL_NAMES = {
    'clip': 'CLIP · ViT-B/16',
    'siglip': 'SigLIP · ViT-B/16',
    'blip': 'BLIP · ITM cross-attention',
    'fashion_clip': 'FashionCLIP · Marqo',
    'clip_lora': 'CLIP + LoRA · наше дообучение',
    'cascade': 'Cascade · bi-encoder → BLIP',
}


def load_image(source: Any) -> Image.Image:
    
    try:
        image = Image.open(source)
        image.load()
        if image.width < 8 or image.height < 8:
            raise ValueError('Размер изображения должен быть не меньше 8 × 8 пикселей.')
        if image.width * image.height > 40_000_000:
            raise ValueError('Слишком большое изображение: максимум 40 мегапикселей.')
        return ImageOps.exif_transpose(image).convert('RGB')
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Не удалось прочитать изображение. Используйте JPEG, PNG или WebP.') from exc


def synchronize() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


class InferenceService:
    
    def __init__(self, root: Path):
        self.root = root
        self.matcher = None
        self.name = None
        self._translation_cache = {}

    def release(self) -> None:
        if self.matcher is not None:
            self.matcher.unload()
        self.matcher, self.name = None, None
        gc.collect()

    def acquire(self, name: str):
        if self.name == name and self.matcher is not None:
            return self.matcher, 0.0
        self.release()
        from src.models.registry import create_matcher
        started = perf_counter()
        if name == 'cascade':
            from src.models.cascade import CascadeMatcher
            matcher = CascadeMatcher(config_path=self.root / 'reports/metrics/cascade_config.json', device='auto')
        else:
            matcher = create_matcher(
                name, device='auto',
                checkpoint_dir=str(self.root / 'checkpoints/lora_best'),
                cache_dir=str(self.root / 'data/cache'),
            )
        matcher.load()
        synchronize()
        self.matcher, self.name = matcher, name
        return matcher, perf_counter() - started

    def predict(self, name: str, image: Image.Image, text: str) -> dict:
        if not text.strip():
            raise ValueError('Введите описание товара.')
        matcher, load_seconds = self.acquire(name)
        synchronize()
        started = perf_counter()
        detail = matcher.predict_detail(image, text.strip()) if name == 'cascade' else None
        score = float(detail['raw_score']) if detail else float(matcher.predict_score(image, text.strip()))
        synchronize()
        elapsed = perf_counter() - started
        if not np.isfinite(score):
            raise ValueError('Модель вернула некорректный score.')
        result = dict(model=name, raw_score=score, probability=None, native_probability=None,
                      predicted_label=None, threshold=None, inference_seconds=elapsed,
                      load_seconds=load_seconds, device=str(matcher.device),
                      verdict='Требуется ручная модерация',
                      recommendation='Калибровка отсутствует. Сверьте изображение и описание вручную.')
        calibration_path = self.root / f'reports/metrics/{name}_calibration.json'
        if calibration_path.exists():
            from src.evaluation.calibration import ScoreCalibrator
            calibrator = ScoreCalibrator.load(calibration_path)
            probability = float(np.asarray(calibrator.predict([score])).reshape(-1)[0])
            params = json.loads(calibration_path.read_text())
            threshold = float(getattr(calibrator, 'threshold', params.get('threshold', 0.5)))
            label = int(probability >= threshold)
            result.update(probability=probability, threshold=threshold, predicted_label=label)
            
            if abs(probability - threshold) < 0.1:
                result.update(verdict='Требуется ручная модерация',
                              recommendation='Вероятность близка к порогу (±0,10). Рекомендуется проверка модератором.')
            elif label:
                result.update(verdict='Изображение соответствует описанию',
                              recommendation='Модель рекомендует пропустить карточку. Решение относится только к видимому содержимому.')
            else:
                result.update(verdict='Обнаружено вероятное несоответствие',
                              recommendation='Проверьте карточку перед публикацией. Бинарная модель не определяет точную причину ошибки.')
        if detail:
            label = detail.get('predicted_label')
            probability = detail.get('probability')
            decision = str(detail.get('decision', 'manual'))
            manual = label is None or decision in ('manual', 'review', 'manual_review')
            result.update(probability=probability, predicted_label=label, used_blip=detail.get('used_blip', False))
            if manual:
                result.update(verdict='Требуется ручная модерация', recommendation='Каскад отказался от автоматического решения. Проверьте карточку вручную.')
            elif int(label) == 1:
                result.update(verdict='Изображение соответствует описанию', recommendation='Каскад рекомендует пропустить карточку по сохранённой validation-политике.')
            else:
                result.update(verdict='Обнаружено вероятное несоответствие', recommendation='Каскад рекомендует проверить карточку перед публикацией.')
        if name in ('siglip', 'blip'):
            result['native_probability'] = float(1.0 / (1.0 + np.exp(-np.clip(score, -700, 700))))
        return result

    def prepare_description(self, text: str):
        
        from app.services.text import prepare_description
        key = text.strip() if isinstance(text, str) else text
        if isinstance(key, str) and key in self._translation_cache:
            return self._translation_cache[key]
        prepared = prepare_description(text, self.translate)
        if prepared.translated:
            if len(self._translation_cache) >= 128:
                self._translation_cache.pop(next(iter(self._translation_cache)))
            self._translation_cache[key] = prepared
        return prepared

    def translate(self, text: str) -> str:
        
        self.release()
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        local_checkpoint=self.root/'checkpoints/pretrained/translation'
        checkpoint = str(local_checkpoint) if (local_checkpoint/'pytorch_model.bin').exists() else 'Helsinki-NLP/opus-mt-ru-en'
        tokenizer = MarianTokenizer.from_pretrained(checkpoint)
        model = MarianMTModel.from_pretrained(checkpoint).eval()
        try:
            with torch.inference_mode():
                inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256)
                outputs = model.generate(**inputs, max_new_tokens=128)
            return tokenizer.decode(outputs[0], skip_special_tokens=True)
        finally:
            del model
            gc.collect()

    def word_sensitivity(self, image: Image.Image, text: str, max_words: int = 20) -> list[dict]:
        
        words = text.split()
        if len(words) < 2:
            return []
        reference = float(self.matcher.predict_score(image, text))
        candidates = [' '.join(words[:i] + words[i + 1:]) for i in range(min(len(words), max_words))]
        scores = self.matcher.predict_batch([image] * len(candidates), candidates)
        return [{'word': words[i], 'score_drop': reference - float(value)} for i, value in enumerate(scores)]
