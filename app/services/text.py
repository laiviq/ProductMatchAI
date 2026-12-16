from dataclasses import dataclass
import re
from typing import Callable

_RUSSIAN = re.compile(r'[а-яё]', re.IGNORECASE)


@dataclass(frozen=True)
class PreparedDescription:
    original: str
    model_text: str
    translated: bool


def contains_russian(text: str) -> bool:
    
    return bool(_RUSSIAN.search(text))


def prepare_description(text: str, translator: Callable[[str], str]) -> PreparedDescription:
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Введите описание товара.')
    original = text.strip()
    if not contains_russian(original):
        return PreparedDescription(original, original, False)
    translated = translator(original)
    if not isinstance(translated, str) or not translated.strip():
        raise ValueError('Не получилось перевести описание.')
    return PreparedDescription(original, translated.strip(), True)
