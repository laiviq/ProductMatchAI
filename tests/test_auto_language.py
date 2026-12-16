from pathlib import Path
from io import BytesIO
import json
from unittest.mock import Mock
import pytest
from PIL import Image
from app.services.text import contains_russian, prepare_description
from app.services.inference import InferenceService

ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('text', ['Белая рубашка', 'Ёлочная игрушка', 'Nike, чёрные, size 42'])
def test_russian_and_mixed_text_are_translated(text):
    translate = Mock(return_value='A white shirt')
    result = prepare_description(text, translate)
    assert result.original == text and result.model_text == 'A white shirt' and result.translated
    translate.assert_called_once_with(text)

@pytest.mark.parametrize('text', ['A white shirt', 'Nike Air Max size 42', 'SKU-123 / XL'])
def test_english_does_not_load_translator(text):
    translate = Mock(side_effect=AssertionError('Should not translate English'))
    result = prepare_description(text, translate)
    assert result.model_text == text and not result.translated
    translate.assert_not_called()

def test_empty_or_failed_translation_is_not_sent_to_matcher():
    for value in ['', '   ', None]:
        with pytest.raises(ValueError): prepare_description(value, Mock())
    with pytest.raises(ValueError): prepare_description('Рубашка', lambda _: '')
    with pytest.raises(RuntimeError, match='unavailable'):
        prepare_description('Рубашка', Mock(side_effect=RuntimeError('unavailable')))

def test_repeated_russian_description_reuses_translation(monkeypatch):
    service = InferenceService(ROOT)
    translator = Mock(return_value='A white shirt')
    monkeypatch.setattr(service, 'translate', translator)
    first = service.prepare_description('Белая рубашка')
    assert service.prepare_description('  Белая рубашка  ') == first
    assert service.prepare_description('A white shirt').translated is False
    translator.assert_called_once()

def test_ui_translates_before_inference_without_checkbox(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    content = BytesIO(); Image.new('RGB', (12,12), 'white').save(content, format='PNG')
    monkeypatch.setattr(st, 'file_uploader', lambda *args, **kwargs: BytesIO(content.getvalue()))
    translated, matched = [], []
    def translate(self, text):
        translated.append(text); return 'A white striped shirt.'
    def predict(self, name, image, text):
        matched.append(text)
        return {'model':name,'raw_score':.2,'probability':.8,'predicted_label':1,'inference_seconds':.01,'load_seconds':0.,'device':'cpu','verdict':'Изображение соответствует описанию','recommendation':'Проверка завершена.','threshold':.5,'native_probability':None}
    monkeypatch.setattr(InferenceService,'translate',translate)
    monkeypatch.setattr(InferenceService,'predict',predict)
    app=AppTest.from_file(str(ROOT/'app/Home.py'),default_timeout=30).run()
    next(x for x in app.text_area if x.label=='Описание товара').set_value('Белая рубашка в полоску').run()
    next(x for x in app.button if x.label=='Проверить соответствие').click().run()
    assert not app.exception and not app.error
    assert translated == ['Белая рубашка в полоску'] and matched == ['A white striped shirt.']
    assert not any('Перевести' in x.label for x in app.checkbox)
    assert any('На английском:' in x.value for x in app.markdown)

@pytest.mark.integration
def test_real_russian_card_automatic_translation(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    if not (ROOT/'checkpoints/pretrained/translation/pytorch_model.bin').exists():
        pytest.skip('Requires the downloaded local translator')
    image=(ROOT/'data/raw/images/12004.jpg').read_bytes()
    monkeypatch.setattr(st,'file_uploader',lambda *args,**kwargs: BytesIO(image))
    app=AppTest.from_file(str(ROOT/'app/Home.py'),default_timeout=60).run()
    next(x for x in app.text_area if x.label=='Описание товара').set_value('Белая рубашка в полоску').run()
    next(x for x in app.selectbox if x.label=='Модель').set_value('siglip').run()
    next(x for x in app.button if x.label=='Проверить соответствие').click().run()
    assert not app.exception,[x.value for x in app.exception]
    assert not app.error,[x.value for x in app.error]
    service=app.session_state['inference_service']
    prepared=service.prepare_description('Белая рубашка в полоску')
    assert prepared.translated and prepared.model_text and not contains_russian(prepared.model_text)
    metrics={x.label:x.value for x in app.metric}
    assert 'Вероятность соответствия' in metrics and metrics['Вероятность соответствия']!='Не рассчитана'
    (ROOT/'reports/metrics/auto_translation_smoke.json').write_text(json.dumps({'source':prepared.original,'translation':prepared.model_text,'automatic':True,'model':'siglip','metrics':metrics,'passed':True},ensure_ascii=False,indent=2))
    service.release()
