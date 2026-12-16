from io import BytesIO
from pathlib import Path
import pytest
from PIL import Image
from app.services.inference import load_image

ROOT=Path(__file__).resolve().parents[1]


def test_image_input_validation():
    source=BytesIO()
    Image.new('RGBA',(12,12),(30,70,200,100)).save(source,format='PNG')
    source.seek(0)
    assert load_image(source).mode=='RGB'
    with pytest.raises(ValueError):
        load_image(BytesIO(b'not an image'))
    source=BytesIO()
    Image.new('RGB',(2,2)).save(source,format='PNG'); source.seek(0)
    with pytest.raises(ValueError):
        load_image(source)


def test_all_streamlit_sections_render():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/'app/Home.py'),default_timeout=45).run()
    assert not app.exception
    next(button for button in app.button if button.label == 'Проверить соответствие').click().run()
    assert not app.exception
    assert any('Загрузите изображение' in value.value for value in app.warning)
    for section in ['Демонстрационные примеры','Сравнение архитектур','Датасет','Обучение','Об исследовании','README']:
        app.sidebar.radio[0].set_value(section).run()
        assert not app.exception, (section,[value.value for value in app.exception])

    assert any(value.value.strip() == (ROOT/'README.md').read_text(encoding='utf-8').strip() for value in app.markdown)
