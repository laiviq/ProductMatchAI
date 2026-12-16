from pathlib import Path
import json
import pytest
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.integration
@pytest.mark.parametrize('name',['clip_lora','cascade'])
def test_real_demo_button(name):
    if not (ROOT/'checkpoints/lora_best/adapter_model.safetensors').exists():
        pytest.skip('Requires the real trained local adapter')
    app=AppTest.from_file(str(ROOT/'app/Home.py'),default_timeout=60).run()
    app.sidebar.radio[0].set_value('Демонстрационные примеры').run()
    next(x for x in app.selectbox if x.label=='Архитектура').set_value(name).run()
    next(x for x in app.button if x.label=='Проверить этот пример').click().run()
    assert not app.exception,[x.value for x in app.exception]
    errors = [notice.value for notice in app.error if notice.value != 'Есть несоответствие']
    assert not errors, errors
    metric={x.label:x.value for x in app.metric}
    assert 'Raw score' in metric and 'Вероятность соответствия' in metric
    record={'model':name,'demo_button_passed':True,'metrics':metric,'success_messages':[x.value for x in app.success],'warning_messages':[x.value for x in app.warning]}
    (ROOT/f'reports/metrics/ui_{name}_smoke.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    if 'inference_service' in app.session_state:app.session_state['inference_service'].release()
