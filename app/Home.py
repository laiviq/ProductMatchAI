from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app.components.style import apply_style, hero
from app.components import charts
from app.services.inference import InferenceService, MODEL_NAMES, load_image

st.set_page_config(page_title='ProductMatch AI', layout='wide', initial_sidebar_state='auto')
apply_style()

MODEL_NAMES = {
    'clip': 'CLIP', 'siglip': 'SigLIP', 'blip': 'BLIP',
    'fashion_clip': 'FashionCLIP', 'clip_lora': 'CLIP + LoRA', 'cascade': 'Каскад',
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def service() -> InferenceService:
    existing = st.session_state.get('inference_service')
    if existing is None or not isinstance(existing, InferenceService):
        if existing is not None:
            existing.release()
        st.session_state.inference_service = InferenceService(ROOT)
    return st.session_state.inference_service


def available_models() -> list[str]:
    names = ['clip', 'siglip', 'blip', 'fashion_clip']
    if (ROOT / 'checkpoints/lora_best/adapter_config.json').exists():
        names.append('clip_lora')
    if (ROOT / 'reports/metrics/cascade_config.json').exists():
        names.append('cascade')
    return names


def predictions() -> dict[str, pd.DataFrame]:
    frames = {}
    for path in sorted((ROOT / 'reports/predictions').glob('*_test.csv')):
        frame = read_csv(path)
        if {'label', 'probability', 'predicted_label'}.issubset(frame):
            frames[path.stem.removesuffix('_test')] = frame
    return frames


def show_result(result: dict):
    if result['verdict'].startswith('Изображение соответствует'):
        st.success('Соответствует описанию')
    elif result['verdict'].startswith('Обнаружено'):
        st.error('Есть несоответствие')
    else:
        st.warning('Нужна ручная проверка')
    columns = st.columns(2)
    columns[0].metric('Вероятность соответствия', f"{result['probability']:.1%}" if result['probability'] is not None else 'Не рассчитана')
    columns[1].metric('Время проверки', f"{result['inference_seconds'] * 1000:.0f} мс")
    with st.expander('Подробности результата'):
        technical = st.columns(3)
        technical[0].metric('Raw score', f"{result['raw_score']:.4f}")
        technical[1].metric('Класс', str(result['predicted_label']) if result['predicted_label'] in (0, 1) else 'Ручная проверка')
        technical[2].metric('Загрузка модели', f"{result['load_seconds']:.2f} с")
        st.write(result['recommendation'])
        st.caption(f"Устройство: {result['device']}. 1 — соответствие, 0 — несоответствие.")


def run_check(image, text: str, selected: str, compare: bool, heatmap: bool, counterfactual: str = '', words: bool = False, xai_word: str = ''):
    names = available_models() if compare else [selected]
    results = []
    for name in names:
        try:
            with st.spinner(f"Проверяем · {MODEL_NAMES.get(name, name)}"):
                result = service().predict(name, image, text)
            results.append(result)
            if not compare:
                show_result(result)
            if heatmap and not compare:
                if name == 'cascade':
                    st.info('Для атрибуции выберите отдельную архитектуру: маршрутизация каскада меняется при окклюзии.')
                else:
                    from src.explainability.occlusion import explain as occlusion
                    def explain(matcher, image, text, grid=4):
                        if name == 'blip':
                            try:
                                from src.explainability.blip_gradcam import explain_blip
                                value = explain_blip(matcher, image, text, word=xai_word.strip() or None)
                                if value.get('all_zero_map'):
                                    st.warning('У выбранного score нет положительной градиентной поддержки на этом слое: карта нулевая.')
                                return value
                            except (RuntimeError, ValueError, TypeError) as error:
                                st.warning(f'Градиентная атрибуция BLIP недоступна ({error}); используется occlusion sensitivity.')
                        return occlusion(matcher, image, text, grid=grid)
                    with st.spinner('Вычисляется карта значимости выбранного score…'):
                        evidence = explain(service().matcher, image, text, grid=4)
                    st.markdown('### Значимые области')
                    st.caption(f"Метод: {evidence.get('method', 'occlusion sensitivity')}. Цель — raw matching score; "
                               'яркость показывает чувствительность выбранного score, а не точную причину несоответствия.')
                    columns = st.columns(3)
                    columns[0].image(image, caption='Исходное изображение', use_container_width=True)
                    columns[1].plotly_chart(charts.layout(px.imshow(np.asarray(evidence['heatmap']), color_continuous_scale='Turbo'), evidence.get('method', 'Карта значимости')), use_container_width=True)
                    columns[2].image(evidence['overlay'], caption='Overlay · исходное описание', use_container_width=True)
                    if counterfactual.strip():
                        with st.spinner('Строится карта для изменённого описания…'):
                            changed = explain(service().matcher, image, counterfactual, grid=4)
                        st.write('Контрфактуальное описание:', counterfactual)
                        columns = st.columns(2)
                        columns[0].image(changed['overlay'], caption=f"Изменённый текст · score {changed['base_score']:.4f}", use_container_width=True)
                        if np.asarray(changed['heatmap']).shape == np.asarray(evidence['heatmap']).shape:
                            delta = np.asarray(changed['heatmap']) - np.asarray(evidence['heatmap'])
                            columns[1].plotly_chart(charts.layout(px.imshow(delta, color_continuous_scale='RdBu', color_continuous_midpoint=0), 'Разность карт'), use_container_width=True)
                        else:
                            columns[1].info('Карты построены разными методами: попиксельное вычитание не выполняется.')
                    if words:
                        word_frame = pd.DataFrame(service().word_sensitivity(image, text))
                        if not word_frame.empty:
                            st.plotly_chart(charts.layout(px.bar(word_frame, x='word', y='score_drop', color_discrete_sequence=['#70775b']), 'Изменение score при удалении слова'), use_container_width=True)
                            st.caption('Leave-one-word-out ablation. Удаление слова может менять грамматику; это чувствительность модели, а не доказанная причинность.')
        except Exception as exc:
            st.error(f"Не удалось выполнить {MODEL_NAMES.get(name, name)}: {type(exc).__name__}: {exc}")
            st.caption('Проверьте доступ к Hugging Face и наличие весов. Диагностика: python -m scripts.run --profile smoke smoke-models')
        finally:
            if compare:
                service().release()
    if compare and results:
        st.markdown('### Сравнение на одной карточке')
        st.dataframe(pd.DataFrame(results)[['model', 'raw_score', 'probability', 'predicted_label', 'inference_seconds', 'load_seconds', 'verdict']], hide_index=True, use_container_width=True)
        st.caption('В таблице отдельно показаны время проверки и загрузки модели.')


with st.sidebar:
    st.markdown('<div class="pm-brand">ProductMatch AI</div>', unsafe_allow_html=True)
    sections = {
        'Проверка карточки': 'Проверка',
        'Демонстрационные примеры': 'Примеры',
        'Сравнение архитектур': 'Сравнение',
        'Датасет': 'Данные',
        'Обучение': 'Обучение',
        'Об исследовании': 'О проекте',
        'README': 'README',
    }
    section = st.radio('Раздел', list(sections), format_func=sections.get, label_visibility='collapsed')
    with st.expander('Настройки'):
        if st.button('Освободить память моделей', use_container_width=True):
            service().release()
            st.success('Память освобождена')

if section == 'Проверка карточки':
    hero('Проверка карточки')
    left, right = st.columns([1, 1.15], gap='large')
    with left:
        with st.container():
            st.markdown('### Фотография')
            uploaded = st.file_uploader('Фотография товара', type=['jpg', 'jpeg', 'png', 'webp'], label_visibility='collapsed')
            image = None
            if uploaded is not None:
                try:
                    image = load_image(uploaded)
                    st.image(image, use_container_width=True)
                except ValueError as exc:
                    st.error(str(exc))
    with right:
        with st.container():
            st.markdown('### Описание')
            text = st.text_area('Описание товара', placeholder='Белая рубашка в полоску', height=150, label_visibility='collapsed', help='Можно писать по-русски или по-английски.')
            selected = st.selectbox('Модель', available_models(), format_func=lambda value: MODEL_NAMES.get(value, value))
            compare = st.checkbox('Сравнить модели')
            with st.expander('Дополнительно'):
                heatmap = st.checkbox('Показать значимые области', disabled=compare)
                counterfactual, words, xai_word = '', False, ''
                if heatmap and not compare:
                    counterfactual = st.text_input('Сравнить с другим описанием', placeholder='Красная рубашка в полоску')
                    words = st.checkbox('Проверить отдельные слова')
                    if selected == 'blip':
                        xai_word = st.text_input('Слово или фраза', help='Оставьте пустым для анализа всего описания.')
            clicked = st.button('Проверить соответствие', type='primary', use_container_width=True)
    if clicked:
        if image is None or not text.strip():
            st.warning('Загрузите изображение и введите описание товара.')
        else:
            try:
                with st.spinner('Проверяем описание…'):
                    prepared = service().prepare_description(text)
                    alternative = service().prepare_description(counterfactual) if counterfactual.strip() else None
                    selected_word = service().prepare_description(xai_word) if xai_word.strip() else None
            except Exception as exc:
                st.error(f'Не получилось перевести описание: {exc}')
            else:
                translated_parts = [('Описание', prepared)]
                if alternative is not None:
                    translated_parts.append(('Второе описание', alternative))
                if selected_word is not None:
                    translated_parts.append(('Слово или фраза', selected_word))
                if any(value.translated for _, value in translated_parts):
                    with st.expander('Перевод'):
                        for label, value in translated_parts:
                            if value.translated:
                                st.write(f'{label}:', value.original)
                                st.write('На английском:', value.model_text)
                run_check(
                    image, prepared.model_text, selected, compare, heatmap,
                    alternative.model_text if alternative is not None else '', words,
                    selected_word.model_text if selected_word is not None else '',
                )

elif section == 'Демонстрационные примеры':
    hero('Примеры')
    frame = read_csv(ROOT / 'data/processed/test.csv')
    if frame.empty:
        st.info('Сначала подготовьте данные: python -m scripts.run --profile quick prepare')
    else:
        pred = predictions()
        groups = {'Корректная карточка': frame[frame.label == 1]}
        if 'negative_type' in frame:
            groups['Несовпадение категории'] = frame[frame.negative_type.astype(str).str.contains('easy', case=False)]
        if 'changed_attribute' in frame:
            groups['Несовпадение цвета'] = frame[frame.changed_attribute.astype(str).str.contains('colo', case=False)]
            groups['Несовпадение типа изделия'] = frame[(frame.label == 0) & frame.negative_type.astype(str).str.contains('hard', case=False) & frame.changed_attribute.astype(str).str.contains('type|article', case=False)]
        if 'clip_lora' in pred:
            errors = pred['clip_lora']
            ids = errors.loc[errors.label != errors.predicted_label, 'pair_id']
            groups['Ошибка дообученной модели'] = frame[frame.pair_id.isin(ids)]
        if len(pred) >= 2:
            joined = None
            for name, values in pred.items():
                if name not in ('clip','siglip','blip','fashion_clip','clip_lora'):
                    continue
                single = values[['pair_id', 'predicted_label']].rename(columns={'predicted_label': name}).set_index('pair_id')
                joined = single if joined is None else joined.join(single, how='inner')
            if joined is not None:
                groups['Разногласие моделей'] = frame[frame.pair_id.isin(joined.index[joined.nunique(axis=1) > 1])]
        label = st.selectbox('Сценарий', list(groups))
        examples = groups[label]
        if examples.empty:
            st.info('Для этого сценария пока нет примера.')
        else:
            pair_id = st.selectbox('Тестовая пара', examples.pair_id.tolist())
            row = examples[examples.pair_id == pair_id].iloc[0]
            image_path = ROOT / str(row.image_path)
            if image_path.exists():
                image = load_image(image_path)
                cols = st.columns([1, 1.2], gap='large')
                cols[0].image(image, use_container_width=True)
                with cols[1]:
                    st.markdown('### ' + str(row.text))
                    st.write('Истинная метка:', 'Соответствие · 1' if row.label else 'Несоответствие · 0')
                    st.caption(f"ID товара: {row.product_id} · пара: {row.pair_id} · категория: {row.get('category', '—')}")
                    if row.label == 0:
                        st.write('Изменённый атрибут:', row.get('changed_attribute', '—'))
                        st.write('Исходное / изменённое:', row.get('original_attribute', '—'), '/', row.get('modified_attribute', '—'))
                    selected = st.selectbox('Архитектура', available_models(), format_func=lambda value: MODEL_NAMES.get(value, value))
                    if st.button('Проверить этот пример', type='primary'):
                        run_check(image, str(row.text), selected, False, False)
            else:
                st.error(f'Отсутствует исходное изображение: {row.image_path}')

elif section == 'Сравнение архитектур':
    hero('Сравнение моделей')
    comparison = read_csv(ROOT / 'reports/metrics/comparison.csv')
    frames = predictions()
    if comparison.empty:
        st.info('Результатов пока нет. Запустите: python -m scripts.run --profile quick benchmark')
    else:
        if 'model' not in comparison and 'name' in comparison:
            comparison = comparison.rename(columns={'name': 'model'})
        st.dataframe(comparison, hide_index=True, use_container_width=True)
        st.download_button('Скачать таблицу CSV', comparison.to_csv(index=False).encode(), 'productmatch_comparison.csv', 'text/csv')
        cols = st.columns(2)
        for col, metric, title in zip(cols, ['accuracy', 'f1'], ['Accuracy', 'F1 · несоответствие']):
            if metric in comparison and 'model' in comparison:
                col.plotly_chart(charts.comparison(comparison, metric, title), use_container_width=True)
        if frames:
            cols = st.columns(2)
            cols[0].plotly_chart(charts.curve(frames, 'roc'), use_container_width=True)
            cols[1].plotly_chart(charts.curve(frames, 'pr'), use_container_width=True)
            st.plotly_chart(charts.reliability(frames), use_container_width=True)
            selected = st.selectbox('Матрица ошибок и срезы', list(frames))
            values = frames[selected]
            st.plotly_chart(charts.confusion(values, selected), use_container_width=True)
            if 'negative_type' in values:
                rows = []
                for negative_type in values.negative_type.fillna('positive').unique():
                    subset = values[values.negative_type.fillna('positive') == negative_type]
                    rows.append({'Тип пары': negative_type, 'Пар': len(subset), 'Accuracy': (subset.label == subset.predicted_label).mean()})
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption('Срезы «positive + easy», «positive + hard» и категории представлены в выгрузках reports/metrics. ' 
                       'Accuracy отдельно по типу пары не заменяет оценку на двух классах.')
        latency_columns = [column for column in comparison if 'latency' in column or 'throughput' in column]
        if latency_columns and 'model' in comparison:
            metric = st.selectbox('Скорость', latency_columns)
            st.plotly_chart(charts.comparison(comparison, metric, metric), use_container_width=True)
        if 'model' in comparison and comparison.model.astype(str).str.contains('cascade').any():
            st.markdown('### Каскад и отказ от автоматического решения')
            st.dataframe(comparison[comparison.model.astype(str).str.contains('cascade')], hide_index=True, use_container_width=True)
            st.caption('Оценивайте coverage, качество автоматически обработанных пар и долю BLIP вместе с общей точностью. ' 
                       'Отправленные модератору случаи остаются в общем знаменателе.')
    summary_path = ROOT / 'reports/metrics/summary.json'
    if summary_path.exists():
        with st.expander('Параметры эксперимента'):
            st.json(read_json(summary_path))

elif section == 'Датасет':
    hero('Данные')
    frames = {split: read_csv(ROOT / f'data/processed/{split}.csv') for split in ['train', 'validation', 'test']}
    populated = {key: value for key, value in frames.items() if not value.empty}
    if not populated:
        st.info('Манифесты пока отсутствуют. Запустите prepare для выбранного профиля.')
    else:
        columns = st.columns(len(populated))
        for column, (split, frame) in zip(columns, populated.items()):
            column.metric(split, f'{len(frame):,} пар', f'{frame.product_id.nunique():,} товаров', delta_color='off')
        combined = pd.concat(populated.values(), ignore_index=True)
        cols = st.columns(2)
        cols[0].plotly_chart(charts.distribution(combined, 'label', 'Классы · 1 = соответствие'), use_container_width=True)
        if 'category' in combined:
            cols[1].plotly_chart(charts.distribution(combined, 'category', 'Категории товаров'), use_container_width=True)
        cols = st.columns(2)
        if 'negative_type' in combined:
            cols[0].plotly_chart(charts.distribution(combined, 'negative_type', 'Типы пар'), use_container_width=True)
        if 'changed_attribute' in combined:
            cols[1].plotly_chart(charts.distribution(combined[combined.label == 0], 'changed_attribute', 'Изменяемые атрибуты'), use_container_width=True)
        split = st.selectbox('Манифест', list(populated))
        st.dataframe(populated[split], hide_index=True, use_container_width=True)
        st.download_button('Скачать манифест', populated[split].to_csv(index=False).encode(), f'{split}.csv', 'text/csv')
    audit = read_json(ROOT / 'data/processed/audit.json')
    if audit:
        with st.expander('Аудит данных'):
            st.json(audit)
    st.markdown('**Источник:** [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset). ' 
                'Дополнительная оценка: [ZooClaw-Fashion](https://huggingface.co/datasets/srpone/zooclaw-fashion-eval). ' 
                'Нерелевантный результат поиска не считается гарантированным негативом. Условия использования описаны в docs/dataset.md.')

elif section == 'Обучение':
    hero('Обучение LoRA')
    history = read_csv(ROOT / 'checkpoints/history.csv')
    if history.empty:
        st.info('Истории обучения пока нет. Запустите: python -m scripts.run --profile quick train')
    else:
        st.dataframe(history, hide_index=True, use_container_width=True)
        losses = [column for column in history if 'loss' in column and pd.api.types.is_numeric_dtype(history[column])]
        if losses:
            axis = 'epoch' if 'epoch' in history else history.columns[0]
            st.plotly_chart(charts.layout(px.line(history, x=axis, y=losses, markers=True, color_discrete_sequence=charts.COLORS), 'Train / validation loss'), use_container_width=True)
        metric_columns = [column for column in history if any(metric in column for metric in ['accuracy', 'auc', 'f1'])]
        if metric_columns:
            st.plotly_chart(charts.layout(px.line(history, x='epoch' if 'epoch' in history else history.columns[0], y=metric_columns, markers=True, color_discrete_sequence=charts.COLORS), 'Метрики по эпохам'), use_container_width=True)
    checkpoint = ROOT / 'checkpoints/lora_best'
    if checkpoint.exists():
        st.write('Лучший checkpoint: `checkpoints/lora_best`')
        for filename in ['adapter_config.json', 'training_summary.json', 'metadata.json', 'training_state.json']:
            path = checkpoint / filename
            if path.exists():
                with st.expander(filename):
                    st.json(read_json(path))
    for path in [ROOT / 'checkpoints/training_summary.json', ROOT / 'reports/metrics/training_summary.json']:
        if path.exists():
            with st.expander('Параметры обучения'):
                st.json(read_json(path))
    with st.expander('Конфигурации запуска'):
        profiles = list((ROOT / 'configs').glob('*.yaml'))
        if profiles:
            selected_profile = st.selectbox('Профиль', profiles, format_func=lambda path: path.stem)
            st.code(selected_profile.read_text(), language='yaml')

elif section == 'README':
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    st.markdown(readme)
    st.download_button('Скачать README', readme, file_name='README.md', mime='text/markdown')

else:
    hero('О проекте')
    st.markdown('### Постановка задачи')
    st.write('По фотографии и описанию требуется определить соответствие: 1 — соответствует, 0 — несоответствие. ' 
             'Бизнес-сценарий — предварительная модерация карточек Wildberries и Ozon. Модель проверяет видимые признаки; ' 
             'она не подтверждает состав ткани, подлинность бренда, размер или происхождение товара.')
    st.markdown('### Двухбашенная архитектура · CLIP / SigLIP / FashionCLIP')
    st.graphviz_chart('digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f1f0e9", color="#b9bbac", fontname="Arial"]; image [label="Изображение"]; vision [label="Vision Transformer"]; text [label="Описание"]; encoder [label="Text Encoder"]; score [label="Нормализация\nCosine / pair logit"]; image -> vision -> score; text -> encoder -> score; }')
    st.write('CLIP обучается контрастивно: правильная пара конкурирует с другими парами батча через softmax. ' 
             'SigLIP использует независимую sigmoid-потерю для каждой пары. Готовые checkpoints также отличаются данными и процедурой предобучения, ' 
             'поэтому сравнение не изолирует влияние одной функции потерь. FashionCLIP — отраслевой бейзлайн Marqo на базе OpenCLIP.')
    st.markdown('### BLIP ITM · взаимодействие модальностей')
    st.graphviz_chart('digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f3eeea", color="#c3b4a9", fontname="Arial"]; image [label="Изображение → ViT"]; text [label="Токены описания"]; cross [label="Cross-attention\nТекст ↔ патчи"]; head [label="ITM head\n2 логита"]; result [label="Softmax · класс 1"]; image -> cross; text -> cross; cross -> head -> result; }')
    st.write('В BLIP текстовые признаки обращаются к визуальным токенам через cross-attention. ' 
             'ITM head возвращает два логита; positive class имеет индекс 1. Это дороже независимого кодирования, но моделирует взаимодействие изображения и текста.')
    st.markdown('### LoRA и наш эксперимент')
    st.latex(r'W^\prime = W + \frac{\alpha}{r}BA,\quad \operatorname{rank}(BA)\leq r')
    st.write('LoRA добавляет низкоранговые обучаемые матрицы в attention-проекции CLIP. ' 
             'Базовые веса заморожены; BCE обучает score различать положительные и отрицательные пары. ' 
             'Факт дообучения подтверждается сохранёнными адаптерами, историей и изменением их весов.')
    st.markdown('### Каскад и калибровка')
    st.graphviz_chart('digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eceee5", color="#b6bea3", fontname="Arial"]; fast [label="Быстрая модель"]; route [label="Неоднозначно?"]; blip [label="BLIP ITM"]; decision [label="Автоматическое решение\nили модератор"]; fast -> route; route -> blip [label="Да"]; route -> decision [label="Нет"]; blip -> decision; }')
    st.write('Platt scaling преобразует score в оценку вероятности по validation. На той же выборке выбираются рабочие пороги. ' 
             'Test используется только для оценки. Каскад вызывает BLIP на неоднозначных случаях и учитывает долю ручной модерации.')
    st.markdown('### Объяснимость и ограничения')
    st.write('Occlusion sensitivity закрывает участки изображения и измеряет изменение matching score. ' 
             'Это карта чувствительности, не Grad-CAM и не доказательство конкретной причины ошибки. ' 
             'Небольшой локальный эксперимент, шумные метаданные, контрфактуальные негативы и возможное пересечение с предобучением ' 
             'ограничивают перенос результатов на реальные маркетплейсы.')
    st.markdown('**Документация:** README.md, docs/architecture.md, docs/mathematics.md, docs/defense_guide.md. ' 
                '**Первоисточники:** [CLIP](https://arxiv.org/abs/2103.00020), [SigLIP](https://arxiv.org/abs/2303.15343), ' 
                '[BLIP](https://arxiv.org/abs/2201.12086), [LoRA](https://arxiv.org/abs/2106.09685), ' 
                '[Marqo FashionCLIP](https://huggingface.co/Marqo/marqo-fashionCLIP).')

