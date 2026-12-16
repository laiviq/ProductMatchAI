from __future__ import annotations
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

BLUE = '#70775b'
COLORS = ['#626b50', '#a88159', '#86817c', '#9d685c', '#a8ac90', '#574f47']


def layout(fig, title=None):
    fig.update_layout(template='plotly_white', title=title, font=dict(family='Helvetica Neue, Arial, sans-serif', color='#4c4a43'),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=12, r=16, t=48, b=24), legend=dict(orientation='h', y=-.2),
                      colorway=COLORS)
    return fig


def distribution(frame, column, title):
    counts = frame[column].fillna('Не указан').value_counts().rename_axis(column).reset_index(name='Количество')
    return layout(px.bar(counts, x=column, y='Количество', color_discrete_sequence=[BLUE]), title)


def comparison(frame, metric, title):
    subset = frame[['model', metric]].dropna()
    return layout(px.bar(subset, x='model', y=metric, color='model', color_discrete_sequence=COLORS,
                         text_auto='.3f'), title)


def curve(frames, kind='roc'):
    fig = go.Figure()
    for i, (name, frame) in enumerate(frames.items()):
        if frame.label.nunique() != 2 or 'probability' not in frame:
            continue
        y = 1 - frame.label.to_numpy()  
        p = 1 - frame.probability.to_numpy()
        if kind == 'roc':
            x, values, _ = roc_curve(y, p)
        else:
            values, x, _ = precision_recall_curve(y, p)
        fig.add_scatter(x=x, y=values, mode='lines', name=name, line=dict(color=COLORS[i % len(COLORS)], width=2.3))
    if kind == 'roc':
        fig.add_scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dot', color='#b6c0cf'), showlegend=False)
        fig.update_xaxes(title='False Positive Rate · несоответствие')
        fig.update_yaxes(title='Recall · несоответствие')
    else:
        fig.update_xaxes(title='Recall · несоответствие')
        fig.update_yaxes(title='Precision · несоответствие')
    return layout(fig, 'ROC' if kind == 'roc' else 'Precision–Recall')


def reliability(frames):
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode='lines', name='Идеальная калибровка', line=dict(dash='dot', color='#9aa8bb'))
    for name, frame in frames.items():
        if 'probability' not in frame:
            continue
        p, y = frame.probability.to_numpy(), frame.label.to_numpy()
        x, values = [], []
        for left, right in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
            mask = (p >= left) & ((p < right) if right < 1 else (p <= right))
            if mask.any():
                x.append(float(p[mask].mean()))
                values.append(float(y[mask].mean()))
        fig.add_scatter(x=x, y=values, mode='lines+markers', name=name+' · calibrated')
        if 'native_probability' in frame:
            native=frame.native_probability.to_numpy(); nx=[];ny=[]
            for left,right in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
                mask=(native>=left)&((native<right) if right<1 else (native<=right))
                if mask.any():nx.append(float(native[mask].mean()));ny.append(float(y[mask].mean()))
            fig.add_scatter(x=nx,y=ny,mode='lines+markers',name=name+' · native',line=dict(dash='dot'))
    fig.update_xaxes(title='Средняя P(соответствие)', range=[0, 1])
    fig.update_yaxes(title='Фактическая доля соответствий', range=[0, 1])
    return layout(fig, 'Калибровка на test · 10 интервалов')


def confusion(frame, name):
    has_manual = (frame.predicted_label == -1).any()
    if has_manual:
        matrix = confusion_matrix(frame.label, frame.predicted_label, labels=[-1, 0, 1])[1:, :]
        labels = ['Ручная проверка', 'Несоответствие · 0', 'Соответствие · 1']
    else:
        matrix = confusion_matrix(frame.label, frame.predicted_label, labels=[0, 1])
        labels = ['Несоответствие · 0', 'Соответствие · 1']
    fig = px.imshow(matrix, x=labels,
                    y=['Несоответствие · 0', 'Соответствие · 1'], text_auto=True, color_continuous_scale=['#f4f3ed', '#c5c9b5', '#626b50'])
    fig.update_xaxes(title='Предсказание')
    fig.update_yaxes(title='Истинный класс')
    fig.update_layout(coloraxis_showscale=False)
    return layout(fig, f'Confusion matrix · {name}')
