from pathlib import Path
import json,html
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_curve,precision_recall_curve
from src.utils.runtime import ROOT

def generate_report():
    path=ROOT/'reports/metrics/comparison.json'
    if not path.exists(): return None
    metrics=json.loads(path.read_text()); lookup={m['model']:m for m in metrics};parts=[];first=True
    def chart(fig,title):
        nonlocal first
        fig.update_layout(template='plotly_white',font=dict(family='Arial',color='#16263c'),title=title,colorway=['#2463eb','#0b9e91','#8b5cf6','#f59e0b','#e05263','#64748b'],margin=dict(t=70,b=50,l=55,r=30))
        parts.append(fig.to_html(full_html=False,include_plotlyjs=True if first else False));first=False
    frame=pd.DataFrame([{k:v for k,v in m.items() if not isinstance(v,(dict,list))} for m in metrics])
    wanted=[c for c in ['model','accuracy','balanced_accuracy','precision','recall','f1','roc_auc','pr_auc','ece','brier','latency_ms','cached_latency_ms','coverage','blip_call_rate'] if c in frame]
    parts.append('<h2>Сравнение на фиксированном тесте</h2>'+frame[wanted].round(4).to_html(index=False,classes='metrics',border=0))
    chart(px.bar(frame.melt(id_vars='model',value_vars=['accuracy','f1','roc_auc'],var_name='metric',value_name='value'),x='model',y='value',color='metric',barmode='group'),'Качество: F1 и ROC-AUC для события «несоответствие»')
    fig=make_subplots(rows=1,cols=2,subplot_titles=['ROC: mismatch','Precision–Recall: mismatch'])
    rel=go.Figure();rel.add_scatter(x=[0,1],y=[0,1],name='Идеальная калибровка',line=dict(dash='dash',color='gray'))
    for name,m in lookup.items():
        p=ROOT/f'reports/predictions/{name}_test.csv'
        if not p.exists():continue
        pred=pd.read_csv(p); y=1-pred.label; prob=1-pred.probability
        fpr,tpr,_=roc_curve(y,prob);precision,recall,_=precision_recall_curve(y,prob)
        fig.add_scatter(x=fpr,y=tpr,name=name,row=1,col=1);fig.add_scatter(x=recall,y=precision,name=name,showlegend=False,row=1,col=2)
        bins=m['reliability']
        if 'uncalibrated' in m:
            native=m['uncalibrated']['reliability'];rel.add_scatter(x=[r['confidence'] for r in native],y=[r['frequency'] for r in native],mode='lines+markers',name=name+' native',line=dict(dash='dot'))
        rel.add_scatter(x=[r['confidence'] for r in bins],y=[r['frequency'] for r in bins],mode='lines+markers',name=name)
        cm=np.array(m['confusion_matrix']);cfig=px.imshow(cm,text_auto=True,x=['Pred match','Pred mismatch'],y=['True match','True mismatch'],color_continuous_scale='Blues');chart(cfig,f'{name}: confusion matrix (все пары)')
        for column in ('negative_type','category'):
            vals=[]
            for k,sub in pred.groupby(column):
                vals.append({'group':str(k),'accuracy':float((sub.label==(sub.probability>=m.get('threshold',.5)).astype(int)).mean()),'n':len(sub)})
            if vals: chart(px.bar(pd.DataFrame(vals),x='group',y='accuracy',hover_data=['n']),f'{name}: accuracy по {column}')
    chart(fig,'Кривые на независимом тесте');chart(rel,'Reliability diagram: P(match), после Platt scaling')
    speed=frame.dropna(subset=['latency_ms']) if 'latency_ms' in frame else pd.DataFrame()
    if not speed.empty:chart(px.bar(speed,x='model',y='latency_ms',hover_data=['cached_latency_ms']),'Амортизированное время инференса, мс/пара')
    hist=ROOT/'checkpoints/history.csv'
    if hist.exists():
        history=pd.read_csv(hist); losses=[c for c in history if 'loss' in c];epoch='epoch' if 'epoch' in history else history.columns[0]
        if losses:chart(px.line(history,x=epoch,y=losses,markers=True),'Обучение LoRA: train / validation loss')
    audit=ROOT/'data/processed/audit.json'
    if audit.exists():parts.append('<h2>Аудит данных</h2><pre>'+html.escape(audit.read_text())+'</pre>')
    if 'cascade' in lookup:
        c=lookup['cascade'];parts.append('<h2>Каскад и отказ от решения</h2><p>'+html.escape(json.dumps({k:c[k] for k in ('coverage','manual_rate','blip_call_rate','automatic_metrics','latency_note') if k in c},ensure_ascii=False,indent=2))+'</p>')
    body=''.join(parts)
    template=Path(__file__).with_name('report_template.html').read_text(encoding='utf-8')
    document=template.replace('{{report_body}}',body)
    output=ROOT/'reports/report.html';output.write_text(document,encoding='utf-8');return output
