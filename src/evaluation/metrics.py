import numpy as np
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix,brier_score_loss)
def reliability(y,p,bins=10):
    y=np.asarray(y); p=np.asarray(p); result=[]
    for i in range(bins):
        mask=(p>=i/bins)&(p<=(i+1)/bins if i==bins-1 else p<(i+1)/bins)
        if mask.any(): result.append({'confidence':float(p[mask].mean()),'frequency':float(y[mask].mean()),'count':int(mask.sum())})
    return result
def compute_metrics(y,p,threshold=.5):
    y=np.asarray(y); p=np.asarray(p,dtype=float)
    if y.ndim!=1 or p.ndim!=1 or len(y)!=len(p) or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid binary labels/probabilities')
    pred=(p>=threshold).astype(int); event=1-y; event_pred=1-pred
    tn,fp,fn,tp=confusion_matrix(event,event_pred,labels=[0,1]).ravel()
    rel=reliability(y,p)
    return {'n':len(y),'accuracy':float(accuracy_score(y,pred)), 'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'precision':float(precision_score(event,event_pred,zero_division=0)),'recall':float(recall_score(event,event_pred,zero_division=0)), 'f1':float(f1_score(event,event_pred,zero_division=0)),
        'roc_auc':float(roc_auc_score(event,1-p)) if len(np.unique(y))==2 else None,
        'pr_auc':float(average_precision_score(event,1-p)) if len(np.unique(y))==2 else None,
        'ece':float(sum(abs(r['confidence']-r['frequency'])*r['count']/len(y) for r in rel)),
        'brier':float(brier_score_loss(y,p)),'fpr':float(fp/(fp+tn)) if fp+tn else None,'fnr':float(fn/(fn+tp)) if fn+tp else None,
        'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]],'threshold':float(threshold),'reliability':rel}
def grouped_bootstrap(frame,threshold=.5,n_boot=200,seed=42):
    rng=np.random.default_rng(seed); groups=list(frame.groupby('duplicate_group' if 'duplicate_group' in frame else 'product_id').indices.values()); values={'accuracy':[],'f1':[],'roc_auc':[]}
    for _ in range(n_boot):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]); y=frame.label.to_numpy()[idx]; p=frame.probability.to_numpy()[idx]
        if len(np.unique(y))<2: continue
        metric=compute_metrics(y,p,threshold)
        for name in values: values[name].append(metric[name])
    return {k:[float(np.quantile(v,.025)),float(np.quantile(v,.975))] for k,v in values.items() if v}
def slices(frame,threshold):
    result={}
    for kind in sorted(set(frame.negative_type)-{'positive','none',''}):
        sub=frame[(frame.label==1)|(frame.negative_type==kind)]
        result[kind]=compute_metrics(sub.label,sub.probability,threshold)
    for col in ('changed_attribute','category','template_id'):
        for value,sub in frame.groupby(col):
            if str(value) in ('nan','','none'): continue
            if col=='changed_attribute': sub=frame[(frame.label==1)|(frame.changed_attribute==value)]
            result[f'{col}:{value}']=compute_metrics(sub.label,sub.probability,threshold)
    return result
