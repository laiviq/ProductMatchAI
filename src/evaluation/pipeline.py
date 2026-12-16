from pathlib import Path
import time, json, os, gc
import numpy as np
import pandas as pd
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from src.utils.runtime import ROOT,read_image,save_json,sync,release
from src.evaluation.calibration import ScoreCalibrator
from src.evaluation.metrics import compute_metrics,grouped_bootstrap,slices

def manifests():
    return {s:pd.read_csv(ROOT/f'data/processed/{s}.csv',keep_default_na=False) for s in ('train','validation','test')}
def score_frame(matcher,frame,batch_size,device):
    raw=[]; elapsed=[]
    for i in range(0,len(frame),batch_size):
        part=frame.iloc[i:i+batch_size]; images=[read_image(ROOT/p) for p in part.image_path]
        sync(device); start=time.perf_counter(); scores=matcher.predict_batch(images,part.text.tolist()); sync(device)
        elapsed.append(time.perf_counter()-start); raw.extend(scores)
    arr=np.asarray(raw,dtype=float)
    if arr.shape!=(len(frame),) or not np.isfinite(arr).all(): raise ValueError(f'Invalid output shape/value {arr.shape}')
    return arr,sum(elapsed)
def persist(name,frames,scores,timing,config,native=None,threshold_override=None,calibrator=None):
    cal=calibrator or ScoreCalibrator().fit(scores['validation'],frames['validation'].label)
    if threshold_override is not None: cal.threshold=float(threshold_override)
    cal.save(ROOT/f'reports/metrics/{name}_calibration.json')
    prediction_dir = ROOT / 'reports/predictions'
    prediction_dir.mkdir(parents=True, exist_ok=True)
    predictions={}
    for split in ('validation','test'):
        frame=frames[split].copy(); frame['raw_score']=scores[split]; frame['probability']=cal.predict(scores[split]); frame['predicted_label']=(frame.probability>=cal.threshold).astype(int)
        if native is not None: frame['native_probability']=native(scores[split])
        frame.to_csv(prediction_dir / f'{name}_{split}.csv',index=False); predictions[split]=frame
    test=predictions['test']; metric=compute_metrics(test.label,test.probability,cal.threshold)
    from sklearn.metrics import roc_auc_score,average_precision_score
    metric['raw_score_roc_auc']=float(roc_auc_score(1-test.label,-test.raw_score))
    metric['raw_score_pr_auc']=float(average_precision_score(1-test.label,-test.raw_score))
    metric['calibration_slope']=cal.a
    metric['calibration_collapsed_to_prior']=bool(cal.a<1e-8)
    metric.update(timing); metric['model']=name; metric['profile']=config.get('profile','custom'); metric['ci95']=grouped_bootstrap(test,cal.threshold,config.get('bootstrap',200)); metric['slices']=slices(test,cal.threshold)
    metric['validation']=compute_metrics(predictions['validation'].label,predictions['validation'].probability,cal.threshold)
    if native is not None: metric['uncalibrated']=compute_metrics(test.label,native(scores['test']),.5)
    import hashlib
    metric['manifest_sha256']={s:hashlib.sha256((ROOT/f'data/processed/{s}.csv').read_bytes()).hexdigest() for s in ('train','validation','test')}
    metric['experiment_config']=config
    save_json(ROOT/f'reports/metrics/{name}.json',metric)
    return metric

def baselines(config):
    frames=manifests(); train=frames['train']; results=[]
    majority=int(train.label.mean()>=.5)
    prior=float(train.label.mean()); majority_cal=ScoreCalibrator();majority_cal.mean=0.;majority_cal.std=1.;majority_cal.a=0.;majority_cal.b=float(np.log(prior/(1-prior)));majority_cal.threshold=.5
    scores={s:np.full(len(f),float(majority)) for s,f in frames.items() if s!='train'}
    results.append(persist('majority',frames,scores,{'parameters':1,'device':'cpu','latency_ms':0.,'throughput':None,'cold_start_s':0.,'cached_latency_ms':0.},config,threshold_override=.5,calibrator=majority_cal))
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=1),LogisticRegression(max_iter=1000,random_state=42,C=1.))
    t=time.perf_counter(); model.fit(train.text,train.label); fitted=time.perf_counter()-t
    scores={s:model.decision_function(f.text) for s,f in frames.items() if s!='train'}
    t=time.perf_counter(); model.decision_function(frames['test'].text); seconds=time.perf_counter()-t
    results.append(persist('text_only',frames,scores,{'parameters':int(model[-1].coef_.size+1),'device':'cpu','latency_ms':seconds/len(frames['test'])*1000,'throughput':len(frames['test'])/seconds,'cold_start_s':fitted,'cached_latency_ms':None},config))
    import joblib
    checkpoint_path = ROOT / 'checkpoints/text_only.joblib'
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, checkpoint_path)
    external_path=ROOT/'data/processed/external.csv'
    if external_path.exists():
        external=pd.read_csv(external_path,keep_default_na=False)
        persist_external('majority',external,np.full(len(external),majority),config)
        persist_external('text_only',external,model.decision_function(external.text),config)
    return results

def run(config,models=None):
    from scipy.special import expit
    from src.models.registry import create_matcher
    frames=manifests(); results=[]
    for name in models or config['models']:
        print(f'BENCHMARK {name}',flush=True)
        matcher=create_matcher(name,device=config.get('device','auto')); started=time.perf_counter(); matcher.load(); load_seconds=time.perf_counter()-started
        device=str(matcher.device); batch=config.get('batch_size',8)
        
        first=frames['validation'].iloc[0]; im=read_image(ROOT/first.image_path)
        t=time.perf_counter(); one=matcher.predict_score(im,first.text); sync(device); first_seconds=time.perf_counter()-t
        batch_one=float(matcher.predict_batch([im],[first.text])[0])
        if not np.isclose(one,batch_one,atol=2e-4,rtol=2e-4): raise AssertionError(f'{name} single/batch disagreement')
        scores={}; times={}
        scores['validation'],times['validation']=score_frame(matcher,frames['validation'],batch,device)
        disk_cache=getattr(matcher,'cache_dir',None)
        matcher.cache_dir=None
        scores['test'],times['test']=score_frame(matcher,frames['test'],batch,device)
        matcher.cache_dir=disk_cache
        
        score_frame(matcher,frames['test'],batch,device)
        _,cached_seconds=score_frame(matcher,frames['test'],batch,device)
        native=expit if name in ('siglip','blip') else None
        count=matcher.parameter_count
        if callable(count): count=count()
        timing={'parameters':int(count),'device':device,'batch_size':batch,'warmup_pairs':1,'cold_start_s':load_seconds+first_seconds,'load_seconds':load_seconds,'single_batch_max_difference':abs(float(one)-batch_one),'latency_ms':times['test']/len(frames['test'])*1000,'throughput':len(frames['test'])/max(times['test'],1e-9),'cached_latency_ms':cached_seconds/len(frames['test'])*1000,'process_rss_mb':psutil.Process().memory_info().rss/2**20,'timing_scope':'model and preprocessing; images decoded before timer; batch amortized; latency_ms disables disk embedding cache; cached_latency_ms uses explicitly primed cache (BLIP has no feature cache)'}
        import torch
        timing['device_memory_allocated_mb']=float(torch.mps.current_allocated_memory()/2**20) if device=='mps' else float(torch.cuda.memory_allocated()/2**20) if device.startswith('cuda') else None
        results.append(persist(name,frames,scores,timing,config,native))
        external_path=ROOT/'data/processed/external.csv'
        if external_path.exists():
            external=pd.read_csv(external_path,keep_default_na=False)
            external_scores,_=score_frame(matcher,external,batch,device)
            persist_external(name,external,external_scores,config,native)
        matcher.unload(); del matcher; release()
        print(f'DONE {name}: accuracy={results[-1]["accuracy"]:.4f}, mismatch F1={results[-1]["f1"]:.4f}',flush=True)
    return results

def summarize():
    metrics=[]
    for name in ['majority','text_only','frozen_head','clip','siglip','blip','fashion_clip','clip_lora','cascade']:
        path=ROOT/f'reports/metrics/{name}.json'
        if path.exists(): metrics.append(json.loads(path.read_text()))
    rows=[{k:v for k,v in m.items() if not isinstance(v,(dict,list))} for m in metrics]
    frame=pd.DataFrame(rows); frame.to_csv(ROOT/'reports/metrics/comparison.csv',index=False)
    save_json(ROOT/'reports/metrics/comparison.json',metrics)
    save_json(ROOT/'reports/metrics/summary.json',{'models_evaluated':[m['model'] for m in metrics],'positive_event':'mismatch (original label 0)','selection_data':'validation only','test_pairs':len(pd.read_csv(ROOT/'data/processed/test.csv')),'metrics':rows})
    return frame


def persist_external(name,frame,scores,config,native=None):
    cal=ScoreCalibrator.load(ROOT/f'reports/metrics/{name}_calibration.json')
    pred=frame.copy();pred['raw_score']=scores;pred['probability']=cal.predict(scores);pred['predicted_label']=(pred.probability>=cal.threshold).astype(int)
    if native is not None:pred['native_probability']=native(scores)
    pred.to_csv(ROOT/f'reports/predictions/{name}_external.csv',index=False)
    metric=compute_metrics(pred.label,pred.probability,cal.threshold);metric['model']=name;metric['split']='external';metric['scope']='ZooClaw category-only bag vs bottom audit, not the original retrieval task; no external fitting';metric['ci95']=grouped_bootstrap(pred,cal.threshold,config.get('bootstrap',200))
    save_json(ROOT/f'reports/metrics/{name}_external.json',metric)
    main=ROOT/f'reports/metrics/{name}.json'
    if main.exists():
        data=json.loads(main.read_text());data['external']=metric;save_json(main,data)
    return metric
