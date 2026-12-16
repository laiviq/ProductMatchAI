from pathlib import Path
import json
import numpy as np
from src.utils.runtime import ROOT,release
from src.evaluation.calibration import ScoreCalibrator
class CascadeMatcher:
    
    def __init__(self,config_path=None,device='auto'):
        self.config_path=Path(config_path or ROOT/'reports/metrics/cascade_config.json'); self.device=device; self.active=None; self.active_name=None
    def load(self):
        self.config=json.loads(self.config_path.read_text()); self.cals={n:ScoreCalibrator.load(ROOT/f'reports/metrics/{n}_calibration.json') for n in (self.config['fast_model'],'blip')}; return self
    def _stage(self,name):
        if self.active_name!=name:
            self.unload()
            from src.models.registry import create_matcher
            self.active=create_matcher(name,device=self.device); self.active.load(); self.active_name=name
        return self.active
    def unload(self):
        if self.active is not None: self.active.unload()
        self.active=None; self.active_name=None; release()
    def predict_detail(self,image,text):
        if not hasattr(self,'config'): self.load()
        name=self.config['fast_model']; raw=self._stage(name).predict_score(image,text); p=float(self.cals[name].predict([raw])[0]); used=self.config['route_low']<p<self.config['route_high']
        if used:
            raw=self._stage('blip').predict_score(image,text); p=float(self.cals['blip'].predict([raw])[0]); low=self.config['blip_low']; high=self.config['blip_high']
        else: low=self.config['route_low']; high=self.config['route_high']
        label=1 if p>=high else 0 if p<=low else -1
        return {'raw_score':float(raw),'probability':p,'predicted_label':label,'decision':'match' if label==1 else 'mismatch' if label==0 else 'manual','used_blip':bool(used)}
    def predict_score(self,image,text): return self.predict_detail(image,text)['probability']
    def predict_details(self,images,texts,batch_size=8):
        import time
        from src.utils.runtime import sync
        if len(images)!=len(texts): raise ValueError('Batch lengths differ')
        if not hasattr(self,'config'): self.load()
        name=self.config['fast_model']; started=time.perf_counter(); fast=self._stage(name); load_time=time.perf_counter()-started
        raw=[]; sync(fast.device); started=time.perf_counter()
        for start in range(0,len(images),batch_size): raw.extend(fast.predict_batch(images[start:start+batch_size],texts[start:start+batch_size]))
        sync(fast.device); inference=time.perf_counter()-started
        raw=np.asarray(raw,dtype=float);p=self.cals[name].predict(raw); used=(p>self.config['route_low'])&(p<self.config['route_high']);idx=np.flatnonzero(used)
        if len(idx):
            started=time.perf_counter();blip=self._stage('blip');load_time+=time.perf_counter()-started
            sync(blip.device);started=time.perf_counter()
            for start in range(0,len(idx),batch_size):
                take=idx[start:start+batch_size];raw[take]=blip.predict_batch([images[i] for i in take],[texts[i] for i in take])
            sync(blip.device);inference+=time.perf_counter()-started;p[idx]=self.cals['blip'].predict(raw[idx])
        details=[]
        for i in range(len(p)):
            low=self.config['blip_low'] if used[i] else self.config['route_low'];high=self.config['blip_high'] if used[i] else self.config['route_high'];label=1 if p[i]>=high else 0 if p[i]<=low else -1
            details.append({'raw_score':float(raw[i]),'probability':float(p[i]),'predicted_label':label,'decision':'match' if label==1 else 'mismatch' if label==0 else 'manual','used_blip':bool(used[i])})
        self.last_timing={'load_seconds':load_time,'inference_seconds':inference,'pairs':len(images),'batch_size':batch_size,'blip_call_rate':float(used.mean()) if len(used) else 0}
        return details
    def predict_batch(self,images,texts):
        return np.asarray([d['probability'] for d in self.predict_details(images,texts)])

def fit_and_evaluate(config):
    
    import pandas as pd
    from src.evaluation.metrics import compute_metrics,grouped_bootstrap
    from src.utils.runtime import save_json
    candidates=[]
    for name in ('clip','siglip','fashion_clip','clip_lora'):
        path=ROOT/f'reports/metrics/{name}.json'
        if path.exists():
            value=json.loads(path.read_text())['validation']['roc_auc']
            if value is not None:candidates.append((float(value),name))
    if not candidates or not (ROOT/'reports/predictions/blip_validation.csv').exists():return None
    _,fast=max(candidates)
    frames={split:pd.read_csv(ROOT/f'reports/predictions/{fast}_{split}.csv') for split in ('validation','test')}
    blips={split:pd.read_csv(ROOT/f'reports/predictions/blip_{split}.csv') for split in frames}
    external_fast=ROOT/f'reports/predictions/{fast}_external.csv'
    external_blip=ROOT/'reports/predictions/blip_external.csv'
    if external_fast.exists() and external_blip.exists():
        frames['external']=pd.read_csv(external_fast)
        blips['external']=pd.read_csv(external_blip)
    for split in frames:
        if frames[split].pair_id.tolist()!=blips[split].pair_id.tolist():raise ValueError('Cascade pair ordering mismatch')
        if not np.array_equal(frames[split].label.to_numpy(),blips[split].label.to_numpy()):raise ValueError('Cascade label mismatch')

    def route(f,b,lo,hi,margin):
        p=f.probability.to_numpy(dtype=float).copy()
        used=(p>lo)&(p<hi)
        p[used]=b.probability.to_numpy(dtype=float)[used]
        
        
        automatic=(~used)|(p<=.5-margin)|(p>=.5+margin)
        labels=(p>=.5).astype(int)
        return p,used,automatic,labels

    options=[]
    f,b=frames['validation'],blips['validation']
    settings_config=config.get('cascade',{})
    for lo,hi in settings_config.get('routing_bands',[(a,1-a) for a in (.15,.25,.35,.45)]):
        for margin in settings_config.get('blip_margins',(.05,.1,.15,.2)):
            p,used,automatic,labels=route(f,b,lo,hi,margin)
            acc=float(np.mean(labels[automatic]==f.label.to_numpy()[automatic])) if automatic.any() else 0.
            utility=float(np.mean(np.where(automatic,np.where(labels==f.label.to_numpy(),settings_config.get('correct_reward',1.),settings_config.get('error_reward',-2.)),settings_config.get('manual_reward',.15)))-settings_config.get('blip_cost',.05)*used.mean())
            options.append((utility,lo,hi,margin,acc,float(automatic.mean())))
    utility,lo,hi,margin,accuracy,coverage=max(options)
    settings={'fast_model':fast,'route_low':lo,'route_high':hi,'blip_low':.5-margin,'blip_high':.5+margin,'selection':'validation utility correct=1,error=-2,manual=.15,BLIP cost=.05','validation_utility':utility,'validation_coverage':coverage,'validation_automatic_accuracy':accuracy,'selection_split':'validation'}
    save_json(ROOT/'reports/metrics/cascade_config.json',settings)

    outcomes={}
    for split in frames:
        f,b=frames[split],blips[split]
        p,used,automatic,labels=route(f,b,lo,hi,margin)
        result=f.copy()
        raw=f.raw_score.to_numpy(dtype=float).copy()
        raw[used]=b.raw_score.to_numpy(dtype=float)[used]
        result['raw_score']=raw
        result['routed_stage']=np.where(used,'blip',fast)
        result['probability']=p
        result['forced_predicted_label']=labels
        result['predicted_label']=np.where(automatic,labels,-1)
        result['decision']=np.where(~automatic,'manual',np.where(labels==1,'match','mismatch'))
        result['used_blip']=used
        result['automatic']=automatic
        
        
        if 'native_probability' in result.columns:result=result.drop(columns=['native_probability'])
        result.to_csv(ROOT/f'reports/predictions/cascade_{split}.csv',index=False)
        outcomes[split]=(result,used,automatic)

    def evaluate(split):
        frame,used,automatic=outcomes[split]
        metric=compute_metrics(frame.label,frame.probability,.5)
        metric.update({'model':'cascade','profile':config.get('profile'),'split':split,'coverage':float(automatic.mean()),'manual_rate':float(1-automatic.mean()),'blip_call_rate':float(used.mean()),'automatic_pairs':int(automatic.sum()),'deferred_pairs':int((~automatic).sum()),'automatic_metrics':compute_metrics(frame.label[automatic],frame.probability[automatic],.5) if automatic.any() else None,'ci95':grouped_bootstrap(frame,.5,config.get('bootstrap',200)),'note':'Overall metrics include every pair, including deferred cases, with forced threshold .5. Operational predicted_label=-1 marks manual review; automatic_metrics reports selective quality. Raw scores use the routed stage scale (routed_stage identifies it). Probabilities use frozen stage-specific Platt calibration; no claim of joint calibration.','routing_configuration':settings})
        return metric

    metric=evaluate('test')
    metric['validation']=evaluate('validation')
    fastmetric=json.loads((ROOT/f'reports/metrics/{fast}.json').read_text())
    blipmetric=json.loads((ROOT/'reports/metrics/blip.json').read_text())
    metric['estimated_latency_ms']=fastmetric['latency_ms']+metric['blip_call_rate']*blipmetric['latency_ms']
    metric['latency_note']='Estimated from component batch timings; live stage switching incurs additional cold load. Not a measured cascade latency.'
    metric['parameters']=int(fastmetric.get('parameters',0)+blipmetric.get('parameters',0))
    metric['parameters_note']='Sum of both stages; sequential loading keeps only one stage resident.'
    if 'external' in outcomes:
        external=evaluate('external')
        external['scope']='ZooClaw category-only bag vs bottom audit; validation-selected routing and original stage calibration frozen, no external fitting.'
        save_json(ROOT/'reports/metrics/cascade_external.json',external)
        metric['external']=external
    save_json(ROOT/'reports/metrics/cascade.json',metric)
    return metric
