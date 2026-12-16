from pathlib import Path
import time,json
import numpy as np
import pandas as pd
import yaml
from src.utils.runtime import ROOT,read_image,release,sync,save_json
from src.models.registry import create_matcher
from src.models.cascade import CascadeMatcher
from src.evaluation.calibration import ScoreCalibrator
from src.evaluation.pipeline import score_frame,summarize

def profile(config):
 cfg=json.loads((ROOT/'reports/metrics/cascade_config.json').read_text()); frame=pd.read_csv(ROOT/'data/processed/test.csv'); reference=pd.read_csv(ROOT/'reports/predictions/cascade_test.csv')
 fast_name=cfg['fast_model']; cals={n:ScoreCalibrator.load(ROOT/f'reports/metrics/{n}_calibration.json') for n in (fast_name,'blip')}
 load_seconds=0.;warmup_seconds=0.;stage_seconds={};used=None;runtime_device='cpu'
 for name in (fast_name,'blip'):
  part=frame if name==fast_name else frame.iloc[np.flatnonzero(used)]
  if part.empty:continue
  matcher=create_matcher(name,device=config.get('device','auto'),cache_dir=None);runtime_device=matcher.device;t=time.perf_counter();matcher.load();sync(matcher.device);load_seconds+=time.perf_counter()-t
  im=read_image(ROOT/part.iloc[0].image_path);t=time.perf_counter();matcher.predict_score(im,part.iloc[0].text);sync(matcher.device);warmup_seconds+=time.perf_counter()-t
  raw,seconds=score_frame(matcher,part,config.get('batch_size',8),matcher.device);stage_seconds[name]=seconds
  if name==fast_name:
   scores=raw.copy();p=cals[name].predict(raw);used=(p>cfg['route_low'])&(p<cfg['route_high'])
  else:scores[used]=raw;p[used]=cals[name].predict(raw)
  matcher.unload();del matcher;release()
 np.testing.assert_allclose(p,reference.probability,atol=2e-5,rtol=2e-5)
 low=np.where(used,cfg['blip_low'],cfg['route_low']);high=np.where(used,cfg['blip_high'],cfg['route_high']);labels=np.where(p>=high,1,np.where(p<=low,0,-1))
 np.testing.assert_array_equal(labels,reference.predicted_label);np.testing.assert_array_equal(used,reference.used_blip)
 elapsed=sum(stage_seconds.values());record={'test_pairs':len(frame),'batch_size':config.get('batch_size',8),'device':runtime_device,'fast_model':fast_name,'blip_pairs':int(used.sum()),'blip_call_rate':float(used.mean()),'stage_inference_seconds':stage_seconds,'load_seconds':load_seconds,'warmup_seconds':warmup_seconds,'cold_start_s':load_seconds+warmup_seconds,'latency_ms':elapsed/len(frame)*1000,'throughput':len(frame)/elapsed,'max_probability_difference':float(abs(p-reference.probability).max()),'operational_labels_identical':True,'timing_scope':'Measured full fixed test, actual routing; disk feature cache disabled; batch amortized, decode excluded, both stages warmed once; stage loads excluded from latency and reported separately'}
 
 sample=frame.head(8);matcher=CascadeMatcher(device=config.get('device','auto'));matcher.load();details=matcher.predict_details([read_image(ROOT/x) for x in sample.image_path],sample.text.tolist(),batch_size=8);matcher.unload()
 np.testing.assert_allclose([d['probability'] for d in details],reference.probability.iloc[:8],atol=2e-5,rtol=2e-5)
 record['live_batch_smoke_passed']=True
 save_json(ROOT/'reports/metrics/cascade_profile.json',record)
 metric=json.loads((ROOT/'reports/metrics/cascade.json').read_text());metric.update({k:record[k] for k in ('latency_ms','throughput','cold_start_s','batch_size','timing_scope')});metric['device']=runtime_device;metric['latency_note']='Measured actual routed inference on the full fixed test; loads reported separately.';save_json(ROOT/'reports/metrics/cascade.json',metric);summarize();print(record,flush=True)
if __name__=='__main__':profile(yaml.safe_load((ROOT/'configs/quick.yaml').read_text()))
