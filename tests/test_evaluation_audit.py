import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from src.evaluation.calibration import ScoreCalibrator
from src.evaluation.metrics import compute_metrics
from src.evaluation import pipeline
from src.models import cascade

def test_asymmetric_mismatch_confusion_orientation():
    m=compute_metrics([1,1,1,0,0,0,0],[.9,.8,.2,.9,.1,.2,.3])
    assert m['confusion_matrix']==[[2,1],[1,3]]
    assert m['precision']==pytest.approx(.75)
    assert m['recall']==pytest.approx(.75)
    assert m['fpr']==pytest.approx(1/3)
    assert m['fnr']==pytest.approx(1/4)

def test_external_uses_saved_calibration_without_fitting(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,'ROOT',tmp_path)
    (tmp_path/'reports/metrics').mkdir(parents=True)
    (tmp_path/'reports/predictions').mkdir(parents=True)
    params={'mean':0.,'std':1.,'a':2.,'b':-.1,'threshold':.6}
    path=tmp_path/'reports/metrics/check_calibration.json'
    path.write_text(json.dumps(params));before=path.read_bytes()
    monkeypatch.setattr(ScoreCalibrator,'fit',lambda *a,**k:pytest.fail('External calibration must not fit'))
    frame=pd.DataFrame({'pair_id':['a','b','c','d'],'product_id':['a','b','c','d'],'duplicate_group':['a','b','c','d'],'label':[0,1,0,1]})
    scores=np.array([-2.,2.,-.3,.3])
    pipeline.persist_external('check',frame,scores,{'bootstrap':10})
    result=pd.read_csv(tmp_path/'reports/predictions/check_external.csv')
    expected=ScoreCalibrator.load(path).predict(scores)
    np.testing.assert_allclose(result.probability,expected)
    np.testing.assert_array_equal(result.predicted_label,(expected>=.6).astype(int))
    assert path.read_bytes()==before


def _prediction_frame(split,probabilities,labels,raw_offset):
    n=len(labels)
    return pd.DataFrame({'pair_id':[f'{split}_{i}' for i in range(n)],'product_id':range(n),'duplicate_group':range(n),'label':labels,'negative_type':['positive' if y else 'hard' for y in labels],'changed_attribute':['' if y else 'baseColour' for y in labels],'category':['shirt']*n,'template_id':[0]*n,'probability':probabilities,'raw_score':np.arange(n)+raw_offset})

def test_cascade_preserves_stage_raw_and_all_deferred_pairs(tmp_path,monkeypatch):
    monkeypatch.setattr(cascade,'ROOT',tmp_path)
    metrics=tmp_path/'reports/metrics';predictions=tmp_path/'reports/predictions'
    metrics.mkdir(parents=True);predictions.mkdir(parents=True)
    (metrics/'clip.json').write_text(json.dumps({'validation':{'roc_auc':.8},'latency_ms':2.,'parameters':100}))
    (metrics/'blip.json').write_text(json.dumps({'latency_ms':10.,'parameters':200}))
    labels={'validation':[1,0,1,0,1,0,0,1],'test':[1,0,1,0,1],'external':[1,0,1,0,1]}
    fast={'validation':[.95,.05,.5,.5,.5,.5,.95,.05],'test':[.95,.05,.5,.5,.5],'external':[.95,.05,.5,.5,.5]}
    blip={'validation':[.9,.1,.9,.1,.55,.45,.8,.2],'test':[.2,.7,.5,.9,.1],'external':[.2,.7,.5,.9,.1]}
    for split in labels:
        _prediction_frame(split,fast[split],labels[split],100).to_csv(predictions/f'clip_{split}.csv',index=False)
        _prediction_frame(split,blip[split],labels[split],-100).to_csv(predictions/f'blip_{split}.csv',index=False)
    monkeypatch.setattr(ScoreCalibrator,'fit',lambda *a,**k:pytest.fail('Cascade must use frozen stage calibration'))
    metric=cascade.fit_and_evaluate({'bootstrap':10,'profile':'audit'})
    result=pd.read_csv(predictions/'cascade_test.csv')
    used=result.used_blip.to_numpy()
    np.testing.assert_array_equal(result.raw_score,np.where(used,np.arange(5)-100,np.arange(5)+100))
    assert (result.routed_stage==np.where(used,'blip','clip')).all()
    assert metric['n']==5 and metric['automatic_pairs']==4 and metric['deferred_pairs']==1
    assert metric['coverage']==pytest.approx(.8)
    assert metric['accuracy']==pytest.approx(.6)
    assert metric['automatic_metrics']['accuracy']==pytest.approx(.5)
    assert (result.predicted_label==-1).sum()==1
    assert result.forced_predicted_label[result.predicted_label==-1].iloc[0]==1
    
    frozen=(metrics/'cascade_config.json').read_bytes()
    changed=pd.read_csv(predictions/'clip_external.csv');changed['probability']=.001
    changed.to_csv(predictions/'clip_external.csv',index=False)
    second=cascade.fit_and_evaluate({'bootstrap':10,'profile':'audit'})
    assert (metrics/'cascade_config.json').read_bytes()==frozen
    assert second['external']['routing_configuration']==metric['routing_configuration']
    assert second['external']['n']==5


def test_cascade_live_inclusive_boundaries_single_batch_agree():
    c=cascade.CascadeMatcher(device='cpu')
    c.config={'fast_model':'clip','route_low':.2,'route_high':.8,'blip_low':.4,'blip_high':.6}
    class Identity:
        def predict(self,s):return np.asarray(s,dtype=float)
    c.cals={'clip':Identity(),'blip':Identity()}
    fast={'low':.2,'high':.8,'blip_low':.5,'manual':.5,'blip_high':.5}
    blip={'blip_low':.4,'manual':.5,'blip_high':.6}
    class Dummy:
        device='cpu'
        def __init__(self,table):self.table=table
        def predict_score(self,image,text):return self.table[text]
        def predict_batch(self,images,texts):return np.asarray([self.table[t] for t in texts])
    c._stage=lambda name:Dummy(fast if name=='clip' else blip)
    texts=list(fast);single=[c.predict_detail(None,t) for t in texts]
    batch=c.predict_details([None]*len(texts),texts,batch_size=2)
    assert [r['predicted_label'] for r in single]==[0,1,0,-1,1]
    assert [r['predicted_label'] for r in batch]==[0,1,0,-1,1]
    assert single==batch


def test_platt_collapse_does_not_imply_random_raw_ranking():
    scores=np.array([3.,2.,1.,-1.,-2.,-3.]);labels=np.array([0,0,0,1,1,1])
    cal=ScoreCalibrator().fit(scores,labels)
    assert cal.a==pytest.approx(0.,abs=1e-8)
    assert roc_auc_score(1-labels,-scores)==0.
    assert compute_metrics(labels,cal.predict(scores),cal.threshold)['roc_auc']==.5
