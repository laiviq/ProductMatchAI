import numpy as np
import pandas as pd
import pytest
from src.evaluation.calibration import ScoreCalibrator
from src.evaluation.metrics import compute_metrics,grouped_bootstrap

def test_event_orientation():
    m=compute_metrics([1,1,0,0],[.9,.2,.1,.8])
    assert m['confusion_matrix']==[[1,1],[1,1]]
    assert m['precision']==m['recall']==m['f1']==.5

def test_mismatch_recall():
    m=compute_metrics([1,1,0,0],[.9,.9,.1,.8])
    assert m['precision']==1 and m['recall']==.5
    assert m['fpr']==0 and m['fnr']==.5

def test_calibration_roundtrip(tmp_path):
    x=np.array([-.7,-.3,0,.2,.4,.7]);y=np.array([0,0,0,1,1,1])
    c=ScoreCalibrator().fit(x,y); c.save(tmp_path/'cal.json');d=ScoreCalibrator.load(tmp_path/'cal.json')
    np.testing.assert_allclose(c.predict(x),d.predict(x)); assert np.diff(d.predict(x)).min()>=0
    assert compute_metrics(y,c.predict(x),c.threshold)['f1']==1

def test_calibration_constant_and_bad():
    c=ScoreCalibrator().fit([0,0,0,0],[0,1,0,1]); assert np.isfinite(c.predict([0])).all()
    with pytest.raises(ValueError): ScoreCalibrator().fit([0,1],[1,1])
    with pytest.raises(ValueError):compute_metrics([0],[np.nan])

def test_bootstrap_groups():
    f=pd.DataFrame({'product_id':[1,1,2,2,3,3],'label':[0,1]*3,'probability':[.1,.9]*3})
    assert grouped_bootstrap(f,n_boot=10)['accuracy']==[1.,1.]

def test_invalid_labels_are_not_silently_truncated():
    for y in ([0,0.5,1],[1,2],[[0],[1]]):
        with pytest.raises(ValueError):ScoreCalibrator().fit(np.arange(len(y)),y)
        with pytest.raises(ValueError):compute_metrics(y,np.full(len(y),.5))
