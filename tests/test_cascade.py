import json
from PIL import Image
import pytest
from src.models.cascade import CascadeMatcher
from src.evaluation.calibration import ScoreCalibrator
class Dummy:
    def __init__(self,score):self.score=score
    def predict_score(self,image,text):return self.score
    def unload(self):pass

def test_cascade_routes_and_defers(tmp_path):
    p=tmp_path/'config.json';p.write_text(json.dumps({'fast_model':'clip','route_low':.2,'route_high':.8,'blip_low':.4,'blip_high':.6}))
    c=CascadeMatcher(p);c.config=json.loads(p.read_text())
    class Identity:
        def predict(self,s):return s
    c.cals={'clip':Identity(),'blip':Identity()}
    visited=[]
    def stage(name):visited.append(name);return Dummy(.5 if name=='clip' else .55)
    c._stage=stage
    d=c.predict_detail(Image.new('RGB',(16,16)),'shirt')
    assert visited==['clip','blip'] and d['used_blip'] and d['predicted_label']==-1
    c._stage=lambda name:Dummy(.95)
    assert c.predict_detail(Image.new('RGB',(16,16)),'shirt')['predicted_label']==1
    with pytest.raises(ValueError):c.predict_batch([Image.new('RGB',(8,8))],[])
