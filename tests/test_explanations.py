from PIL import Image
import numpy as np
import pytest
from src.explainability.occlusion import explain
from src.utils.runtime import read_image
class MeanMatcher:
    def predict_score(self,image,text):return np.array(image).mean()/255
    def predict_batch(self,images,texts):return np.array([self.predict_score(i,t) for i,t in zip(images,texts)])
def test_occlusion_is_derived():
    pixels=np.zeros((20,20,3),dtype=np.uint8);pixels[:10,:10]=255
    result=explain(MeanMatcher(),Image.fromarray(pixels),'white corner',grid=2)
    assert result['heatmap'][0,0]>result['heatmap'][1,1]
    assert result['overlay'].size==(20,20)
def test_image_loading_and_errors(tmp_path):
    path=tmp_path/'x.png';Image.new('RGBA',(7,9)).save(path)
    assert read_image(path).mode=='RGB'
    with pytest.raises(Exception):read_image(tmp_path/'missing.png')
    with pytest.raises(ValueError):explain(MeanMatcher(),Image.new('RGB',(5,5)),'')
