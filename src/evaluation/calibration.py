from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import f1_score
class ScoreCalibrator:
    
    def fit(self,scores,labels):
        x=np.asarray(scores,dtype=float); y=np.asarray(labels)
        if x.ndim!=1 or y.ndim!=1 or len(x)!=len(y) or not np.isin(y,[0,1]).all() or len(np.unique(y))!=2 or not np.isfinite(x).all():
            raise ValueError('Calibration needs finite 1D scores and both binary labels')
        self.mean=float(x.mean()); self.std=max(float(x.std()),1e-8); z=(x-self.mean)/self.std
        def objective(v):
            logits=v[0]*z+v[1]
            return np.mean(np.logaddexp(0,logits)-y*logits)+1e-5*v[0]**2
        result=minimize(objective,[1.,0.],method='L-BFGS-B',bounds=[(0,None),(None,None)])
        if not result.success: raise RuntimeError(result.message)
        self.a,self.b=map(float,result.x); self.threshold=.5
        probs=self.predict(x)
        
        thresholds=np.unique(np.r_[0.,probs,1.])
        if len(thresholds)>501: thresholds=np.quantile(thresholds,np.linspace(0,1,501))
        self.threshold=float(max(thresholds,key=lambda t:(f1_score(1-y,(probs<t).astype(int),zero_division=0),-abs(t-.5))))
        return self
    def predict(self,scores):
        values=np.asarray(scores,dtype=float)
        if not np.isfinite(values).all(): raise ValueError('Non-finite score')
        return expit(self.a*(values-self.mean)/self.std+self.b)
    def save(self,path):
        p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps({k:getattr(self,k) for k in ('mean','std','a','b','threshold')},indent=2))
    @classmethod
    def load(cls,path):
        obj=cls()
        for k,v in json.loads(Path(path).read_text()).items(): setattr(obj,k,v)
        return obj
