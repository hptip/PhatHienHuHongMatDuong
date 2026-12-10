"""Apply class-specific V4.1 rankers to cached or live xyxy/conf/class arrays."""
from pathlib import Path
import json
import numpy as np
import joblib
from offline import arr,feature_rows
from export_cache import filehash

class Postprocessor:
    def __init__(self,config,weights=None):
        p=Path(config);self.info=json.loads(p.read_text())
        if weights is not None:
            if filehash(weights)!=self.info.get('model_sha256'):raise ValueError('YOLO weights hash mismatch or missing')
        self.cfg={int(c):v for c,v in self.info['configs'].items()}
        self.models=joblib.load(p.parent/'rank.joblib') if any(self.cfg.values()) else {}
        self.visual=any(c is not None and c['dim']>16 for c in self.cfg.values())
    def rescore(self,boxes,width,height,features=None):
        p=arr(boxes,6).copy()
        if not len(p): return p
        if width<=0 or height<=0:raise ValueError('invalid image dimensions')
        if np.any(~np.isfinite(p)) or np.any(~np.isin(p[:,5],[0,1,2,3])):raise ValueError('invalid detector outputs')
        if self.visual:
            if features is None or np.asarray(features).shape!=(len(p),78):raise ValueError('matching 78-D descriptor required for each prediction')
        r=dict(p=p,w=width,h=height,features=features)
        if any(self.cfg.values()):
            x=feature_rows(r,self.visual).astype('float32');s=p[:,4].copy()
            for c,cfg in self.cfg.items():
                if cfg is None:continue
                i=p[:,5]==c
                if not np.any(i):continue
                q=np.clip(self.models[cfg['key']].predict_proba(x[i,:cfg['dim']])[:,1],.01,1)
                s[i]*=q**cfg['alpha']
            off=self.info.get('offsets')
            if off is not None:
                z=np.log(np.clip(s,1e-12,1-1e-12)/np.clip(1-s,1e-12,1))+np.asarray(off)[p[:,5].astype(int)]
                s=1/(1+np.exp(-z))
            p[:,4]=s
        return p
    def __call__(self,boxes,width,height,features=None,per_class=False):
        p=self.rescore(boxes,width,height,features)
        t=np.asarray(self.info['class_thresholds'])[p[:,5].astype(int)] if per_class else self.info['global_threshold']
        return p[p[:,4]>=t]
