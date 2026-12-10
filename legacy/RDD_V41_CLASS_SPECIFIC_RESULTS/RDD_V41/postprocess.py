"""Apply an offline-selected configuration to detector outputs (xyxy, confidence, class).
Only load joblib artifacts you created and trust. No ground-truth is required at inference.
"""
import json
from pathlib import Path
import numpy as np
import joblib
from offline import transform,arr

class Postprocessor:
    def __init__(self,config,weights=None):
        p=Path(config); self.info=json.loads(p.read_text()); self.cfg=dict(self.info['config'])
        if weights is not None:
            from export_cache import filehash
            if filehash(weights)!=self.info.get('model_sha256'): raise ValueError('Detector weight hash mismatch')
        if self.info['threshold'] is None: raise ValueError('No qualified operating threshold')
        if 'clf' in self.cfg:self.cfg['clf']=joblib.load(p.parent/self.info['classifier'])
    def __call__(self,boxes,width,height,features=None):
        p=arr(boxes,6); r={'p':p,'w':width,'h':height}
        if self.cfg.get('visual'):
            if features is None: raise ValueError('visual model requires matching 78-D V3 features per detection')
            r['features']=features
        y=transform([r],**self.cfg)[0]['p']; return y[y[:,4]>=self.info['threshold']]
