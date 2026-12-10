import run45 as v,run46 as h,core as o,packed as p,develop as old
import numpy as np,joblib,json
from pathlib import Path
from integrity import filehash
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'; PRO=json.loads(Path(__file__).with_name('final_protocol.json').read_text())
def transform(rows,md,e,kind):
 d=p.pack(rows); b=e.get('box',.5); c=p.pack(v.corrected(rows,d,v.predict_box(d,md['box']),b)) if b else d
 ev=h.evidence(c,md['rank'])[e['source']] if kind=='V46' else v.ev(c,md['rank']); s=v.score(c,ev,e.get('strength',e.get('rank')),e['offsets']);return c,s

def check(base,m):return v.gain(base,m)>=PRO['min_gain'] and v.guard(base,m) and m['map5095']>=base['map5095']-.01
