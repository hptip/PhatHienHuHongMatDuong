"""Exact upper bound for D40 recall with fixed cached box positions/classes. Development input only."""
import json,collections,argparse
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from core import overlaps,arr,dump
from integrity import filehash,validate_row

def main():
 a=argparse.ArgumentParser();a.add_argument('--dev',required=True);a.add_argument('--out',required=True);x=a.parse_args();p=Path(x.dev);records=json.loads((p/'records.json').read_text());audit=json.loads((p/'audit.json').read_text());assert filehash(p/'A0.jsonl')==next(q['sha256'] for q in audit['files'] if q['model']=='A0');assert all(r['region'] in ('Chaoyang','Fengtai','Haidian','Dongcheng') for r in records);counts=collections.defaultdict(lambda:[0,0,0]);n=0
 with (p/'A0.jsonl').open() as f:
  for i,line in enumerate(f):
   rec=records[i];r=json.loads(line);assert r['id']==rec['sha256'] and r['gt']==rec['boxes'];n+=1;a=arr(r['pred'],6);g=arr(r['gt'],5);a=a[a[:,5]==3];g=g[g[:,0]==3];k=rec['role'];counts[k][0]+=len(g);counts[k][2]+=len(a)
   if len(a) and len(g):
    ov=overlaps(a[:,:4],g[:,1:])[0];counts[k][1]+=int((maximum_bipartite_matching(csr_matrix(ov>=.5),perm_type='column')>=0).sum())
 assert n==len(records);dump(x.out,{k:{'gt':v[0],'max_matchable_tp':v[1],'cached_predictions':v[2],'recall_upper_bound':v[1]/v[0]} for k,v in counts.items()})
if __name__=='__main__':main()
