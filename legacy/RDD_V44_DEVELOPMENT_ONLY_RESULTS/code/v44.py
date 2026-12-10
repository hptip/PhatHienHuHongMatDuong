import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.special import logit,expit
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib
import core as o,packed as p
from v43_loader import load
from integrity import filehash
HERE=Path(__file__).parent
CFG=json.loads((HERE/'protocol_v44.json').read_text())
LEGACY=json.loads((HERE/'protocol.json').read_text())

def z(s):return logit(np.clip(s,1e-8,1-1e-8))
def gain(a,b):return None if a is None or b is None or a==0 else float(1-b/a)

def train(d):
 y=d['y']; c=d['c']; conf=(d['cf']>=.5)&(d['iou']<.1);mask=y|d['labeled']|conf
 weights=np.ones(len(y));hard=np.ones(len(y)); rg=np.array([r['region'] for r in d['rows']])[d['im']]
 for k,t in enumerate(CFG['class_targets']):
  m=c==k; a=p.cp(d,d['s'],y,k,t)
  if a:hard[m]=.25+2*np.exp(-np.abs(z(d['s'][m])-z(a['threshold']))/1.5)
 robust=hard.copy()
 for k in range(4):
  m=mask&(c==k);total=hard[m].sum();regions=np.unique(rg[m]);
  for r in regions:
   q=m&(rg==r);robust[q]*=np.clip(total/(len(regions)*max(hard[q].sum(),1e-9)),.25,4)
 kw=dict(max_iter=60,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=4,random_state=CFG['seed'])
 def fit(m,w):return HistGradientBoostingClassifier(**kw).fit(d['x'][m],y[m].astype(int),sample_weight=w[m])
 md={'shared':fit(mask,weights),'hard':fit(mask,hard),'specific':{},'robust':{}}
 for k in range(4):
  m=mask&(c==k)
  if min(np.bincount(y[m].astype(int),minlength=2))>=30:
   md['specific'][k]=fit(m,weights);md['robust'][k]=fit(m,robust)
 return md,{'TP':int((mask&y).sum()),'FP':int((mask&~y).sum()),'confuser_FP':int((mask&~y&conf).sum()),'specific_classes':list(md['specific'])}

def evidence(d,md):
 c=d['c'];x=d['x'];shared=z(md['shared'].predict_proba(x)[:,1]);hard=z(md['hard'].predict_proba(x)[:,1]);out={'shared':shared,'hard':hard}
 for k,default in [('specific',shared),('robust',hard)]:
  v=default.copy()
  for cls,m in md[k].items():
   ix=c==cls
   if ix.any():v[ix]=z(m.predict_proba(x[ix])[:,1])
  out[k]=v
 out['hybrid']=(out['hard']+out['robust'])/2
 return out

def combine(d,q,src,a,off=None):
 if src=='raw':return d['s'].copy()
 return expit(z(d['s'])+a*q[src]+(0 if off is None else np.array(off)[d['c']]))

def anchors(d,s):
 # Match fit raw score at each fixed positive recall, not a zero-recall operating point.
 h=p.hits(d,s); off=[]
 for k,t in enumerate(CFG['class_targets']):
  a=p.cp(d,d['s'],d['y'],k,t);b=p.cp(d,s,h,k,t)
  off.append(float(np.clip(z(a['threshold'])-z(b['threshold']),-2,2)) if a and b else 0.)
 return off

def metrics(d,s,full=False):
 h=p.hits(d,s);result={'gt':d['gt'].tolist(),'n_images':d['n']}; cp={}
 for k,t in enumerate(CFG['class_targets']):
  a=p.cp(d,s,h,k,t)
  if a:
   m=(d['c']==k)&(s>=a['threshold'])&~h
   a['confuser_fp']=int((m&(d['cf']>=.5)&(d['iou']<.1)).sum())
  cp[o.CLASSES[k]]=a
 result['class_points']=cp
 common=[cp[o.CLASSES[k]] for k in CFG['common_classes']]
 result['common_fp']=sum(a['fp'] for a in common) if all(a is not None for a in common) else None
 for t in (CFG['secondary_recall'],CFG['global_recall'],CFG['diagnostic_recall']):
  a=o.point(h,s,d['n'],d['gt'].sum(),t)
  if a:
   keep=s>=a['threshold'];a['class_recall']={k:float((h&keep&(d['c']==i)).sum()/d['gt'][i]) if d['gt'][i] else None for i,k in enumerate(o.CLASSES)}
  result[str(t)]=a
 result['map50']=float(np.mean([p.class_ap(d,s,h,c) for c in range(4) if d['gt'][c]]))
 if full:result['map5095']=p.eval_full(d,s)
 return result

def globalgain(a,b,t):
 x,y=a.get(str(t)),b.get(str(t));return gain(x['fp'],y['fp']) if x and y else None

def guards(a,b):
 g=globalgain(a,b,CFG['global_recall']);sec=globalgain(a,b,CFG['secondary_recall']);r=a[str(CFG['global_recall'])];s=b[str(CFG['global_recall'])];cg=gain(a['common_fp'],b['common_fp']); classes={}
 for c in o.CLASSES:
  x,y=a['class_points'][c],b['class_points'][c];classes[c]=bool(x and y and y['fp']<=x['fp']*(1+CFG['max_class_fp_relative_increase'])+1e-9)
 return dict(common=bool(cg is not None and cg>=0 and all(classes[o.CLASSES[k]] for k in CFG['common_classes'])),global_fp=bool(g is not None and g>=0 and sec is not None and sec>=0),map50=b['map50']>=a['map50']-CFG['max_map50_loss'],recall=bool(r and s and all(s['class_recall'][k] is not None and s['class_recall'][k]>=v-CFG['max_class_recall_loss'] for k,v in r['class_recall'].items() if v is not None)),d40=classes['D40'] and b['gt'][3]>=CFG['minimum_class_gt'],class_fp=classes)

def choose_ok(g):return all(g[k] for k in ('common','global_fp','map50','recall'))
def experiment(rows,visual,dest):
 dest.mkdir(parents=True,exist_ok=True);F=p.pack(rows['fit'],visual);S=p.pack(rows['selection'],visual);md,counts=train(F);fq=evidence(F,md);sq=evidence(S,md);base=metrics(S,S['s'],True)
 hist=[dict(source='raw',strength=0.,offsets=None,metrics=base,common_gain=0.,global_gain=0.,guards=guards(base,base))];chosen=hist[0]
 for src in CFG['sources']:
  for a in CFG['strengths']:
   off=anchors(F,combine(F,fq,src,a));sc=combine(S,sq,src,a,off);m=metrics(S,sc);gg=guards(base,m);entry=dict(source=src,strength=a,offsets=off,metrics=m,common_gain=gain(base['common_fp'],m['common_fp']),global_gain=globalgain(base,m,CFG['global_recall']),guards=gg);hist.append(entry);print(dest.name,src,a,entry['common_gain'],entry['global_gain'],choose_ok(gg),flush=True)
 for q in sorted([q for q in hist[1:] if choose_ok(q['guards'])],key=lambda q:(-q['common_gain'],CFG['sources'].index(q['source']),q['strength'])):
  sc=combine(S,sq,q['source'],q['strength'],q['offsets']);q['metrics']['map5095']=p.eval_full(S,sc)
  if q['metrics']['map5095']>=base['map5095']-CFG['max_map5095_loss']:chosen=q;break
 o.dump(dest/'selection.json',dict(fit_counts=counts,history=hist,selected=chosen))
 # Only the one selected configuration is evaluated on calibration.
 C=p.pack(rows['calibration'],visual);bc=metrics(C,C['s'],True);cs=combine(C,evidence(C,md),chosen['source'],chosen['strength'],chosen['offsets']);mc=metrics(C,cs,True);cg=gain(bc['common_fp'],mc['common_fp']);gg=guards(bc,mc);glob=globalgain(bc,mc,CFG['global_recall']);diag=[globalgain(base,chosen['metrics'],CFG['diagnostic_recall']),globalgain(bc,mc,CFG['diagnostic_recall'])];passed=bool(chosen['common_gain']>=CFG['min_gain'] and cg is not None and cg>=CFG['min_gain'] and chosen['global_gain']>=CFG['min_gain'] and glob is not None and glob>=CFG['min_gain'] and choose_ok(gg) and gg['d40'] and chosen['guards']['d40'] and mc['map5095']>=bc['map5095']-CFG['max_map5095_loss'] and all(v is not None and v>=0 for v in diag))
 thresholds=[mc['class_points'][c]['threshold'] if mc['class_points'][c] else None for c in o.CLASSES]
 summary=dict(branch=dest.name,visual=visual,source=chosen['source'],strength=chosen['strength'],offsets=chosen['offsets'],selection_raw=base,selection_selected=chosen['metrics'],selection_gain=chosen['common_gain'],selection_global_gain=chosen['global_gain'],calibration_raw=bc,calibration_selected=mc,calibration_gain=cg,calibration_global_gain=glob,calibration_guards=gg,diagnostic_gain=diag,calibration_class_thresholds=thresholds,passed=passed,internal_test='NOT_RUN',external_test='NOT_RUN')
 o.dump(dest/'summary.json',summary);joblib.dump(md,dest/'rankers.joblib',compress=3);print('DONE',dest.name,chosen['common_gain'],cg,passed,flush=True)

def main():
 a=argparse.ArgumentParser();a.add_argument('--dev',required=True);a.add_argument('--out',required=True);a.add_argument('--model',required=True);a.add_argument('--visual',action='store_true');args=a.parse_args();dev=Path(args.dev);assert args.model in CFG['models'] and (not args.visual or args.model=='A0');assert json.loads((dev/'protocol.json').read_text())==LEGACY;records=json.loads((dev/'records.json').read_text());assert all(r['region'] in CFG['regions'][r['role']] for r in records);assert len({r['id'] for r in records})==len(records);rows=load(dev,args.model,LEGACY);experiment(rows,args.visual,Path(args.out)/(args.model+('_visual' if args.visual else '_metadata')))
if __name__=='__main__':main()
