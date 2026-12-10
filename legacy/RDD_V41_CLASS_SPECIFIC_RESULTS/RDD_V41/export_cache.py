"""Copy verified V3.1 predictions, not model inference. Standard library only."""
import argparse, hashlib, json, math, os, random, time, zipfile
from pathlib import Path
MODELS=('A0','DB_yolo26s','DB_yolo26m','DB_yolov8s','M0','M1')
DOMAINS=('valid','test','SVRDD','WaterFilled')

def digest(b): return hashlib.sha256(b).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def manifests(z):
    lock=json.loads(z.read('reproducibility/final_lock.json'))
    r=json.loads(z.read('reproducibility/rdd_locked.json'))
    d={s:[x for x in r if x['split']==s or (s=='valid' and x['split']=='val')] for s in ('train','valid','test')}
    for s in ('SVRDD','WaterFilled'): d[s]=json.loads(z.read('manifests/'+s+'_locked.json'))
    return lock,d

def identity(lock,model,rows):
    return digest(json.dumps([lock['weights'][model],model=='A0',[(r['sha256'],r['boxes']) for r in rows]],sort_keys=True).encode())

def validate_row(row,r,feat):
    if row['id']!=r['sha256'] or row['gt']!=r['boxes']: raise ValueError('row ID/GT/order mismatch')
    pred=row['pred']
    if not isinstance(pred,list): raise ValueError('invalid prediction list')
    for p in pred:
        if len(p)!=6 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in p) or p[5] not in (0,1,2,3) or not 0<=p[4]<=1 or p[2]<p[0] or p[3]<p[1]: raise ValueError('invalid prediction')
    if feat:
        f=row.get('features')
        if not isinstance(f,list) or len(f)!=len(pred) or any(len(x)!=78 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in x) for x in f): raise ValueError('missing or invalid 78-D features')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--v2',required=True); p.add_argument('--root',required=True); p.add_argument('--out',required=True); p.add_argument('--minutes',type=float,default=12); p.add_argument('--no-features',action='store_true'); p.add_argument('--only-core',action='store_true',help='A0 and DB_yolo26s only'); a=p.parse_args()
    start=time.monotonic(); root=Path(a.root); out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise SystemExit('Output exists. Choose another filename; no overwrite.')
    with zipfile.ZipFile(a.v2) as z: lock,ds=manifests(z)
    dirs=[root/'research2026/V31_FPR_results/cache',root/'research2026/V3_FPR_results/cache']
    models=MODELS if not a.only_core else ('A0','DB_yolo26s')
    # Core files first; each member is staged and verified before inclusion.
    jobs=[(m,d) for m in models for d in ('valid','test','SVRDD')]+[(m,'WaterFilled') for m in models]
    index={'schema':1,'v2_sha256':filehash(a.v2),'source_protocol':'V3/V3.1 cache; imgsz640 conf.001 iou.7 max_det300; no new inference','files':{},'errors':{},'historical_test':True}
    tmp=out.with_suffix('.partial.zip'); stage=out.with_suffix('.member.tmp')
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for m,d in jobs:
                key=f'{m}_{d}'; expected=identity(lock,m,ds[d]); keep=(m=='A0' and d=='SVRDD' and not a.no_features)
                try:
                    if time.monotonic()-start>a.minutes*60: raise TimeoutError('export budget reached')
                    source=None
                    for folder in dirs:
                        f=folder/(key+'.jsonl'); meta=f.with_suffix('.identity.json')
                        if f.is_file() and meta.is_file() and json.loads(meta.read_text())==expected: source=f; break
                    if source is None: raise FileNotFoundError('cache missing or identity mismatch')
                    n=0; npred=0; hh=hashlib.sha256()
                    with source.open('r',encoding='utf8') as f, stage.open('wb') as s:
                        for line in f:
                            if n>=len(ds[d]): raise ValueError('extra cache rows')
                            if n%128==0 and time.monotonic()-start>a.minutes*60: raise TimeoutError('export budget reached')
                            row=json.loads(line); validate_row(row,ds[d][n],keep)
                            clean={k:row[k] for k in ('id','gt','pred')}
                            if keep: clean['features']=row['features']
                            b=(json.dumps(clean,separators=(',',':'),allow_nan=False)+'\n').encode(); s.write(b); hh.update(b); n+=1; npred+=len(row['pred'])
                    if n!=len(ds[d]): raise ValueError(f'partial cache {n}/{len(ds[d])}')
                    member='predictions/'+key+'.jsonl'; z.write(stage,member)
                    index['files'][key]={'member':member,'model':m,'domain':d,'rows':n,'predictions':npred,'features':keep,'identity':expected,'sha256':hh.hexdigest(),'source':str(source)}
                    print(f'PASS {key} {n} images {npred} boxes',flush=True)
                except Exception as e:
                    index['errors'][key]=str(e); print(f'SKIP {key}: {e}',flush=True)
                finally: stage.unlink(missing_ok=True)
                if time.monotonic()-start>a.minutes*60: break
            index['unattempted']=[f'{m}_{d}' for m,d in jobs if f'{m}_{d}' not in index['files'] and f'{m}_{d}' not in index['errors']]
            index['elapsed_seconds']=round(time.monotonic()-start,2); z.writestr('index.json',json.dumps(index,indent=2))
        os.replace(tmp,out)
    finally: stage.unlink(missing_ok=True)
    print(f'EXPORT {out} | {len(index["files"])} verified files | {out.stat().st_size/1048576:.1f} MiB | {index["elapsed_seconds"]} s',flush=True)
    if not {'A0_valid','A0_test','A0_SVRDD'}<=set(index['files']): raise SystemExit('PARTIAL: A0 core cache missing. Save ZIP; do not run YOLO automatically.')

if __name__=='__main__': main()
