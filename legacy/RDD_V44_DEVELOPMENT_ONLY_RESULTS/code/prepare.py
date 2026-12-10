import argparse,json,zipfile,hashlib,collections
from pathlib import Path
from integrity import filehash,identity,validate_row
import core as o

def main():
 a=argparse.ArgumentParser();a.add_argument('--v2',required=True);a.add_argument('--cache',required=True);a.add_argument('--out',required=True);x=a.parse_args();out=Path(x.out);out.mkdir(exist_ok=False,parents=True);cfg=json.loads(Path(__file__).with_name('protocol.json').read_text());roles={r:k for k,rr in cfg['regions'].items() for r in rr}
 with zipfile.ZipFile(x.v2) as z:
  records=json.loads(z.read('manifests/SVRDD_locked.json'));lock=json.loads(z.read('reproducibility/final_lock.json'))
 def region(r):return r['path'].split('/SVRDD_YOLO/',1)[1].split('/')[0]
 keep={i:{**r,'id':r['sha256'],'region':region(r),'role':roles[region(r)]} for i,r in enumerate(records) if region(r) in roles}
 groups=o.grouping(list(keep.values()));role_by_group={}
 for r,g in zip(keep.values(),groups):role_by_group.setdefault(g,set()).add(r['role'])
 keep={i:r for (i,r),g in zip(keep.items(),groups) if len(role_by_group[g])==1}
 o.dump(out/'records.json',list(keep.values()));o.dump(out/'protocol.json',cfg)
 counts=collections.Counter(r['role'] for r in keep.values());audit=[]
 with zipfile.ZipFile(x.cache) as z:
  idx=json.loads(z.read('index.json'));assert idx['v2_sha256']==filehash(x.v2)
  for m in cfg['models']:
   meta=idx['files'][m+'_SVRDD'];member='predictions/'+m+'_SVRDD.jsonl';assert meta['member']==member and meta['identity']==identity(lock,m,records);assert meta['model']==m and meta['domain']=='SVRDD' and meta['features']==(m=='A0')
   dest=out/(m+'.jsonl');h=hashlib.sha256();n=0;total=0
   with z.open(member) as f,dest.open('wb') as w:
    for i,line in enumerate(f):
     h.update(line);total+=1
     if i not in keep:continue
     row=json.loads(line);validate_row(row,keep[i],meta['features']);w.write(line);n+=1
   assert total==len(records)==meta['rows'] and n==len(keep) and h.hexdigest()==meta['sha256'];audit.append({'model':m,'member':member,'dev_rows':n,'skipped_rows_not_decoded':total-n,'sha256':filehash(dest),'source_verified':True});print(m,n,flush=True)
 o.dump(out/'audit.json',{'counts':dict(counts),'excluded_cross_role':sum(region(r) in roles for r in records)-len(keep),'files':audit,'note':'Mixed SVRDD stream read for integrity and positional filtering; Xicheng prediction rows not decoded, retained or evaluated. RDD test and WaterFilled members not opened.'})
if __name__=='__main__':main()
