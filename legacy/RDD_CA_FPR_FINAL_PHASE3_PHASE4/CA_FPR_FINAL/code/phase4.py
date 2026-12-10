from final_common import *
import zipfile,sys,time,csv
from collections import defaultdict
V2=Path(sys.argv[1]); CACHE=Path(sys.argv[2]); MODEL=sys.argv[3]; assert MODEL in PRO['models'];frozen=ROOT/'frozen';cfg=json.loads((frozen/'config.json').read_text());assert json.loads((OUT/'validation.json').read_text())['status']=='FROZEN';assert cfg['protocol_sha256']==filehash(Path(__file__).with_name('final_protocol.json'));assert cfg['postprocessor_sha256']==filehash(frozen/'model.joblib');assert all(filehash(Path(__file__).with_name(k))==v for k,v in cfg['code_sha256'].items());md=joblib.load(frozen/'model.joblib') if MODEL=='A0' else None
z=zipfile.ZipFile(CACHE);idx=json.loads(z.read('index.json'));assert idx['v2_sha256']==filehash(V2);q=zipfile.ZipFile(V2);lock=json.loads(q.read('reproducibility/final_lock.json'));assert lock['weights'][MODEL]==cfg['weights'][MODEL]

def evaluated(rows,t,grid,water=False):
 if water:rows=[{**r,'p':r['p'][r['p'][:,5]==3]} for r in rows]
 pre=o.prepared(rows);m=o.metrics(rows,grid,True);m['fixed']=o.fixed(pre,t);m['ap_class']={};hh,ss,cc,_,ng=o.rank_arrays(pre)
 for i,k in enumerate(o.CLASSES):m['ap_class'][k]=o.ap(hh[cc==i],ss[cc==i],ng[i]) if ng[i] else None
 return m

def boot(rows,a,b):
 # paired cluster resampling of fixed threshold image counts
 keys=o.grouping(rows); groups=defaultdict(lambda:np.zeros(5));aa=np.array(a['fixed']['per_image']);bb=np.array(b['fixed']['per_image']);assert np.array_equal(aa[:,2],bb[:,2]);
 for k,x,y in zip(keys,aa,bb):groups[k]+=np.array([1,y[1]-x[1],y[0]-x[0],x[2],0]);g=np.array(list(groups.values()))
 rng=np.random.default_rng(42);res=[]
 for j in range(3000):
  s=g[rng.integers(0,len(g),len(g))].sum(0);res.append([s[1]/s[0],s[2]/s[3] if s[3] else 0])
 return {'clusters':len(g),'reps':3000,'delta_fppi_ci95':np.quantile(res,[.025,.975],axis=0)[:,0].tolist(),'delta_recall_ci95':np.quantile(res,[.025,.975],axis=0)[:,1].tolist()}

res={'model':MODEL,'thresholds':cfg['thresholds'],'domains':{},'access':[]};dest=OUT/(MODEL+'_final.json')
for domain,grid in [('test',PRO['rdd_grid']),('SVRDD',PRO['svrdd_grid']),('WaterFilled',PRO['water_grid'])]:
 records=json.loads(q.read('reproducibility/rdd_locked.json' if domain=='test' else f'manifests/{domain}_locked.json'));records=[r for r in records if r['split']=='test'] if domain=='test' else records
 meta=idx['files'][MODEL+'_'+domain];assert meta['domain']==domain and meta['model']==MODEL;rows=o.load_rows(z,meta,records,lock);res['access'].append({'member':meta['member'],'sha256':meta['sha256'],'rows':len(rows)});variants={MODEL:rows}
 if md is not None:
  c,s=transform(rows,md,cfg,cfg['kind']);updated=[]
  for r,(a,b) in zip(c['rows'],c['slices']):
   pred=r['p'].copy();pred[:,4]=s[a:b];updated.append({**r,'p':pred})
  variants['CA-FPR']=updated
 subsets=[(domain,np.arange(len(rows)))];
 if domain=='SVRDD':subsets.append(('Xicheng',np.array([i for i,r in enumerate(rows) if r['region']=='Xicheng'])))
 for label,ii in subsets:
  vals={k:evaluated([rs[i] for i in ii],cfg['thresholds'][k],grid,domain=='WaterFilled') for k,rs in variants.items()};res['domains'][label]=vals
  if md is not None:res['domains'][label]['paired_fixed_bootstrap']=boot([rows[i] for i in ii],vals[MODEL],vals['CA-FPR'])
  print(MODEL,label,[(k,v.get(str(grid[-1])),v.get('map50')) for k,v in vals.items() if k!='paired_fixed_bootstrap'],flush=True);o.dump(dest,res)
print('DONE',MODEL,flush=True)
