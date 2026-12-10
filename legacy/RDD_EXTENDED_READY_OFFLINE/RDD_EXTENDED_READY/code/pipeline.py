"""Server pipeline: explicit commands for preflight, development, lock and historical test."""
import argparse,collections,csv,shutil,time,sys,random,glob,subprocess
from common import *
from metrics import evaluate
CFG=read(ROOT/'protocol.json'); PLAN=read(ROOT/'plan/weights.json')
def paths(a):return Path(a.work).resolve(),Path(a.prepared).resolve()
def setup(a):
 import torch,ultralytics
 from ultralytics import YOLO
 require(ultralytics.__version__=='8.4.212','Need exact historical Ultralytics 8.4.212; no automatic upgrade')
 require(a.device=='cpu' or torch.cuda.is_available(),'GPU unavailable')
 require(sha(a.a0)==PLAN['A0'],'A0 checkpoint mismatch');print('ENV',sys.version,torch.__version__,ultralytics.__version__,torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',flush=True)
 return YOLO

def predict(YOLO,weights,rr,device,batch=16):
 import eca # ensure custom checkpoint class importable
 model=YOLO(str(weights));mp=classmap(model.names);out=[]
 for i in range(0,len(rr),batch):
  group=rr[i:i+batch];res=model.predict([r['file'] for r in group],imgsz=CFG['imgsz'],conf=CFG['score_floor'],iou=CFG['iou'],max_det=CFG['max_det'],device=device,verbose=False,half=False,rect=False,augment=False)
  require(len(res)==len(group),'inference count mismatch')
  for r,z in zip(group,res):
   require(tuple(z.orig_shape)==(r['height'],r['width']),'shape mismatch '+r['file']);b=z.boxes.data.detach().cpu().numpy();require(b.shape[1]==6,'unexpected detection array');p=[[float(v) for v in q[:5]]+[mp[int(q[5])]] for q in b];require(all(np.isfinite(q).all() for q in p),'non-finite predictions');out.append(p)
  if i%512==0:print('infer',Path(weights).name,i,'/',len(rr),flush=True)
 return out

def materialize(folder,tr,va):
 # Unique aliases permit controlled repeats. Original images are never edited.
 import yaml
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 for split,rr in [('train',tr),('val',va)]:
  (folder/'images'/split).mkdir(parents=True,exist_ok=True);(folder/'labels'/split).mkdir(parents=True,exist_ok=True)
  expected=set()
  for i,r in enumerate(rr):
   name=f'{i:06d}_{r["sha256"][:16]}';src=Path(r['file']);dest=folder/'images'/split/(name+src.suffix.lower());expected.add(dest.name)
   if dest.is_symlink():require(dest.resolve()==src.resolve(),'stale data alias')
   elif dest.exists():require(os.path.samefile(src,dest),'stale data alias')
   else:
    try:os.link(src,dest)
    except OSError:dest.symlink_to(src.resolve())
   text=[];w,h=r['width'],r['height']
   for c,x,y,X,Y in target_boxes(r):
    x,X=max(0,x),min(w,X);y,Y=max(0,y),min(h,Y);text.append(f'{c} {(x+X)/(2*w):.9f} {(y+Y)/(2*h):.9f} {(X-x)/w:.9f} {(Y-y)/h:.9f}')
   (folder/'labels'/split/(name+'.txt')).write_text('\n'.join(text)+('\n' if text else ''))
  require(set(x.name for x in (folder/'images'/split).iterdir())==expected,'stale extra image files; use clean work directory')
  for f in (folder/'labels').glob('*.cache'):f.unlink()
 data={'path':str(folder.resolve()),'train':'images/train','val':'images/val','names':dict(enumerate(NAMES))};f=folder/'data.yaml';f.write_text(yaml.safe_dump(data,sort_keys=False));return f

def mine_water(YOLO,a,rr):
 if not rr:return {}
 pp=predict(YOLO,a.a0,rr,a.device,a.batch);hard={}
 for r,p0 in zip(rr,pp):
  p=np.asarray(p0,float).reshape(-1,6);p=p[(p[:,5]==3)&(p[:,4]>=CFG['hard_min_confidence'])];c=np.asarray([b[1:] for b in r['boxes'] if b[0]==7],float).reshape(-1,4);gt=np.asarray(target_boxes(r),float).reshape(-1,5)
  if len(p) and len(c):
   keep=(iou(p[:,:4],c,True).max(1)>=.5)&((iou(p[:,:4],gt[:,1:]).max(1)<.1) if len(gt) else True)
   if keep.any():hard[r['sha256']]=float(p[keep,4].max())
 return hard

def schedule(rr,hard):
 base=[r for r in rr if r['source']=='RDD2022'];extra=[r for r in rr if r['source']!='RDD2022'];require(base and extra,'need base and supplement');rng=random.Random(CFG['seed']);repeat=rng.sample(base,len(extra)) if len(extra)<=len(base) else rng.choices(base,k=len(extra));weighted=[]
 # Preserve source and target-presence strata; never remove reviewed wet-positive images.
 def stratum(r):return (r['source'],any(b[0]==8 for b in r.get('boxes',[])),bool(target_boxes(r)),any(b[0]==7 for b in r.get('boxes',[])))
 for k in sorted(set(stratum(r) for r in extra)):
  group=[r for r in extra if stratum(r)==k];h=[r for r in group if max(r.get('hard',0),hard.get(r['sha256'],0))>0];ids={r['sha256'] for r in h};easy=[r for r in group if r['sha256'] not in ids];n=min(len(easy),int(len(group)*CFG['hard_replay_fraction'])) if h and not k[1] else 0
  # Replace easy supplemental slots by hard replays within same source; exact equal size.
  weighted+=h+sorted(easy,key=lambda r:key(r['sha256']))[n:]+[h[i%len(h)] for i in range(n)]
 require(len(weighted)==len(extra),'sampling size mismatch');return {'E0':base+repeat,'E1':base+extra,'E2':base+weighted,'E3':base+weighted}

def summaries(rr,pp,locked=None,full=False):
 domains={};groups={'RDD':[i for i,r in enumerate(rr) if r['source']=='RDD2022'],'SVRDD':[i for i,r in enumerate(rr) if r['source']=='SVRDD'],'Water':[i for i,r in enumerate(rr) if r['source']=='WaterFilled' or any(b[0] in (7,8) for b in r['boxes'])]}
 for d,ids in groups.items():
  require(ids,'missing '+d);r=[rr[i] for i in ids];p=[pp[i] for i in ids];classes=(0,1,2,3) if d=='RDD' else (0,1,2) if d=='SVRDD' else (3,);target=CFG['rdd_recall'] if d=='RDD' else CFG['crack_recall'] if d=='SVRDD' else .05
  th=locked if locked is not None else ((domains.get('RDD',{}).get('matched') or {}).get('threshold'))
  domains[d]=evaluate(r,p,classes,target,th)
 if full:
  ids=groups['SVRDD'];domains['SVRDD_all']=evaluate([rr[i] for i in ids],[pp[i] for i in ids],(0,1,2,3),.2,locked)
 require(domains['RDD']['matched'] is not None or locked is not None,'RDD target unreachable')
 return domains

def gate(base,cand):
 br,cr=base['RDD'],cand['RDD'];bs,cs=base['SVRDD']['matched'],cand['SVRDD']['matched'];bw,cw=base['Water']['locked'],cand['Water']['locked'];out={}
 def gain(x,y):return (x-y)/x if x else None
 if not br['matched'] or not cr['matched'] or not bs or not cs or not bw or not cw:return {'pass':False,'reason':'unreachable operating point'}
 b,c=br['matched'],cr['matched'];pg=gain(bs['patch_fp'],cs['patch_fp']);wg=gain(bw['water_alarm_images'],cw['water_alarm_images']);wet=(cw['wet_recall']-bw['wet_recall']) if cw['wet_recall'] is not None and bw['wet_recall'] is not None else None
 out={'patch_gain':pg,'water_alarm_gain':wg,'wet_recall_gain':wet,'rdd_fp_gain':gain(b['fp'],c['fp']),'checks':{'patch':pg is not None and pg>=CFG['minimum_patch_reduction'],'water':wg is not None and wg>=CFG['minimum_water_reduction'],'wet':wet is not None and wet>=CFG['minimum_wet_recall_gain'],'water_d40_recall':bw['recall'] is not None and cw['recall'] is not None and cw['recall']>=bw['recall']-CFG['max_class_recall_loss'],'rdd_fp':c['fp']<=b['fp'],'map50':cr['map50']>=br['map50']-CFG['max_map50_loss'],'map5095':cr['map5095']>=br['map5095']-CFG['max_map5095_loss'],'class_recall':all(y is not None and y>=x-CFG['max_class_recall_loss'] for x,y in zip(b['class_recall'],c['class_recall']) if x is not None)}};out['pass']=all(out['checks'].values());return out

def comparators(a):
 out={}
 for name in ('DB_yolov8s','DB_yolo26s','DB_yolo26m'):
  w=getattr(a,name);require(w and sha(w)==PLAN[name],'missing/mismatched original comparator '+name);out[name]=Path(w)
 return out
def latency(YOLO,a,work,chosen,sel):
 import torch,statistics
 rr=sorted([r for r in sel if r['source']=='RDD2022'],key=lambda r:key(r['sha256']))[:64];require(len(rr)==64,'insufficient latency sample');out={}
 def sync():
  if a.device!='cpu':torch.cuda.synchronize()
 for name,w in [('A0',a.a0),(chosen,work/'runs'/chosen/'weights/last.pt')]:
  model=YOLO(str(w));kw=dict(imgsz=640,conf=CFG['score_floor'],iou=CFG['iou'],max_det=CFG['max_det'],device=a.device,verbose=False,half=False,rect=False,augment=False)
  for r in rr[:8]:model.predict(r['file'],**kw)
  times=[]
  for _ in range(3):
   sync();t=time.perf_counter()
   for r in rr:model.predict(r['file'],**kw)
   sync();times.append(time.perf_counter()-t)
  out[name]={'seconds':times,'fps':len(rr)/statistics.median(times)}
 out['ratio']=out[chosen]['fps']/out['A0']['fps'];out['passed']=out['ratio']>=.90;return out
def development(a):
 YOLO=setup(a);work,prep=paths(a);comp=comparators(a);
 if 'E3' in a.models:
  sm=read(Path(a.smoke_report));require(sm['status']=='PASS' and sm['a0_sha256']==sha(a.a0),'real ECA smoke must pass before E3')
 require(read(prep/'readiness.json')['ready'],'prepared data not ready');require(read(prep/'prepare_audit.json')['ready'],'audit not ready');tr=rows(prep/'train.jsonl');sel=rows(prep/'selection.jsonl');require(all(r['role']=='train' for r in tr) and all(r['role']=='selection' for r in sel),'role mismatch');va=[r for r in sel if r['source']=='RDD2022'];work.mkdir(parents=True,exist_ok=True)
 runlock={'a0':sha(a.a0),'prepared':{k:sha(prep/(k+'.jsonl')) for k in ('train','selection','calibration')},'protocol':sha(ROOT/'protocol.json'),'epochs':a.epochs,'batch':a.batch,'device':a.device,'models':a.models,'comparators':{k:sha(v) for k,v in comp.items()},'code_sha256':code_hashes()}
 if (work/'development_lock.json').exists():require(read(work/'development_lock.json')==runlock,'run config changed; use new work path')
 else:dump(work/'development_lock.json',runlock)
 start=time.monotonic();budget=a.minutes*60
 def checktime():require(time.monotonic()-start<budget,'session budget reached; resume next session')
 hp=work/'water_hard.json'
 if hp.exists():hard=read(hp)
 else:checktime();hard=mine_water(YOLO,a,[r for r in tr if any(b[0]==7 for b in r['boxes'])]);dump(hp,hard)
 schedules=schedule(tr,hard);dump(work/'sample_counts.json',{k:{'slots':len(v),'unique':len({r['sha256'] for r in v}),'by_source':dict(collections.Counter(r['source'] for r in v))} for k,v in schedules.items()})
 for name in a.models:
  checktime();data=materialize(work/'datasets'/name,schedules[name],va);dest=work/'runs'/name;last=dest/'weights/last.pt';done=dest/'completed.json';dest.mkdir(parents=True,exist_ok=True)
  from trainer import ECATrainer
  if not done.exists():
   epfiles=sorted((dest/'weights').glob('epoch*.pt'),key=lambda p:int(p.stem[5:]) if p.stem[5:].isdigit() else -1)
   resume_from=epfiles[-1] if epfiles else (last if last.exists() else None)
   completed_rows=list(csv.DictReader((dest/'results.csv').open())) if (dest/'results.csv').exists() else []
   if len(completed_rows)>=a.epochs and last.exists():dump(done,{'epochs':len(completed_rows),'sha256':sha(last)})
  if not done.exists():
   model=YOLO(str(resume_from or a.a0));kwargs={'trainer':ECATrainer} if name=='E3' else {}
   def stop(trainer):
    if time.monotonic()-start>=budget:trainer.stop=True
   model.add_callback('on_model_save',stop)
   if resume_from:model.train(resume=True,device=a.device,**kwargs)
   else:model.train(data=str(data),epochs=a.epochs,imgsz=CFG['imgsz'],batch=a.batch,device=a.device,workers=CFG['workers'],optimizer=CFG['optimizer'],lr0=CFG['lr0'],seed=CFG['seed'],deterministic=True,amp=True,cos_lr=True,mosaic=0.,mixup=0.,cutmix=0.,copy_paste=0.,warmup_epochs=.5,patience=0,save=True,save_period=1,project=str(work/'runs'),name=name,exist_ok=True,plots=True,**kwargs)
   # last.pt may be stripped at end; results.csv is the completed-epoch evidence.
   with (dest/'results.csv').open() as f:completed=len(list(csv.DictReader(f)))
   require(completed>=a.epochs,'budget stop/incomplete training; run the same command again to resume from latest saved epoch checkpoint')
   require(last.exists(),'missing last.pt');dump(done,{'epochs':completed,'sha256':sha(last)})
  require(read(done)['sha256']==sha(last),'trained weight changed')
  out=work/'selection'/f'{name}.json'
  if not out.exists():checktime();p=predict(YOLO,last,sel,a.device,a.batch);dump(out,{'model':name,'sha256':sha(last),'metrics':summaries(sel,p)})
 checktime();base=read(work/'selection/E0.json')['metrics'];historical=work/'selection/A0.json'
 if not historical.exists():dump(historical,{'model':'A0','metrics':summaries(sel,predict(YOLO,a.a0,sel,a.device,a.batch))})
 candidates=[]
 for name in a.models:
  if name=='E0':continue
  m=read(work/'selection'/f'{name}.json')['metrics'];g=gate(base,m);g0=gate(read(historical)['metrics'],m);candidates.append({'name':name,'gate_vs_E0':g,'gate_vs_A0':g0,'pass':g['pass'] and g0['pass']})
 with (work/'ablation_selection.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['model','RDD_FP_R55','RDD_FPPI_R55','RDD_mAP50','RDD_mAP50_95','patch_FP_R20','water_alarm_images_RDD_threshold','wet_recall_RDD_threshold','gate_vs_E0_and_A0'])
  flags={c['name']:c['pass'] for c in candidates}
  for n in ['A0']+a.models:
   z=read(work/'selection'/f'{n}.json')['metrics'];r=z['RDD']['matched'] or {};v=z['SVRDD']['matched'] or {};q=z['Water']['locked'] or {};w.writerow([n,r.get('fp'),r.get('fppi'),z['RDD']['map50'],z['RDD']['map5095'],v.get('patch_fp'),q.get('water_alarm_images'),q.get('wet_recall'),flags.get(n)])
 dump(work/'selection_decision.json',{'candidates':candidates,'test':'NOT_RUN'})
 eligible=[c for c in candidates if c['pass']]
 if not eligible:print('HOLD_DEVELOPMENT: no candidate passed',flush=True);return
 # Prefer greatest balanced benefit, then simpler E1/E2/E3. No calibration data used for this choice.
 chosen=max(eligible,key=lambda c:(min(c['gate_vs_E0']['patch_gain'],c['gate_vs_E0']['water_alarm_gain']),-int(c['name'][1])) )['name'];
 comp_selection={}
 for n,w in comp.items():
  f=work/'selection'/f'{n}.json'
  if not f.exists():checktime();dump(f,{'sha256':sha(w),'metrics':summaries(sel,predict(YOLO,w,sel,a.device,a.batch))})
  comp_selection[n]=read(f)['metrics']
 chosen_fp=read(work/'selection'/f'{chosen}.json')['metrics']['RDD']['matched']['fppi'];beats=all(v['RDD']['matched'] is not None and chosen_fp<v['RDD']['matched']['fppi'] for v in comp_selection.values());dump(work/'selection_comparators.json',{'selected':chosen,'beats_raw_RDD_FPPI':beats,'fppi':{k:v['RDD']['matched']['fppi'] if v['RDD']['matched'] else None for k,v in comp_selection.items()}})
 if not beats:print('HOLD_DEVELOPMENT: selected candidate does not beat original comparators on RDD Selection FPPI');return
 d={'selected':chosen,'sha256':sha(work/'runs'/chosen/'weights/last.pt'),'protocol':sha(ROOT/'protocol.json')};lock=work/'selected.json'
 if lock.exists():require(read(lock)==d,'selection changed')
 else:dump(lock,d)
 checktime();cal=rows(prep/'calibration.jsonl');require(all(r['role']=='calibration' for r in cal),'role mismatch');res={}
 for n,w in [('A0',a.a0),('E0',work/'runs/E0/weights/last.pt'),(chosen,work/'runs'/chosen/'weights/last.pt')]:
  f=work/'calibration'/f'{n}.json'
  if not f.exists():checktime();dump(f,{'sha256':sha(w),'metrics':summaries(cal,predict(YOLO,w,cal,a.device,a.batch))})
  res[n]=read(f)['metrics']
 g=gate(res['E0'],res[chosen]);g0=gate(res['A0'],res[chosen]);passed=g['pass'] and g0['pass'];comp_cal={}
 if passed:
  for n,w in comp.items():
   f=work/'calibration'/f'{n}.json'
   if not f.exists():checktime();dump(f,{'sha256':sha(w),'metrics':summaries(cal,predict(YOLO,w,cal,a.device,a.batch))})
   comp_cal[n]=read(f)['metrics']
  chosen_fp=res[chosen]['RDD']['matched']['fppi'];passed=all(v['RDD']['matched'] is not None and chosen_fp<v['RDD']['matched']['fppi'] for v in comp_cal.values())
 speed=None
 if passed:
  checktime();sp=work/'latency.json'
  if not sp.exists():dump(sp,latency(YOLO,a,work,chosen,sel))
  speed=read(sp);passed=bool(speed['passed'])
 dump(work/'gate.json',{'passed':passed,'selected':chosen,'vs_E0':g,'vs_A0':g0,'beats_raw_RDD_FPPI':bool(comp_cal and all(v['RDD']['matched'] is not None and res[chosen]['RDD']['matched']['fppi']<v['RDD']['matched']['fppi'] for v in comp_cal.values())),'speed':speed,'threshold':res[chosen]['RDD']['matched']['threshold'],'test':'NOT_RUN'});print('VALIDATION_GATE',passed,flush=True)

def code_hashes():return {p.name:sha(p) for p in sorted((ROOT/'code').glob('*.py'))}
def freeze(a):
 work,prep=paths(a);runlock=read(work/'development_lock.json');require(runlock['protocol']==sha(ROOT/'protocol.json') and runlock['code_sha256']==code_hashes() and all(sha(prep/(k+'.jsonl'))==v for k,v in runlock['prepared'].items()),'development data/protocol changed');g=read(work/'gate.json');require(g['passed'],'validation gate not passed');s=read(work/'selected.json');require(s['selected']==g['selected'],'selection mismatch');src=work/'runs'/s['selected']/'weights/last.pt';require(sha(src)==s['sha256'],'selected checkpoint changed');d=work/'frozen';d.mkdir(exist_ok=False);shutil.copy2(src,d/'best.pt');dump(d/'lock.json',{'selected':s['selected'],'weight_sha256':sha(d/'best.pt'),'threshold':g['threshold'],'protocol_sha256':sha(ROOT/'protocol.json'),'test_manifest_sha256':sha(prep/'test.jsonl'),'selection_sha256':sha(work/'selected.json'),'gate_sha256':sha(work/'gate.json'),'code_sha256':code_hashes(),'e0_sha256':sha(work/'runs/E0/weights/last.pt'),'calibration_sha256':sha(prep/'calibration.jsonl')});print('FROZEN; explicit final command required')

def final(a):
 YOLO=setup(a);work,prep=paths(a);lock=read(work/'frozen/lock.json');require(sha(work/'frozen/best.pt')==lock['weight_sha256'] and sha(prep/'test.jsonl')==lock['test_manifest_sha256'] and sha(ROOT/'protocol.json')==lock['protocol_sha256'] and code_hashes()==lock['code_sha256'] and sha(work/'gate.json')==lock['gate_sha256'] and sha(prep/'calibration.jsonl')==lock['calibration_sha256'] and sha(work/'runs/E0/weights/last.pt')==lock['e0_sha256'],'lock mismatch');require(a.ack_historical,'Use --ack-historical: old Test was previously observed, SVRDD and WaterFilled now held-out portions not independent external datasets')
 rr=rows(prep/'test.jsonl');require(all(r['role']=='test' for r in rr),'role mismatch');cal=rows(prep/'calibration.jsonl');models={'A0':Path(a.a0),'Proposed':work/'frozen/best.pt','E0':work/'runs/E0/weights/last.pt'}
 for name in ('DB_yolov8s','DB_yolo26s','DB_yolo26m'):
  w=getattr(a,name);require(w and sha(w)==PLAN[name],'missing/mismatched original baseline '+name);models[name]=Path(w)
 result={}
 for n,w in models.items():
  f=work/'final'/f'{n}.json'
  if not f.exists():
   th=lock['threshold'] if n=='Proposed' else summaries(cal,predict(YOLO,w,cal,a.device,a.batch))['RDD']['matched']['threshold'];dump(f,{'sha256':sha(w),'threshold':th,'metrics':summaries(rr,predict(YOLO,w,rr,a.device,a.batch),th,full=True)})
  result[n]=read(f);require(result[n]['sha256']==sha(w),'stale final benchmark')
 dump(work/'final/summary.json',{'models':result,'warning':'historical held-out data; comparison with public checkpoints is system-level, training exposure may differ; water dataset review is required; no test tuning'})
 with (work/'final/benchmark.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['model','domain','images','mAP50','mAP50-95','matched_recall','matched_FPPI','locked_recall','locked_FPPI','patch_FP_at_matched','water_alarm_images_locked','wet_recall_locked'])
  for n,x in result.items():
   for d,m in x['metrics'].items():
    p=m['matched'] or {};q=m['locked'] or {};w.writerow([n,d,m['images'],m['map50'],m['map5095'],p.get('recall'),p.get('fppi'),q.get('recall'),q.get('fppi'),p.get('patch_fp'),q.get('water_alarm_images'),q.get('wet_recall')])
 print('FINAL_COMPLETE',flush=True)

def preflight(a):
 YOLO=setup(a);m=YOLO(str(a.a0));require(classmap(m.names)==dict(enumerate(range(4))),'A0 class order mismatch');from eca import attach,ECAWrapper
 import copy,torch
 base=m.model.eval().cpu();modified=copy.deepcopy(base);index=attach(modified);modified.eval();x=torch.zeros(1,3,640,640)
 with torch.no_grad():p=base(x);q=modified(x)
 def flatten(v):
  if torch.is_tensor(v):return [v]
  if isinstance(v,dict):return [t for k in sorted(v) for t in flatten(v[k])]
  if isinstance(v,(list,tuple)):return [t for z in v for t in flatten(z)]
  return []
 pp,qq=flatten(p),flatten(q);require(pp and len(pp)==len(qq) and all(torch.allclose(x,y,atol=1e-6,rtol=1e-5) for x,y in zip(pp,qq)),'identity forward parity failed');require(sum(x.numel() for x in modified.parameters())-sum(x.numel() for x in base.parameters())==3,'parameter count mismatch');print('REAL A0 ECA identity parity PASS; P3 layer',index,'+3 parameters; trainer/save/resume not exercised',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','develop','freeze','final']);p.add_argument('--work',default=str(ROOT/'work'));p.add_argument('--prepared',default=str(ROOT/'prepared'));p.add_argument('--a0',default=str(ROOT/'weights/A0.pt'));p.add_argument('--device',default='0');p.add_argument('--batch',type=int,default=CFG['batch']);p.add_argument('--epochs',type=int,default=CFG['epochs']);p.add_argument('--minutes',type=float,default=120);p.add_argument('--models',nargs='+',choices=['E0','E1','E2','E3'],default=['E0','E1','E2','E3']);p.add_argument('--ack-historical',action='store_true');p.add_argument('--smoke-report',default=str(ROOT/'smoke/PASS.json'))
 for n in ('DB_yolov8s','DB_yolo26s','DB_yolo26m'):p.add_argument('--'+n)
 a=p.parse_args();require(a.epochs>0 and a.batch>0 and a.minutes>0,'invalid budget/epochs');require(a.models[0]=='E0' and len(a.models)==len(set(a.models)),'E0 must be first, no repeats');{'preflight':preflight,'develop':development,'freeze':freeze,'final':final}[a.mode](a)
