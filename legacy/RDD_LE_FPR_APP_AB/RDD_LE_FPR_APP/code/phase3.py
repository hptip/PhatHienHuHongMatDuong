from final_common import *
import sys,shutil
from scipy.special import logit
DEV=Path(sys.argv[1]); PRIOR=Path(sys.argv[2]);records=json.loads((DEV/'records.json').read_text());assert all(r['split'] in ('valid','val') for r in records);lock=json.loads((DEV/'lock.json').read_text());manifest=json.loads((DEV/'manifest.json').read_text());fit,sel,cal=o.split_rdd(old.load(DEV,'A0',records,lock,manifest['A0']));F=p.pack(fit);S=p.pack(sel);C=p.pack(cal);bs=v.summ(S,S['s'],True);bc=v.summ(C,C['s'],True)
raw_comps={}
for m in PRO['models'][1:]:
 z=json.loads((PRIOR/m/'summary.json').read_text());assert z['input_sha256']==manifest[m]['sha256'];raw_comps[m]={'selection':z['selection_raw'],'calibration':z['calibration_raw']}
res={'raw_A0':{'selection':bs,'calibration':bc},'raw_comparators':raw_comps,'candidates':{},'status':'HOLD'}
for kind,folder,modelname in [('V46','A0_hard_quality','models.joblib'),('V45','A0','model.joblib')]:
 z=json.loads((PRIOR/folder/'summary.json').read_text());e=z['selected'];md=joblib.load(PRIOR/folder/modelname);ss,sc=transform(sel,md,e,kind);cc,cs=transform(cal,md,e,kind);ms=v.summ(ss,sc,True);mc=v.summ(cc,cs,True);assert ms['0.55']['fp']==e['metrics']['0.55']['fp'];passed=check(bs,ms) and check(bc,mc) and all(ms['0.55']['fp']<x['selection']['0.55']['fp'] and mc['0.55']['fp']<x['calibration']['0.55']['fp'] for x in raw_comps.values());res['candidates'][kind]={'selection':ms,'calibration':mc,'gain_selection':v.gain(bs,ms),'gain_calibration':v.gain(bc,mc),'passed':passed,'config':e};print(kind,v.gain(bs,ms),v.gain(bc,mc),passed,flush=True);o.dump(OUT/'validation.json',res)
 if not passed:continue
 b=e.get('box',.5);bsbox=v.summ(ss,ss['s'],True); bcbox=v.summ(cc,cc['s'],True)
 if kind=='V46':rm=h.models(F);ef=h.evidence(F,rm)[e['source']];es=h.evidence(S,rm)[e['source']];ec=h.evidence(C,rm)[e['source']]
 else:rm=v.fit_rank(F);ef=v.ev(F,rm);es=v.ev(S,rm);ec=v.ev(C,rm)
 a=e.get('strength',e.get('rank'));fs=v.score(F,ef,a);rh=p.hits(F,F['s']);rp=o.point(rh,F['s'],F['n'],F['gt'].sum(),.55);hits=p.hits(F,fs);off=[]
 for k in range(4):
  n=int((rh&(F['c']==k)&(F['s']>=rp['threshold'])).sum());q=p.cp(F,fs,hits,k,n/F['gt'][k]) if n else None;off.append(float(np.clip(logit(rp['threshold'])-logit(q['threshold']),-2,2)) if q else 0.)
 rs=v.summ(S,v.score(S,es,a,off),True);rc=v.summ(C,v.score(C,ec,a,off),True)
 res['ablation']={'raw':{'selection':bs,'calibration':bc},'box_only':{'selection':bsbox,'calibration':bcbox},'rank_only':{'selection':rs,'calibration':rc},'combined':{'selection':ms,'calibration':mc},'rank_only_config':{'strength':a,'offsets':off}};o.dump(OUT/'validation.json',res);print('ABLATION',[(k,x['selection']['0.55']['fp'],x['calibration']['0.55']['fp']) for k,x in res['ablation'].items() if 'selection' in x],flush=True)
 if not ms['0.55']['fp']<min(bsbox['0.55']['fp'],rs['0.55']['fp']):print('ablation gate failed',flush=True);continue
 frozen=ROOT/'frozen';frozen.mkdir(exist_ok=True);shutil.copy2(PRIOR/folder/modelname,frozen/'model.joblib');th={m:float(x['calibration']['0.55']['threshold']) for m,x in raw_comps.items()};th['A0']=bc['0.55']['threshold'];th['CA-FPR']=mc['0.55']['threshold'];config={'kind':kind,'box':b,'strength':a,'source':e.get('source'),'offsets':e['offsets'],'thresholds':th,'weights':{m:lock['weights'][m] for m in PRO['models']},'protocol_sha256':filehash(Path(__file__).with_name('final_protocol.json')),'postprocessor_sha256':filehash(frozen/'model.joblib'),'code_sha256':{f.name:filehash(f) for f in Path(__file__).parent.glob('*.py')},'validation_only':True};o.dump(frozen/'config.json',config);res['status']='FROZEN';res['chosen']=kind;o.dump(OUT/'validation.json',res);print('FROZEN',kind,flush=True);break
