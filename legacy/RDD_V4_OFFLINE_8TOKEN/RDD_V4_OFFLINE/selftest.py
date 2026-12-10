import tempfile,zipfile,json,hashlib,subprocess,sys
from pathlib import Path
import numpy as np
from offline import *
from export_cache import identity,validate_row,manifests

def r(i,region='',features=False):
    p=np.array([[10,10,30,60,.9,0],[11,10,31,60,.8,0],[55,10,65,50,.7,0],[10,70,40,90,.6,1],[60,60,90,90,.5,2],[1,1,5,5,.1,3]])
    g=np.array([[0,10,10,30,60],[1,10,70,40,90],[2,60,60,90,90],[3,1,1,5,5],[5,54,9,66,51]])
    return {'p':p,'g':g,'id':hashlib.sha256(str(i).encode()).hexdigest(),'w':100,'h':100,'phash':int(hashlib.sha256(str(i).encode()).hexdigest()[:16],16),'region':region,**({'features':np.zeros((6,78)).tolist()} if features else {})}

def main():
    x=r(0); p=x['p']; g=x['g']; a=matching(p,g); assert a.tolist()==[0,-1,-1,1,2,3]; m=metrics([x],(.5,.55),True); assert m['0.5']['tp']==2 and m['0.5']['fp']==2; assert m['0.55']['tp']==3; t=taxonomy([x],.1); assert t['errors']['D00']['duplicate']==1 and t['errors']['D00']['background_or_unlabeled']==1 and t['confuser']['5']['D00_unmatched_ioa50']==1
    assert feature_rows(x).shape==(6,16); assert feature_rows({**x,'p':np.empty((0,6))}).shape==(0,16); assert feature_rows(r(0,features=True),True).shape==(6,84)
    y=transform([x],{'0':[.1,0,0,0]},1.)[0]; assert np.allclose(y['p'][0,:4],[12,10,32,60]) and np.allclose(x['p'][0,:4],[10,10,30,60]); assert np.allclose(transform([x],offsets=[0]*4)[0]['p'],p)
    empty={**x,'p':np.empty((0,6))}; assert metrics([empty],(.5,.55),True)['map50']==0; assert point(np.array([True,False]),np.array([.5,.5]),1,1,1)['fp']==1
    x2={**r(1),'phash':x['phash']^1}; assert grouping([x,x2])[0]==grouping([x,x2])[1]
    rows=[r(i) for i in range(200)]; f,s,c=split_rdd(rows); assert len(f)+len(s)+len(c)==200 and not ({x['id'] for x in f}&{x['id'] for x in s}); assert train_rank(f)[0] is not None
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); res=run_lane(f,s,c,[r(i) for i in range(200,240)],'A0','RDD',out); assert (out/'RDD/A0/results.json').exists(); from postprocess import Postprocessor; post=Postprocessor(out/'RDD/A0/inference_config.json'); assert post(p,100,100).shape[1]==6
        sv=[r(1000+i,reg,True) for i,reg in enumerate(['Chaoyang']*50+['Fengtai']*50+['Haidian']*40+['Dongcheng']*40+['Xicheng']*40)]; a,b,c,d=split_svrdd(sv); assert [len(x) for x in (a,b,c,d)]==[100,40,40,40]; assert train_rank(a,True,True)[0] is not None; run_lane(a,b,c,d,'A0','SVRDD',out)
        # Export fixture uses actual file schema and verifies identity, content and row counts.
        root=out/'root'; ca=root/'research2026/V31_FPR_results/cache'; ca.mkdir(parents=True); v2=out/'v2.zip'; rr=[]
        for i,sp in enumerate(['train','valid','test','external','external']):
            xx=r(3000+i); rr.append({'sha256':xx['id'],'boxes':xx['g'].tolist(),'split':sp,'width':100,'height':100,'path':'/SVRDD_YOLO/Xicheng/a.jpg','phash':xx['phash']})
        lock={'weights':{'A0':'a'*64,'DB_yolo26s':'b'*64}}
        with zipfile.ZipFile(v2,'w') as z:
            for n,data in [('reproducibility/final_lock.json',lock),('reproducibility/rdd_locked.json',rr[:3]),('manifests/SVRDD_locked.json',rr[3:4]),('manifests/WaterFilled_locked.json',rr[4:])]:z.writestr(n,json.dumps(data))
        for sp,i in [('valid',1),('test',2),('SVRDD',3),('WaterFilled',4)]:
            rec=rr[i]; xx=r(3000+i,features=True); row={'id':rec['sha256'],'gt':rec['boxes'],'pred':xx['p'].tolist(),'features':xx['features']}; fn=ca/f'A0_{sp}.jsonl'; fn.write_text(json.dumps(row)+'\n');fn.with_suffix('.identity.json').write_text(json.dumps(identity(lock,'A0',[rec])))
        dst=out/'cache.zip'; subprocess.run([sys.executable,str(Path(__file__).with_name('export_cache.py')),'--v2',str(v2),'--root',str(root),'--out',str(dst),'--only-core'],check=True)
        with zipfile.ZipFile(dst) as z:
            idx=json.loads(z.read('index.json')); assert len(idx['files'])==4; assert z.testzip() is None; assert len(load_rows(z,idx['files']['A0_SVRDD'],rr[3:4],lock))==1
    print('PASS: synthetic end-to-end export, load, RDD+SVRDD fitting, selection, metrics, taxonomy, grouping, deployment. No actual cache or GPU tested.')
if __name__=='__main__':main()
