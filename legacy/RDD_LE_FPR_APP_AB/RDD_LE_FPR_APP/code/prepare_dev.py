"""Only copy validation members. Never open test/external predictions."""
import argparse, json, zipfile, hashlib, shutil
from pathlib import Path
from integrity import filehash,identity
from core import dump

def prepare(v2,cache,out,protocol):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    p=json.loads(Path(protocol).read_text()); assert p['mode']=='DEVELOPMENT_ONLY'
    with zipfile.ZipFile(v2) as z:
        lock=json.loads(z.read('reproducibility/final_lock.json'))
        # Original manifest mixes splits; retain only validation records, never inspect metrics or labels of other splits.
        records=[r for r in json.loads(z.read('reproducibility/rdd_locked.json')) if r['split'] in ('valid','val')]
    dump(out/'records.json',records);dump(out/'lock.json',{'weights':{m:lock['weights'][m] for m in p['models']}})
    audit=[]; manifest={}
    with zipfile.ZipFile(cache) as z:
        idx=json.loads(z.read('index.json'));assert idx['v2_sha256']==filehash(v2)
        for m in p['models']:
            meta=idx['files'][m+'_valid']; expected='predictions/'+m+'_valid.jsonl'
            assert meta['member']==expected and meta['domain']=='valid' and not meta['features'] and meta['model']==m
            assert meta['identity']==identity(lock,m,records)
            dest=out/(m+'_valid.jsonl');h=hashlib.sha256()
            with z.open(expected) as f,dest.open('wb') as g:
                for b in iter(lambda:f.read(1048576),b''):g.write(b);h.update(b)
            assert h.hexdigest()==meta['sha256']
            manifest[m]={**meta,'member':dest.name};audit.append({'read':expected,'sha256':h.hexdigest()})
    dump(out/'manifest.json',manifest);dump(out/'access_log.json',audit);shutil.copyfile(protocol,out/'protocol.json')
    print('DEV ONLY',len(records),'images',len(audit),'prediction files',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--v2',required=True);a.add_argument('--cache',required=True);a.add_argument('--out',required=True);a.add_argument('--protocol',default=str(Path(__file__).with_name('protocol.json')));x=a.parse_args();prepare(x.v2,x.cache,x.out,x.protocol)
