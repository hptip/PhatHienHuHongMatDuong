"""Package final (or development HOLD) reports, weights and exact source code; no raw images."""
import argparse,zipfile
from common import *
p=argparse.ArgumentParser();p.add_argument('--work',default=str(ROOT/'work'));p.add_argument('--prepared',default=str(ROOT/'prepared'));p.add_argument('--out',default=str(ROOT/'RDD_EXTENDED_RESULTS.zip'));a=p.parse_args();work=Path(a.work);prep=Path(a.prepared);out=Path(a.out);require(work.exists(),'work missing');files=[]
for pth in work.rglob('*'):
 if not pth.is_file() or 'datasets' in pth.relative_to(work).parts or pth.suffix in ('.cache',):continue
 if pth.suffix=='.pt' and pth.name not in ('best.pt','last.pt'):continue
 if pth.suffix.lower() in ('.json','.csv','.yaml','.png','.jpg','.txt','.pt','.log'):files.append((pth,'work/'+pth.relative_to(work).as_posix()))
for name in ('prepare_audit.json','readiness.json'):
 f=prep/name
 if f.exists():files.append((f,'prepared/'+name))
for f in (ROOT/'code').glob('*.py'):files.append((f,'code/'+f.name))
files += [(ROOT/'protocol.json','protocol.json'),(ROOT/'plan/audit.json','plan/audit.json')]
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for f,name in files:z.write(f,name)
 z.writestr('MANIFEST_SHA256.json',json.dumps({name:sha(f) for f,name in files},indent=2))
with zipfile.ZipFile(out) as z:require(z.testzip() is None,'ZIP integrity error')
print(out,len(files),'files',out.stat().st_size,'bytes')
