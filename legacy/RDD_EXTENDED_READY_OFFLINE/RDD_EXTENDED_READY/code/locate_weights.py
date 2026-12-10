import argparse,shlex
from common import *
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',default=str(ROOT/'weights.env'));a=p.parse_args();root=Path(a.root);wanted={v:k for k,v in read(ROOT/'plan/weights.json').items() if k in ('DB_yolov8s','DB_yolo26s','DB_yolo26m')};found={}
# Narrow to actual checkpoint names first; full scan if needed, no downloads.
files=list(root.rglob('*.pt'));files.sort(key=lambda p:('detectionbench' not in str(p).lower(),p.stat().st_size))
for f in files:
 if len(found)==len(wanted):break
 if not f.is_file():continue
 h=sha(f)
 if h in wanted:found[wanted[h]]=str(f.resolve())
Path(a.out).write_text(''.join(f'{k}={shlex.quote(v)}\n' for k,v in sorted(found.items())));print(found);require(len(found)==len(wanted),'Missing baseline(s), do not substitute unverified weights')
