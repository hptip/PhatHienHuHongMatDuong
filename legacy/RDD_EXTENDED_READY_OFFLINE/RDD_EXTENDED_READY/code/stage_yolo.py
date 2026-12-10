"""Import candidate YOLO boxes from a single verified capture group; every row starts unapproved."""
import argparse,csv,shutil
import yaml
from PIL import Image
from common import *
from prepare import yolo_boxes
p=argparse.ArgumentParser();p.add_argument('--images',required=True);p.add_argument('--labels',required=True);p.add_argument('--data-yaml',required=True);p.add_argument('--map',required=True,help='JSON mapping original integer id to 0..8 or null (ambiguous)');p.add_argument('--source',required=True);p.add_argument('--license',required=True);p.add_argument('--group',required=True);p.add_argument('--role',required=True,choices=['train','selection','calibration','test']);a=p.parse_args();names=yaml.safe_load(Path(a.data_yaml).read_text())['names'];print('Source class names:',names);
if a.map=='auto':
 alias={'d00':0,'longitudinal crack':0,'d10':1,'transverse crack':1,'d20':2,'alligator crack':2,'d40':3,'pothole':3,'potholes':3,'manhole cover':4,'longitudinal patch':5,'transverse patch':6,'puddle':7,'water':7,'flaque-d-eau':7,'surface gathered water':7,'water-filled pothole':8,'wet pothole':8}
 mapping={int(i):alias.get(str(n).lower().strip().replace('_',' ')) for i,n in (names.items() if isinstance(names,dict) else enumerate(names))}
else:mapping={int(k):v for k,v in json.loads(a.map).items()}
print('Provisional mapping; ALL rows require review:',mapping); require(set(mapping)==set(range(len(names))),'Explicit map must include every source class (null for unknown)');require(all(v is None or (type(v)==int and 0<=v<=8) for v in mapping.values()),'invalid class map');root=ROOT/'inputs';csvpath=root/'extra.csv';fields=['image','label','source','license','group','role','approved'];existing=list(csv.DictReader(csvpath.open(encoding='utf-8-sig')));seen={r['image'] for r in existing};imdir=root/'extra_images';ldir=root/'extra_labels';imdir.mkdir(exist_ok=True);ldir.mkdir(exist_ok=True);n=0;missing=0
for f in sorted(Path(a.images).rglob('*')):
 if f.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp','.webp'):continue
 lab=Path(a.labels)/f.relative_to(a.images).with_suffix('.txt')
 if not lab.exists():missing+=1;continue # missing label cannot be treated as negative
 h=sha(f);dest=imdir/(h+f.suffix.lower());out=ldir/(h+'.txt');rel=str(dest.relative_to(ROOT));
 if rel in seen:continue
 with Image.open(f) as im:w,hh=im.size;im.verify()
 boxes=yolo_boxes(lab,w,hh,len(names)-1);converted=[]
 for c,x,y,X,Y in boxes:
  require(c in mapping,'unknown input class');t=mapping[c]
  if t is not None:converted.append(f'{t} {(x+X)/(2*w):.9f} {(y+Y)/(2*hh):.9f} {(X-x)/w:.9f} {(Y-y)/hh:.9f}')
 shutil.copy2(f,dest);out.write_text('\n'.join(converted)+'\n');existing.append(dict(image=rel,label=str(out.relative_to(ROOT)),source=a.source,license=a.license,group=a.group,role=a.role,approved='NO'));seen.add(rel);n+=1
with csvpath.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(existing)
print('STAGED',n,'unapproved; missing labels skipped',missing,'; review all targets and distinguish puddle from wet pothole before approval')
