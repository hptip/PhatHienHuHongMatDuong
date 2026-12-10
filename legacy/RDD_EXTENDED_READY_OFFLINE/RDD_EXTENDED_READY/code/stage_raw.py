"""Stage your own images, never auto-approve them as negatives."""
import argparse,csv,shutil
from PIL import Image
from common import *
p=argparse.ArgumentParser();p.add_argument('--images',required=True);p.add_argument('--source',required=True);p.add_argument('--license',required=True);p.add_argument('--group',required=True);p.add_argument('--role',choices=['train','selection','calibration','test'],required=True);a=p.parse_args();root=ROOT/'inputs';csvpath=root/'extra.csv';existing=list(csv.DictReader(csvpath.open(encoding='utf-8-sig')));fields=['image','label','source','license','group','role','approved'];seen={Path(r['image']).stem for r in existing};(root/'extra_images').mkdir(exist_ok=True);(root/'extra_labels').mkdir(exist_ok=True);n=0
for f in sorted(Path(a.images).rglob('*')):
 if f.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp','.webp'):continue
 h=sha(f)
 if h in seen:continue
 with Image.open(f) as im:im.verify()
 d=root/'extra_images'/(h+f.suffix.lower());l=root/'extra_labels'/(h+'.txt');shutil.copy2(f,d);l.write_text('');existing.append(dict(image=str(d.relative_to(ROOT)),label=str(l.relative_to(ROOT)),source=a.source,license=a.license,group=a.group,role=a.role,approved='NO'));seen.add(h);n+=1
with csvpath.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(existing)
print('Staged',n,'UNAPPROVED images; annotate all targets and confusers in review_gui.py extra')
