"""Prepare RDD2022 locked split + PaveTrack YOLO using an explicit, audited mapping.

No downloads, no model inference, no mutation of source data. Requires Pillow/numpy.
This is a new helper, synthetic-tested only. PaveTrack archive layout must be inspected
and config filled with actual paths and class order before use.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
from PIL import Image

SPLITS = ("train", "val", "test")
PRIORITY = {"train": 0, "val": 1, "test": 2}
RDD_MAP = {0: 0, 1: 0, 2: 1, 3: 2}
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# DCT-based perceptual hash, same algorithm used on both sources here.
BASIS = np.cos(np.pi * np.arange(8)[:, None] * (np.arange(32)[None, :] + 0.5) / 32)
BASIS[0] /= np.sqrt(2)

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()

def inspect_image(path):
    with Image.open(path) as im:
        w, h = im.size
        gray = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    dct = BASIS @ gray @ BASIS.T
    bits = (dct > np.median(dct)).ravel()
    phash = sum(int(v) << i for i, v in enumerate(bits))
    return w, h, phash, sha256_file(path)

def validate_box(values):
    if len(values) != 4 or not all(math.isfinite(x) for x in values):
        raise ValueError("Bad normalized box")
    x,y,w,h = values
    if w<=0 or h<=0 or min(x-w/2,y-h/2)<-1e-5 or max(x+w/2,y+h/2)>1+1e-5:
        raise ValueError(f"Box outside image: {values}")
    # Correct only sub-pixel rounding near a boundary.
    x1,y1,x2,y2=max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)
    return [(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1]

def read_yolo(path, source_names, mapping):
    if not path.is_file():
        raise FileNotFoundError(f"Missing label (not assumed negative): {path}")
    mapped, original = [], []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts=line.split()
        if len(parts)!=5:
            raise ValueError(f"Not a YOLO detect row: {path}: {line}")
        c=int(parts[0])
        if not 0<=c<len(source_names):raise ValueError(f"Unknown class {c}: {path}")
        box=validate_box([float(x) for x in parts[1:]])
        name=source_names[c]
        original.append([name,*box])
        dest=mapping[name]
        if dest is not None:mapped.append([dest,*box])
    return mapped, original

def load_rdd(v2, override_root=None):
    # Locked manifest is the source of labels/split. Never use the original
    # DetectionBench train/valid/test as the new RDD split.
    with zipfile.ZipFile(v2) as z:
        data=json.loads(z.read("reproducibility/rdd_locked.json"))
    for row in data:
        split="val" if row["split"] in ("valid","val") else row["split"]
        if split not in SPLITS:raise ValueError(f"Unexpected split: {split}")
        paths=[Path(row["path"]),Path(row.get("yolo_path",row["path"]))]
        if override_root:
            # Rebase path relative to old project root, not just basename.
            for path in paths.copy():
                if "RoadDamageDetection" in path.parts:
                    ix=path.parts.index("RoadDamageDetection")
                    paths.insert(0,override_root.joinpath(*path.parts[ix+1:]))
        path=next((x for x in paths if x.is_file()),None)
        if path is None:raise FileNotFoundError(f"RDD missing: {paths}")
        w,h,ph,sha=inspect_image(path)
        if (w,h)!=(row["width"],row["height"]) or sha!=row["sha256"]:
            raise ValueError(f"RDD locked identity mismatch: {path}")
        boxes=[]
        for c,x1,y1,x2,y2 in row["boxes"]:
            if c not in RDD_MAP:raise ValueError(f"Unexpected RDD class {c}")
            box=validate_box([(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1)/w,(y2-y1)/h])
            boxes.append([RDD_MAP[c],*box])
        yield dict(source="RDD2022_locked",split=split,path=str(path.absolute()),sha256=sha,phash=ph,
                   width=w,height=h,labels=boxes,original_labels=None,
                   label_coverage="three_target_classes_only")

def load_pave(cfg):
    source_names=cfg["pavetrack_names"]
    mapping=cfg["pavetrack_map"]
    if len(source_names)!=len(set(source_names)) or set(source_names)!=set(mapping):
        raise ValueError("Explicit mapping required for every unique PaveTrack source name")
    for split in SPLITS:
        item=cfg["pavetrack_splits"][split]
        imroot=Path(item["images"]).expanduser().resolve()
        lbroot=Path(item["labels"]).expanduser().resolve()
        if not imroot.is_dir() or not lbroot.is_dir():raise FileNotFoundError(f"{split}: {imroot} / {lbroot}")
        paths=sorted(x for x in imroot.rglob("*") if x.is_file() and x.suffix.lower() in EXT)
        if not paths:raise ValueError(f"No PaveTrack images for {split}")
        label_paths=set()
        for path in paths:
            label=lbroot/path.relative_to(imroot).with_suffix(".txt")
            if label in label_paths:raise ValueError(f"Ambiguous same-stem images: {label}")
            label_paths.add(label)
            mapped,orig=read_yolo(label,source_names,mapping)
            w,h,ph,sha=inspect_image(path)
            yield dict(source="PaveTrack_China",split=split,path=str(path.absolute()),sha256=sha,phash=ph,
                       width=w,height=h,labels=mapped,original_labels=orig,label_coverage="source_annotation")

def protect_splits(rows, radius=4):
    """Union exact/near duplicates; keep test > val > train, no split reassignment.
    pHash <=4 is a conservative heuristic, not proof of independent capture groups.
    """
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[b]=a
    buckets=defaultdict(list);exact={}
    # radius+1 disjoint blocks => any pair within radius shares >=1 block.
    # 64 bits split into 5 blocks for radius 4.
    parts=radius+1
    cuts=[(i*64)//parts for i in range(parts+1)]
    for i,row in enumerate(rows):
        if row["sha256"] in exact:union(i,exact[row["sha256"]])
        else:exact[row["sha256"]]=i
        ph=row["phash"]
        keys=[(k,(ph>>cuts[k])&((1<<(cuts[k+1]-cuts[k]))-1)) for k in range(parts)]
        candidates={j for key in keys for j in buckets[key]}
        for j in candidates:
            if find(i)!=find(j) and (ph^rows[j]["phash"]).bit_count()<=radius:union(i,j)
        for key in keys:buckets[key].append(i)
    best={}
    for i,r in enumerate(rows):
        g=find(i)
        best[g]=max(best.get(g,-1),PRIORITY[r["split"]])
    keep,drop=[],[]
    for i,r in enumerate(rows):
        g=find(i)
        r["duplicate_group"]=g
        if PRIORITY[r["split"]]==best[g]:keep.append(r)
        else:drop.append({**r,"reason":"duplicate_group_in_protected_split"})
    # Exact duplicates in same retained split: keep first only if labels agree.
    # If different source labeling, report conflict and stop rather than choose silently.
    seen={};unique=[]
    for r in keep:
        k=r["sha256"]
        if k in seen:
            old=seen[k]
            def key(x):return sorted(tuple(round(float(v),5) for v in box) for box in x["labels"])
            if key(r)!=key(old):
                raise ValueError(f"Exact duplicate has conflicting labels: {r['path']} / {old['path']}")
            drop.append({**r,"reason":"same_split_exact_duplicate"})
        else:
            seen[k]=r;unique.append(r)
    return unique,drop

def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")

def prepare(v2,cfg,out,override_root=None,accept_partial=False):
    names=cfg["names"]
    if names[:3]!=["crack","alligator crack","pothole"]:
        raise ValueError("First 3 target classes must be crack, alligator crack, pothole")
    if len(names) not in (3,9,10) or len(names)!=len(set(names)):
        raise ValueError("Use audited 3/9/10-class mapping")
    if any(v is not None and (type(v) is not int or not 0<=v<len(names)) for v in cfg["pavetrack_map"].values()):
        raise ValueError("Invalid destination class")
    if len(names)>3 and not accept_partial:
        raise ValueError("RDD locked labels lack auxiliary classes. Acknowledge --accept-partial-labels or use 3 classes.")
    if out.exists():raise FileExistsError(f"Never overwrite dataset: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    print("Reading and hashing original images. CPU/I/O cost; avoid paid GPU if possible.",flush=True)
    rows=[]
    for i,r in enumerate(load_rdd(v2,override_root),1):
        rows.append(r)
        if i%2000==0:print("RDD scanned",i,flush=True)
    for i,r in enumerate(load_pave(cfg),1):
        rows.append(r)
        if i%2000==0:print("PaveTrack scanned",i,flush=True)
    keep,drop=protect_splits(rows)
    count=Counter((r["source"],r["split"]) for r in keep)
    for source in ("RDD2022_locked","PaveTrack_China"):
        for split in SPLITS:
            if not count[source,split]:raise ValueError(f"Empty after dedup: {source} {split}")
    tmp=Path(tempfile.mkdtemp(prefix=out.name+".partial-",dir=out.parent))
    try:
        for split in SPLITS:
            (tmp/"images"/split).mkdir(parents=True)
            (tmp/"labels"/split).mkdir(parents=True)
        (tmp/"meta").mkdir()
        class_counts=Counter()
        with (tmp/"meta/manifest.jsonl").open("w",encoding="utf-8") as mf:
            for r in keep:
                src=Path(r["path"])
                prefix="rdd" if r["source"].startswith("RDD") else "pave"
                name=prefix+"_"+r["sha256"]+src.suffix.lower()
                im=tmp/"images"/r["split"]/name
                lb=tmp/"labels"/r["split"]/Path(name).with_suffix(".txt")
                try:os.link(src,im)
                except OSError:im.symlink_to(src)
                lb.write_text("".join(str(int(c))+" "+" ".join(f"{v:.8f}" for v in b)+"\n" for c,*b in r["labels"]),encoding="utf-8")
                class_counts.update((r["split"],int(b[0])) for b in r["labels"])
                r["prepared_image"]=str(im.relative_to(tmp));r["prepared_label"]=str(lb.relative_to(tmp))
                mf.write(json.dumps(r,ensure_ascii=False)+"\n")
        with (tmp/"meta/dropped.jsonl").open("w",encoding="utf-8") as f:
            for r in drop:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        # JSON is a YAML subset, avoiding a separate writer dependency.
        write_json(tmp/"data.yaml",{"path":str(out.resolve()),"train":"images/train","val":"images/val","test":"images/test","names":names})
        write_json(tmp/"meta/source_mapping.json",cfg)
        summary={"status":"PREPARED_NOT_TRAINED","candidates":len(rows),"kept":len(keep),"dropped":len(drop),
                 "by_source_split":{f"{s}/{sp}":n for (s,sp),n in sorted(count.items())},
                 "class_counts":{f"{sp}/{names[c]}":n for (sp,c),n in sorted(class_counts.items())},
                 "missing_auxiliary_labels_RDD":len(names)>3,
                 "warning":"Exact/pHash split protection does not prove capture-group independence or correct annotation semantics. Audit route groups and label definitions before training. RDD raw XML not imported by this helper."}
        write_json(tmp/"meta/summary.json",summary)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2",required=True,type=Path)
    p.add_argument("--config",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--rdd-root",type=Path,help="Rebase old absolute path to project root")
    p.add_argument("--accept-partial-labels",action="store_true")
    a=p.parse_args()
    prepare(a.v2,json.loads(a.config.read_text(encoding="utf-8")),a.out.resolve(),a.rdd_root,a.accept_partial_labels)
if __name__=="__main__":main()
