"""Resumable TRAIN-only mining. Requires Ultralytics and verified restored dataset."""
import argparse, hashlib, json, sqlite3
from pathlib import Path
from core import score, weights

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"vault/RoadDamageDetection/HNM")
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--suspects",type=Path,required=True,help="Reviewed JSON list of suspect image SHA256 IDs; explicit empty list allowed")
    a=p.parse_args()
    from ultralytics import YOLO, __version__
    import torch
    root=a.root
    manifest=root/"dataset/combined_metadata/meta/manifest.jsonl"
    rows=[r for r in map(json.loads,manifest.read_text().splitlines()) if r["split"]=="train"]
    assert len(rows)==61368
    ids={r["sha256"] for r in rows}
    assert len(ids)==len(rows)
    suspects=set(json.loads(a.suspects.read_text()))
    assert suspects<=ids
    model=YOLO(str(a.weights))
    names=[model.names[i] for i in range(len(model.names))]
    assert names==["D00","D10","D20","D40"],names
    mapping=[0,0,1,2]
    args=dict(imgsz=640,conf=.25,iou=.7,max_det=300,device=0,half=True,verbose=False)
    key=json.dumps(dict(manifest=digest(manifest),weights=digest(a.weights),suspects=digest(a.suspects),
        core=digest(Path(__file__).with_name("core.py")),script=digest(Path(__file__)),
        mapping=mapping,args=args,ultralytics=__version__,torch=torch.__version__,batch=a.batch),sort_keys=True)
    out=root/"mining"
    out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(out/"predictions.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, raw TEXT NOT NULL, score REAL NOT NULL, count INTEGER NOT NULL, reasons TEXT NOT NULL)")
    old=db.execute("SELECT value FROM config WHERE id=1").fetchone()
    if old and old[0]!=key: raise RuntimeError("Cache configuration mismatch; archive cache before changing settings")
    db.execute("INSERT OR IGNORE INTO config VALUES(1,?)",(key,))
    db.commit()
    done={x[0] for x in db.execute("SELECT id FROM predictions")}
    assert done<=ids
    pending=[r for r in rows if r["sha256"] not in done]
    print("Cached",len(done),"Pending",len(pending),flush=True)
    for i in range(0,len(pending),a.batch):
        batch=pending[i:i+a.batch]
        paths=[str(Path("/tmp/hnm_combined")/r["prepared_image"]) for r in batch]
        assert all(Path(x).is_file() for x in paths)
        results=model.predict(paths,**args)
        assert len(results)==len(batch)
        with db:
            for r,path,res in zip(batch,paths,results):
                assert Path(res.path).resolve()==Path(path).resolve()
                raw=[]
                for c,p,b in zip(res.boxes.cls.cpu().tolist(),res.boxes.conf.cpu().tolist(),res.boxes.xyxyn.cpu().tolist()):
                    raw.append((int(c),float(p),[max(0.,min(1.,float(x))) for x in b]))
                pred=[(mapping[c],p,b) for c,p,b in raw]
                s,n,why=score(pred,r["labels"],r["sha256"] in suspects)
                db.execute("INSERT INTO predictions VALUES(?,?,?,?,?)",(r["sha256"],json.dumps(raw),s,n,json.dumps(why)))
        if i//a.batch%50==0: print("Committed",len(done)+min(i+a.batch,len(pending)),flush=True)
    scores={k:(s,n,json.loads(why)) for k,s,n,why in db.execute("SELECT id,score,count,reasons FROM predictions")}
    assert set(scores)==ids
    records=[dict(id=r["sha256"],source=r["source"],score=scores[r["sha256"]][0],fp_count=scores[r["sha256"]][1],reasons=scores[r["sha256"]][2]) for r in rows]
    w=weights(records)
    tmp=out/"weights.jsonl.tmp"
    with tmp.open("w") as f:
        for r in records: f.write(json.dumps(dict(r,weight=w[r["id"]]))+"\n")
    tmp.replace(out/"weights.jsonl")
    (out/"mining_config.json").write_text(key)
    print("PASS: mining complete",len(records),flush=True)
    db.close()
if __name__=="__main__": main()
