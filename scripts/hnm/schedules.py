"""Generate deterministic per-epoch sampling schedules and audit exposure.
No GPU or image copies. Both arms use replacement and identical source quotas.
"""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from core import epoch_indices

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"vault/RoadDamageDetection/HNM")
    p.add_argument("--epochs",type=int,default=10)
    a=p.parse_args()
    manifest=a.root/"dataset/combined_metadata/meta/manifest.jsonl"
    rows=[r for r in map(json.loads,manifest.read_text().splitlines()) if r["split"]=="train"]
    wf=a.root/"mining/weights.jsonl"
    records=list(map(json.loads,wf.read_text().splitlines()))
    w={r["id"]:r["weight"] for r in records}
    assert len(rows)==len(records)==len(w)==61368
    assert set(w)=={r["sha256"] for r in rows}
    sources=[r["source"] for r in rows]
    out=a.root/"mining/schedules"
    out.mkdir(parents=True,exist_ok=True)
    stats={}
    for epoch in range(a.epochs):
        for arm in ("M1","M2"):
            idx=epoch_indices(sources,[w[r["sha256"]] for r in rows],42,epoch,arm=="M2")
            assert Counter(sources[i] for i in idx)==Counter(sources)
            key=f"{arm}_{epoch:03d}"
            ids=[rows[i]["sha256"] for i in idx]
            tmp=out/(key+".tmp")
            tmp.write_text("\n".join(ids)+"\n")
            tmp.replace(out/(key+".txt"))
            stats[key]=dict(draws=len(idx),unique=len(set(idx)),positive=sum(bool(rows[i]["labels"]) for i in idx),classes=dict(Counter(int(b[0]) for i in idx for b in rows[i]["labels"])),sources=dict(Counter(sources[i] for i in idx)),sha256=hashlib.sha256((out/(key+".txt")).read_bytes()).hexdigest())
    (out/"stats.json").write_text(json.dumps(stats,indent=2))
    print("PASS: schedules generated; review class and positive exposure before training")
if __name__=="__main__": main()
