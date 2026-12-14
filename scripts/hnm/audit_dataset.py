"""HNM stage 1: lock prepared manifest and audit observable capture groups.
No GPU, no image reads, no source mutation. Run before mining.
"""
import argparse, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

def audit(manifest):
    raw = manifest.read_bytes()
    rows = [json.loads(x) for x in raw.splitlines() if x.strip()]
    counts = Counter(r["split"] for r in rows)
    assert counts == {"train":61368,"val":13196,"test":13257}, counts
    seen = set()
    groups = defaultdict(set)
    capture = defaultdict(Counter)
    unknown = Counter()
    classes = Counter()
    empty = Counter()
    for r in rows:
        sha = r["sha256"]
        assert sha not in seen, sha
        seen.add(sha)
        groups[r["duplicate_group"]].add(r["split"])
        source, split = r["source"], r["split"]
        if not r["labels"]: empty[source,split] += 1
        for c,*b in r["labels"]:
            assert c in (0,1,2)
            assert len(b)==4 and b[2]>0 and b[3]>0
            classes[source,split,c] += 1
        if source == "PaveTrack_China":
            # Filename-derived prefix/date proxy only, not verified route metadata.
            m = re.match(r"^(.+?)-(\d{4}-\d{2}-\d{2})_", Path(r["path"]).stem)
            if m: capture[m.group(1)+"/"+m.group(2)][split] += 1
            else: unknown[source] += 1
        else: unknown[source] += 1
    assert all(len(v)==1 for v in groups.values())
    mixed = {k:dict(v) for k,v in capture.items() if len(v)>1}
    return dict(status="STRUCTURAL_LOCK_ONLY",manifest_sha256=hashlib.sha256(raw).hexdigest(),
        images=dict(counts),boxes=sum(classes.values()),
        class_counts={"/".join(map(str,k)):v for k,v in classes.items()},
        empty={"/".join(k):v for k,v in empty.items()},
        cross_split_duplicate_groups=0,proxy_capture_groups=len(capture),
        mixed_proxy_groups=mixed,unknown_capture_identity=dict(unknown),
        route_independence_verified=False,
        warning="Filename proxy is not route identity. Review mixed groups and provenance before training.")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"vault/RoadDamageDetection/HNM")
    a=p.parse_args()
    report=audit(a.root/"dataset/combined_metadata/meta/manifest.jsonl")
    out=a.root/"reports/dataset_lock_audit.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(out)
    print(json.dumps({k:v for k,v in report.items() if k!="mixed_proxy_groups"},indent=2))
    print("Mixed proxy groups:",len(report["mixed_proxy_groups"]))
    print("Report:",out)
if __name__=="__main__": main()
