"""Fail-closed HNM preparation orchestrator. Training is intentionally gated."""
import argparse, subprocess, sys, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"vault/RoadDamageDetection/HNM")
    p.add_argument("--stage",choices=["audit","prepare"],default="audit")
    p.add_argument("--weights",type=Path)
    p.add_argument("--suspects",type=Path)
    p.add_argument("--review",type=Path)
    a=p.parse_args()
    here=Path(__file__).resolve().parent
    def run(script,*args):
        subprocess.run([sys.executable,str(script),*map(str,args)],check=True)
    run(here/"selftest.py")
    run(here/"audit_dataset.py","--root",a.root)
    if a.stage=="audit": return
    report=json.loads((a.root/"reports/dataset_lock_audit.json").read_text())
    if not all((a.weights,a.suspects,a.review)):
        p.error("prepare requires weights, suspects and explicit audit review")
    review=json.loads(a.review.read_text())
    if review.get("manifest_sha256")!=report["manifest_sha256"] or review.get("approved_for_mining") is not True:
        raise RuntimeError("Audit review missing or stale")
    run(a.root/"scripts/restore_dataset.py")
    run(here/"mine.py","--root",a.root,"--weights",a.weights,"--suspects",a.suspects)
    run(here/"schedules.py","--root",a.root)
    print("Preparation complete. Training integration not yet accepted; stopping.")
if __name__=="__main__": main()
