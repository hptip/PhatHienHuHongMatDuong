"""Candidate training entry point. Main training requires explicit smoke acceptance."""
import argparse, hashlib, json, os
from pathlib import Path

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"vault/RoadDamageDetection/HNM")
    p.add_argument("--arm",choices=["M1","M2"],required=True)
    p.add_argument("--init",type=Path,required=True)
    p.add_argument("--approval",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    from ultralytics import YOLO,__version__
    from trainer import HNMTrainer
    root=a.root.resolve()
    approval=json.loads(a.approval.read_text())
    assert approval["smoke_passed"] is True
    assert approval["init_sha256"]==digest(a.init)
    assert approval["ultralytics"]==__version__
    assert approval["manifest_sha256"]==digest(root/"dataset/combined_metadata/meta/manifest.jsonl")
    stats=root/"mining/schedules/stats.json"
    assert approval["schedules_sha256"]==digest(stats)
    for k,v in json.loads(stats.read_text()).items():
        assert digest(stats.parent/(k+".txt"))==v["sha256"]
    os.environ["HNM_ROOT"]=str(root)
    os.environ["HNM_ARM"]=a.arm
    run=root/"runs"/("HNM_"+a.arm)
    if a.resume:
        last=run/"weights/last.pt"
        assert last.is_file()
        YOLO(str(last)).train(trainer=HNMTrainer,resume=True)
    else:
        if run.exists(): raise RuntimeError("Run exists; refuse overwrite")
        model=YOLO(str(a.init))
        assert list(model.names.values())==["crack","alligator crack","pothole"]
        model.train(trainer=HNMTrainer,data="/tmp/hnm_combined/data.yaml",
            project=str(run.parent),name=run.name,epochs=10,imgsz=640,batch=16,
            optimizer="AdamW",lr0=.0001,seed=42,deterministic=True,amp=True,
            workers=0,device=0,rect=False,mosaic=0,mixup=0,cutmix=0,copy_paste=0,
            patience=0,save=True,save_period=1,exist_ok=False)
if __name__=="__main__": main()
