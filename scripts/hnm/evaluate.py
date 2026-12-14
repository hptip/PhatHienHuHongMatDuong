"""Validation only; test requires separate locked protocol."""
import argparse,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    from ultralytics import YOLO
    out={}
    for arm in ("M1","M2"):
        ck=a.root/"runs"/("HNM_"+arm)/"weights/best.pt"
        assert ck.is_file()
        m=YOLO(str(ck)).val(data="/tmp/hnm_combined/data.yaml",split="val",imgsz=640,batch=16,workers=0,device=0,plots=False)
        out[arm]={"metrics":{k:float(v) for k,v in m.results_dict.items()},"speed":m.speed}
    path=a.root/"evaluation/validation.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2))
    print("Validation summary only; matched-recall acceptance and test lock still required.")
if __name__=="__main__": main()
