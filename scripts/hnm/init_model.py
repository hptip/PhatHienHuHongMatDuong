"""Create a shared three-class initialization from an explicitly supplied checkpoint."""
import argparse, hashlib, json
from pathlib import Path

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pretrained",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--provenance",required=True)
    a=p.parse_args()
    import torch
    from ultralytics import YOLO,__version__
    from ultralytics.nn.tasks import DetectionModel
    assert a.pretrained.is_file()
    if a.out.exists(): raise FileExistsError(a.out)
    torch.manual_seed(42)
    source=YOLO(str(a.pretrained))
    target=DetectionModel(cfg=source.model.yaml,ch=3,nc=3,verbose=False)
    src=source.model.state_dict()
    dst=target.state_dict()
    compatible={k:v for k,v in src.items() if k in dst and v.shape==dst[k].shape}
    if not compatible: raise RuntimeError("No compatible tensors")
    target.load_state_dict(compatible,strict=False)
    target.names={0:"crack",1:"alligator crack",2:"pothole"}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp.pt")
    torch.save({"model":target.cpu().float(),"epoch":-1,"optimizer":None,"train_args":{"task":"detect"}},tmp)
    check=YOLO(str(tmp))
    assert list(check.names.values())==list(target.names.values())
    tmp.replace(a.out)
    report=dict(source_sha256=sha(a.pretrained),init_sha256=sha(a.out),provenance=a.provenance,ultralytics=__version__,transferred=list(compatible),not_transferred=sorted(set(dst)-set(compatible)),seed=42)
    a.out.with_suffix(".json").write_text(json.dumps(report,indent=2))
    print("PASS: shared initialization",report["init_sha256"])
if __name__=="__main__": main()
