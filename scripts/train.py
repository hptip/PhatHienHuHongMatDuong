"""New minimal Ultralytics wrapper. Requires audited YAML; never opens test automatically."""
import argparse
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path);p.add_argument("--model")
    p.add_argument("--project",type=Path);p.add_argument("--name",default="mcat_main")
    p.add_argument("--epochs",type=int,default=10);p.add_argument("--batch",type=int,default=16)
    p.add_argument("--imgsz",type=int,default=640);p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--fraction",type=float,default=1.0);p.add_argument("--device",default="0")
    p.add_argument("--resume",type=Path);a=p.parse_args()
    from ultralytics import YOLO
    if a.resume:
        if a.resume.name!="last.pt" or not a.resume.is_file():p.error("Use existing last.pt")
        YOLO(str(a.resume.resolve())).train(resume=True)
        return
    if not (a.data and a.data.is_file() and a.model and a.project):p.error("data, model, project required")
    if not (a.epochs>0 and a.batch>0 and 0<a.fraction<=1):p.error("invalid training budget")
    if (a.project/a.name).exists():p.error("Run exists; resume or choose a new name")
    import yaml
    d=yaml.safe_load(a.data.read_text())
    if not all(k in d for k in ("train","val","names")):p.error("YAML must have train,val,names")
    names=d["names"];names=[names[i] for i in range(len(names))] if isinstance(names,dict) else names
    if len(names) not in (3,9,10):p.error("Expected audited 3/9/10-class taxonomy")
    print("CLASS ORDER:",names,"\nConfirm source mapping was audited before running.")
    YOLO(a.model).train(data=str(a.data.resolve()),project=str(a.project.resolve()),name=a.name,
        epochs=a.epochs,batch=a.batch,imgsz=a.imgsz,device=a.device,lr0=a.lr,workers=0,
        optimizer="AdamW",seed=42,deterministic=True,amp=a.device!="cpu",cos_lr=True,
        warmup_epochs=.5,mosaic=0.,mixup=0.,cutmix=0.,copy_paste=0.,
        save=True,save_period=1,val=True,exist_ok=False,fraction=a.fraction)
if __name__=="__main__": main()
