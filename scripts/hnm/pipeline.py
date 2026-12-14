"""Stage orchestration. Explicit review gates prevent unverified main training."""
import argparse,subprocess,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"vault/RoadDamageDetection/HNM")
    p.add_argument("--stage",choices=["audit","prepare","init","train","val"],required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--suspects",type=Path)
    p.add_argument("--review",type=Path)
    p.add_argument("--pretrained",type=Path)
    p.add_argument("--provenance")
    p.add_argument("--approval",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    here=Path(__file__).resolve().parent
    def run(name,*args):
        subprocess.run([sys.executable,str(here/name),*map(str,args)],check=True)
    init=a.root/"configs/shared_init.pt"
    if a.stage=="audit":
        run("run_all.py","--root",a.root,"--stage","audit")
    elif a.stage=="prepare":
        if not all((a.weights,a.suspects,a.review)): p.error("Missing preparation inputs")
        run("run_all.py","--root",a.root,"--stage","prepare","--weights",a.weights,"--suspects",a.suspects,"--review",a.review)
    elif a.stage=="init":
        if not a.pretrained or not a.provenance: p.error("Explicit pretrained checkpoint and provenance required")
        run("init_model.py","--pretrained",a.pretrained,"--out",init,"--provenance",a.provenance)
    elif a.stage=="train":
        if not a.approval: p.error("Real smoke acceptance required")
        for arm in ("M1","M2"):
            run_dir=a.root/"runs"/("HNM_"+arm)
            args=["--root",a.root,"--arm",arm,"--init",init,"--approval",a.approval]
            if run_dir.exists():
                if not a.resume: raise RuntimeError("Existing run: review before resume")
                args.append("--resume")
            run("train.py",*args)
    else:
        run("evaluate.py","--root",a.root)
if __name__=="__main__": main()
