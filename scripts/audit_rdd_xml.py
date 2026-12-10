"""Count Pascal VOC labels without modifying data. Use exact RDD raw root if known."""
import argparse,collections,json,os,xml.etree.ElementTree as ET
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--out",type=Path);a=p.parse_args()
    counts=collections.Counter();images=collections.Counter();groups={};errors=[];total=0
    for parent,dirs,files in os.walk(a.root):
        dirs[:]=[d for d in dirs if d not in ("venv",".venv",".git","runs","__pycache__")]
        for name in files:
            if not name.lower().endswith(".xml"):continue
            path=Path(parent)/name
            try:
                node=ET.parse(path).getroot()
                if node.tag!="annotation":continue
                names=[o.findtext("name","").strip() for o in node.findall("object")]
                if any(not n for n in names):raise ValueError("blank name")
                total+=1;counts.update(names);images.update(set(names))
                group="/".join(path.relative_to(a.root).parts[:min(4,len(path.relative_to(a.root).parts)-1)])
                groups.setdefault(group,collections.Counter()).update(names)
            except (ET.ParseError,OSError,ValueError) as e:errors.append([str(path),str(e)])
    result=dict(xml_annotations=total,boxes=dict(counts),images_by_label=dict(images),groups={k:dict(v) for k,v in groups.items()},errors=errors)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if a.out:a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    if not total:raise SystemExit("No VOC annotations found; locate original RDD XML or use four-class locked manifest.")
if __name__=="__main__":main()
