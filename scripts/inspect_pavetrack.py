"""Read-only ZIP inspection: no extraction, no training."""
import argparse, collections, pathlib, zipfile
def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=pathlib.Path)
    a=p.parse_args()
    expected=30216743589
    size=a.archive.stat().st_size
    print("Bytes:",size,"expected:",expected)
    if size!=expected: raise SystemExit("Incomplete or changed source; do not extract.")
    with zipfile.ZipFile(a.archive) as z:
        infos=z.infolist()
        print("Entries:",len(infos),"uncompressed GiB:",round(sum(x.file_size for x in infos)/2**30,2))
        for depth in (1,2,3):
            print("Prefix depth",depth)
            for k,n in collections.Counter("/".join(x.filename.split("/")[:depth]) for x in infos).most_common(30):
                print(n,k)
        for x in infos[:60]: print(x.filename)
        print("Small YAML files:")
        for x in infos:
            if x.filename.lower().endswith((".yaml",".yml")) and x.file_size<100000:
                print(x.filename,z.read(x).decode("utf-8",errors="replace"))
        print("Central directory read. Full CRC not checked; no files extracted.")
if __name__=="__main__": main()
