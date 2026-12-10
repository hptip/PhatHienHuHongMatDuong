"""Collect completed validation-only lanes; no dataset or model inference access."""
import argparse,json,csv,shutil,hashlib
from pathlib import Path
from integrity import filehash
from core import dump

def main():
    a=argparse.ArgumentParser();a.add_argument('--parts',nargs='+',required=True);a.add_argument('--out',required=True);a.add_argument('--dev',required=True);args=a.parse_args();out=Path(args.out);out.mkdir(exist_ok=False,parents=True);dev=Path(args.dev)
    proto=json.loads((dev/'protocol.json').read_text());allr={}
    for folder in map(Path,args.parts):
        d=json.loads((folder/'summary.json').read_text());assert d['mode']=='DEVELOPMENT_ONLY' and d['test_access'] is False
        for x in d['results']:
            m=x['model'];assert m not in allr and m in proto['models'];allr[m]=x;shutil.copytree(folder/m,out/m)
    assert set(allr)==set(proto['models']);rr=[allr[m] for m in proto['models']];a0=allr['A0'];keys=('selection_selected','calibration_selected');comparable=all(a0[k] and x[k] and a0[k]['fppi']<x[k]['fppi'] for x in rr if x['model']!='A0' for k in keys)
    gate=dict(status='ELIGIBLE_FOR_MANUAL_FREEZE' if a0['passed'] and comparable else 'HOLD_DEVELOPMENT',a0_pass=a0['passed'],all_comparators_complete=True,a0_beats_optimized_comparators=comparable,internal_test='NOT_RUN',external_test='NOT_RUN',automatic_test=False)
    dump(out/'summary.json',dict(mode='DEVELOPMENT_ONLY',results=rr,test_access=False));dump(out/'gate.json',gate)
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['model','selected','selection_raw_fp','selection_fp','selection_gain','calibration_raw_fp','calibration_fp','calibration_gain','selection_d00_gain','calibration_d00_gain','gate']);
        for x in rr:w.writerow([x['model'],x['selected'],*[x[k]['fp'] if x[k] else None for k in ('selection_raw','selection_selected')],x['selection_gain'],*[x[k]['fp'] if x[k] else None for k in ('calibration_raw','calibration_selected')],x['calibration_gain'],x['selection_d00_gain'],x['calibration_d00_gain'],x['passed']])
    audit=json.loads((dev/'access_log.json').read_text());assert {x['read'] for x in audit}=={'predictions/'+m+'_valid.jsonl' for m in proto['models']}
    ref=json.loads((out/'A0'/'splits.json').read_text());ids=[set(v) for v in ref.values()];assert sum(map(len,ids))==len(set.union(*ids))==5757
    for m in proto['models']:
        assert json.loads((out/m/'splits.json').read_text())==ref
        assert len(json.loads((out/m/'selection.json').read_text())['candidates'])==27
    dump(out/'audit.json',dict(mode='DEVELOPMENT_ONLY',allowed_prediction_members=audit,protocol_sha256=filehash(dev/'protocol.json'),split_counts={k:len(v) for k,v in ref.items()},same_ids_all_models=True,split_id_overlap=0,candidates_per_model=27,manifest_note='Original mixed RDD manifest was read to filter validation records; no Test prediction member or external dataset prediction/manifest opened. No OS-level sandbox; input directory is validation-only.',historical_validation=True,source_hashes={f.name:filehash(f) for f in Path(__file__).parent.glob('*.py')}))
    print(gate)
if __name__=='__main__':main()
