"""Local readiness check without original RDD/SVRDD images or GPU."""
from prepare import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--out',default=str(ROOT/'inputs/readiness.json'));a=p.parse_args();base=rows(ROOT/'plan/base.jsonl');supp=approve_water(rows(ROOT/'plan/supplement_candidates.jsonl'),ROOT/'plan/water_review.csv');new=new_records(ROOT/'inputs/extra.csv',ROOT);ok=check_ready(base+supp+new,a.out);print(json.dumps(read(a.out),indent=2,ensure_ascii=False));print('READY for image verification (not final data ready)' if ok else 'BLOCKED: complete reviewed water data first');raise SystemExit(0 if ok else 2)
