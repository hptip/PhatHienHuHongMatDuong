import sys,json,csv
from pathlib import Path
p=Path(sys.argv[1]); read=lambda n,d:json.loads((p/n).read_text()) if (p/n).exists() else d
b=read('benchmark.json',{}); s=read('selection.json',{}); st=read('status.json',{}); fields=['model','domain','target_recall','fppi','achieved_recall','precision','map50','map5095','fixed_fppi','fixed_recall','negative_alarm_rate','n_images']; rows=[]
for key,m in b.items():
    model,domain=key.split('/'); f=m.get('fixed') or {}
    for target,x in m.items():
        try: float(target)
        except ValueError: continue
        x=x or {}; rows.append(dict(zip(fields,[model,domain,target,x.get('fppi'),x.get('recall'),x.get('precision'),m['map50'],m['map5095'],f.get('fppi'),f.get('recall'),f.get('negative_alarm_rate'),m['n_images']])))
with (p/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
lines=['# V3.1 Deep-FPR — báo cáo','',f"Trạng thái: {st.get('state','UNKNOWN')}",f"Phương pháp chọn: {(s.get('selected') or {}).get('mode','A0 / chưa chọn')}",'','Các tập test đã được quan sát ở V2; kết quả chỉ mang tính exploratory. FP tính theo nhãn hiện có. Không tuyên bố ưu thế nếu thiếu đối chứng.','', '| Dataset | Recall mục tiêu | FPR FPPI | Đối chứng YOLO tốt nhất | Giảm tương đối |','|---|---:|---:|---|---:|']
for r in rows:
    if r['model']!='FPR' or r['fppi'] is None: continue
    peers=[x for x in rows if x['domain']==r['domain'] and x['target_recall']==r['target_recall'] and x['model'].startswith('DB_') and x['fppi'] is not None]
    if peers:
        best=min(peers,key=lambda x:x['fppi']); g=1-r['fppi']/best['fppi'] if best['fppi']>0 else None; lines.append(f"| {r['domain']} | {r['target_recall']} | {r['fppi']:.5f} | {best['model']} ({best['fppi']:.5f}) | {g:.1%} |" if g is not None else f"| {r['domain']} | {r['target_recall']} | {r['fppi']:.5f} | {best['model']} (0) | N/A |")
lines+=['','Thiếu hoặc lỗi: '+str(st.get('errors',{})), 'RF-DETR chưa có adapter được xác minh; không so sánh bằng số liệu V2 khác ngưỡng.','Không có kiểm chứng nhiều seed hoặc đo FPS trong bản này. DB trên RDD có nguy cơ trùng dữ liệu huấn luyện; chỉ tham khảo. ']
(p/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
