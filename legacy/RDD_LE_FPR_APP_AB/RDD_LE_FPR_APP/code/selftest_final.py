from postprocess_final import *
import sys
pp=Postprocessor();dev=Path(sys.argv[1]);records=json.loads((dev/'records.json').read_text());lock=json.loads((dev/'lock.json').read_text());manifest=json.loads((dev/'manifest.json').read_text());_,rows,_=o.split_rdd(old.load(dev,'A0',records,lock,manifest['A0']));rows=[r for r in rows if len(r['p'])][:60];d,s=transform(rows,pp.md,pp.cfg,pp.cfg['kind']);err=0.;n=0
for r,cr,(a,b) in zip(rows,d['rows'],d['slices']):
 y=pp(r['p'],r['w'],r['h'],False);ref=cr['p'].copy();ref[:,4]=s[a:b];err=max(err,float(np.max(np.abs(y-ref))));assert np.allclose(y,ref,atol=1e-7,rtol=0);n+=len(y);assert np.array_equal(pp(r['p'],r['w'],r['h']),y[y[:,4]>=pp.threshold])
assert pp([],640,480).shape==(0,6);assert filehash(ROOT/'frozen'/'best.pt')==pp.cfg['weights']['A0'];print(json.dumps({'images':len(rows),'boxes':n,'max_abs_difference':err,'empty_input':'PASS','weight_sha256':'PASS','live_inference':'NOT_RUN'}))
