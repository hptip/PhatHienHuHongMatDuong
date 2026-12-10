"""Checks real cache, label matching, and API with a mock detector (not live YOLO)."""
import app, json, threading, base64, io, urllib.request, urllib.error
from PIL import Image
import numpy as np
from pathlib import Path
assert app.parse_labels(None,100,100) is None
assert app.parse_labels('',100,100).shape==(0,5)
g=app.parse_labels('0 0.5 0.5 0.2 0.2',100,100)
assert np.allclose(g,[[0,40,40,60,60]])
for bad in ['4 .5 .5 .2 .2','0 .5 .5 -1 .2','0 NaN .5 .2 .2','0 0 0 1 1','0 1 1']:
 try:app.parse_labels(bad,100,100)
 except ValueError:pass
 else:raise AssertionError(bad)
p=np.array([[40,40,60,60,.9,0],[40,40,60,60,.8,0],[40,40,60,60,.7,1]])
assert app.core.matching(p,g).tolist()==[0,-1,-1]
assert app.compare([],100,100,g)['a']==[]
assert app.compare(p,100,100,None)['gt'] is None
assert app.compare(p,100,100,np.empty((0,5)))['hit_a']==[-1,-1,-1]
res=app.verify_cache();assert res['matched_a']['fp']==397 and res['matched_b']['fp']==319 and res['matched_a']['tp']==res['matched_b']['tp']==967
app.ROOT.joinpath('data','verify_local.json').write_text(json.dumps(res,indent=2))
print('PASS: verified weights, actual 1186 calibration records, label validation, one-to-one IoU, empty and unlabelled inputs')
# API flow with mock detector only; no substitution in the actual app.
orig=app.predict;calls=[]
def fake(frame,device):calls.append(1);return p,12.3,'mock',False
app.predict=fake
server=app.ThreadingHTTPServer(('127.0.0.1',0),app.Handler);threading.Thread(target=server.serve_forever,daemon=True).start();url=f'http://127.0.0.1:{server.server_port}'
def req(path,obj=None):
 r=urllib.request.Request(url+path,data=None if obj is None else json.dumps(obj).encode(),headers={'Content-Type':'application/json'});return urllib.request.urlopen(r,timeout=60).read()
try:
 assert b'LE-FPR' in req('/')
 assert len(json.loads(req('/api/info'))['samples'])==1186
 c=json.loads(req('/api/sample',{'index':0}));assert c['mode']=='cache' and len(c['a'])==len(c['b'])
 f=io.BytesIO();Image.new('RGB',(100,100),'gray').save(f,format='PNG');im=base64.b64encode(f.getvalue()).decode();j=json.loads(req('/api/image',{'image':im,'label':'0 .5 .5 .2 .2','device':'cpu'}));assert len(calls)==1 and j['hit_a']==[0,-1,-1] and j['device']=='mock' and j['image']
 try:req('/api/sample',{'index':0,'image':im})
 except urllib.error.HTTPError as e:assert e.code==400
 else:raise AssertionError('hash mismatch should reject')
 print('PASS: HTTP routes, real sample, one mock detector call for both branches, image + label parsing, wrong cache image rejected')
finally:server.shutdown();server.server_close();app.predict=orig
print('LIVE YOLO, actual webcam/video, Windows install: NOT RUN')
