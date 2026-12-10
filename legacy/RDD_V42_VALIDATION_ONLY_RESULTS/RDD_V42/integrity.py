import hashlib,json,math
def digest(b): return hashlib.sha256(b).hexdigest()

def filehash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def identity(lock,model,rows):
    return digest(json.dumps([lock['weights'][model],model=='A0',[(r['sha256'],r['boxes']) for r in rows]],sort_keys=True).encode())

def validate_row(row,r,feat):
    if row['id']!=r['sha256'] or row['gt']!=r['boxes']: raise ValueError('row ID/GT/order mismatch')
    pred=row['pred']
    if not isinstance(pred,list): raise ValueError('invalid prediction list')
    for p in pred:
        if len(p)!=6 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in p) or p[5] not in (0,1,2,3) or not 0<=p[4]<=1 or p[2]<p[0] or p[3]<p[1]: raise ValueError('invalid prediction')
    if feat:
        f=row.get('features')
        if not isinstance(f,list) or len(f)!=len(pred) or any(len(x)!=78 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in x) for x in f): raise ValueError('missing or invalid 78-D features')
