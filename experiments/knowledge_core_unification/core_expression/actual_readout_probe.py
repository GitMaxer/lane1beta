#!/usr/bin/env python3
"""Detached, retrospective readout separability audit on exact A2939 post-A native receipts.
No runtime mutation, no new organism, four-class probe only. No selection using held labels.
"""
import argparse, base64, hashlib, json, pathlib
import numpy as np
MODES=('stock','fallback','witness','witness_geometry','witness_geometry_sham','opposite')
PIN={'stock':'5fc717cc4001d301b842f51fc2fff86daa633c40b7d6a33487fb2b9d084951da','fallback':'bf6bc0385d232e9e7de1222e3f44ec6256b666572272f54033a772f596274eb9','witness':'03c2941fea2a2ce9184fc6b16dc12be9455333328d9ba989b7ddca5b27c0ac02','witness_geometry':'0e8416b1bcdfacb3070d0c6c7ca058942dfec67788c5e4f9d1cc4b92c86f988b','witness_geometry_sham':'f1ee54fce3de355fa08bd2cae8e3b3799d1efcbf9f45f15276cb849508bb16da','opposite':'4acb2d7ef9480d1fb4d5c812dbb3a49ec24c91312dcadc312f0872559e3fcdef'}
def vector(t,shape):
 b=base64.b64decode(t['b64'],validate=True)
 assert t['dtype']=='float32' and t['shape']==[shape] and hashlib.sha256(b).hexdigest()==t['sha256']
 v=np.frombuffer(b,dtype='<f4').astype(np.float64);assert v.size==shape and np.isfinite(v).all(); return v

def labels(x):return np.array([r['target'] for r in x])
def classify(k,y):return np.argmax(k,axis=1),y

def metrics(pred,y):return {'correct':int((pred==y).sum()),'total':len(y),'predicted':pred.tolist()}

def rep_probe(X,Y,train,test,categories):
 X=np.array(X,dtype=np.float64);Y=np.array(Y);T=X[train];U=X[test];mu=T.mean(0);C=T-mu;D=U-mu
 # Fit only eight observed post-A train reads, no tuning. Standardized total train scatter, not featurewise scaling.
 scale=np.sqrt(np.mean(np.sum(C*C,axis=1))); scale=scale if scale>1e-12 else 1.0; C/=scale;D/=scale
 # Four-class ridge in dual space, fixed regularization. Fit target one-hot only on known train identities.
 Z=np.equal(Y[train,None],categories[None,:]).astype(np.float64); offset=Z.mean(0);a=np.linalg.solve(C@C.T+0.1*np.eye(len(train)),Z-offset)
 train_pred=categories[np.argmax(C@C.T@a+offset,axis=1)];test_pred=categories[np.argmax(D@C.T@a+offset,axis=1)]
 # Euclidean nearest centroid fitted from exactly the same post-A training rows, no held labels.
 cent=np.stack([T[Y[train]==k].mean(0) for k in categories]);nn=categories[np.argmin(np.sum((U[:,None,:]-cent[None,:,:])**2,axis=2),axis=1)]
 dm=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2); cross=Y[:,None]!=Y[None,:]; same=(Y[:,None]==Y[None,:])&~np.eye(len(Y),dtype=bool)
 train_dm=dm[np.ix_(train,train)];train_cross=cross[np.ix_(train,train)];train_same=same[np.ix_(train,train)]
 return dict(ridge_train=metrics(train_pred,Y[train]),ridge_held=metrics(test_pred,Y[test]),centroid_held=metrics(nn,Y[test]),cross_target_zero_pairs=int(np.count_nonzero((dm==0)&cross)//2),same_target_mean=float(dm[same].mean()),cross_target_mean=float(dm[cross].mean()),train_cross_min=float(train_dm[train_cross].min()),train_same_mean=float(train_dm[train_same].mean()),train_centered_rank=int(np.linalg.matrix_rank(C)),train_scatter=float(scale))

def load(path,mode):
 h=hashlib.sha256();rows=[];term=None;anchor=None
 for line in path.open('rb'):
  h.update(line);r=json.loads(line)
  if r['stage']=='terminal':term=r
  if r['stage']=='initial_anchor':anchor=r['sha256']
  if r['stage']!='panel' or r['tag']!='post-A':continue
  q=r['ranks'][0];assert q['eventful'] and q['position']==0 and q['target']==r['expected'][0]
  c=[e for e in r['events'] if e['stage']=='decoder_component' and e['pos']==0];assert len(c)==1;c=c[0]
  assert c['prefix']==[] and q['native_linear_max_abs_error']<2e-6
  score=base64.b64decode(q['score_f32_b64'],validate=True);assert hashlib.sha256(score).hexdigest()==q['score_f32_sha256'] and len(score)==50257*4
  score=np.frombuffer(score,dtype='<f4');assert int(np.argmax(score))==q['winner']
  rows.append(dict(key=r['key'],split=r['split'],target=q['target'],winner=q['winner'],full_rank=q['rank'],margin=q['margin'],exact=r['exact'],read=vector(c['read'],516),presented=vector(c['presented'],64),query=vector(c['q'],64),score=score,feature_sha=q['feature_sha256']))
 assert h.hexdigest()==PIN[mode] and len(rows)==16 and anchor=='178afcfcb51df137cb0c9cacaaced7dbf880a84179c50532e49b8841fc9da8af';assert term['status']==('FAIL' if mode=='opposite' else 'COMPLETE')
 return rows,term

def main():
 p=argparse.ArgumentParser();p.add_argument('rawdir',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();res={}
 for mode in MODES:
  rows,term=load(a.rawdir/f'A2939_{mode}.jsonl',mode);Y=labels(rows);train=np.array([i for i,r in enumerate(rows) if r['split']=='train']);test=np.array([i for i,r in enumerate(rows) if r['split']=='heldout']);cats=np.unique(Y[train]);assert len(train)==len(test)==8 and len(cats)==4 and all(sum(Y[train]==x)==2 for x in cats)
  seen4=np.array([cats[np.argmax(r['score'][cats])] for r in rows]);native=np.array([r['winner'] for r in rows]);res[mode]=dict(disposition=term['status'],raw_sha=PIN[mode],train_keys=[rows[i]['key'] for i in train],held_keys=[rows[i]['key'] for i in test],native_full_train=metrics(native[train],Y[train]),native_full_held=metrics(native[test],Y[test]),native_four_train=metrics(seen4[train],Y[train]),native_four_held=metrics(seen4[test],Y[test]),views={v:rep_probe([r[v] for r in rows],Y,train,test,cats) for v in ('read','presented','query')})
 a.out.write_text(json.dumps(res,sort_keys=True,indent=2)+'\n')
 for m,r in res.items():print(m,r['disposition'],'native',r['native_full_train']['correct'],r['native_full_held']['correct'],'four-class',r['native_four_train']['correct'],r['native_four_held']['correct'],'ridge(views read,presented,query)',[(v,x['ridge_train']['correct'],x['ridge_held']['correct'],x['centroid_held']['correct'],x['cross_target_zero_pairs'],x['train_centered_rank']) for v,x in r['views'].items()])
if __name__=='__main__':main()
