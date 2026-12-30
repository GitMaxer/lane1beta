#!/usr/bin/env python3
"""HMCE H4: independent identity and observed status at exact 256-byte record budget."""
import argparse,hashlib,json,math,os,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
SEEDS=(4903,4919,4931); SIZES=(128,512,2048); C=64; ID=64; STATES=4;TRAIN=512;QMAX=256
KEYS=('identity64','category64','split32','dense64','typed60')
def rng(s,k):return np.random.default_rng(np.random.SeedSequence([s,k]))
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def normalize(x):return (x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)).astype(np.float32)
def orth(g,d):
 q,r=np.linalg.qr(g.normal(size=(d,d)));return (q*np.where(np.diag(r)<0,-1.,1.)).astype(np.float32)
def onehot(s):return np.eye(STATES,dtype=np.float32)[s].reshape(len(s),C*STATES)
def pack(s):
 s=np.asarray(s);assert s.ndim==2 and s.shape[1]==64 and np.issubdtype(s.dtype,np.integer)and np.min(s)>=0 and np.max(s)<4
 z=s.astype(np.uint8).reshape(-1,16,4);return (z[:,:,0]|(z[:,:,1]<<2)|(z[:,:,2]<<4)|(z[:,:,3]<<6)).astype(np.uint8)
def unpack(p):
 p=np.asarray(p);assert p.dtype==np.uint8 and p.ndim==2 and p.shape[1]==16
 return np.stack([(p>>i)&3 for i in (0,2,4,6)],axis=-1).reshape(-1,C)
def fit_decode(x,s):
 xx=np.asarray(x,np.float64);Y=onehot(s).astype(np.float64);a=np.column_stack([xx,np.ones(len(x))]);return np.linalg.solve(a.T@a+.05*np.eye(a.shape[1]),a.T@Y).astype(np.float32)
def decode(x,w):
 z=np.column_stack([x,np.ones(len(x),dtype=np.float32)])@w;return z.reshape(-1,C,STATES).argmax(2).astype(np.uint8)
def base_data(seed,stream,n):
 g=rng(seed,stream);z=normalize(g.normal(size=(n,ID)).astype(np.float32));s=np.repeat(g.choice(4,size=(n//2,C),p=[.12,.33,.48,.07]).astype(np.uint8),2,axis=0);assert len(s)==n
 return z,s
class Models:
 def __init__(self,seed):
  g=rng(seed,9);self.P=orth(g,ID);self.R=(g.normal(size=(C*STATES,32))/math.sqrt(32)).astype(np.float32);x,s=base_data(seed,10,TRAIN);xx=normalize(x+.015*g.normal(size=x.shape).astype(np.float32));cat=onehot(s)/8.;joined=np.concatenate([xx,cat],axis=1);self.mean=joined.mean(0).astype(np.float32);_,_,v=np.linalg.svd((joined-self.mean).astype(np.float64),full_matrices=False);self.PCA=v[:64].T.astype(np.float32);self.decoders={k:fit_decode(self.encode(k,xx,s),s)for k in ('identity64','split32','dense64')}
 def encode(self,k,x,s):
  if k=='identity64':return normalize(x)
  if k=='category64':return ((s.astype(np.float32)-1.5)/1.5)
  if k=='split32':return np.concatenate([normalize(x@self.P[:,:32]),normalize(onehot(s)@self.R)],axis=1).astype(np.float32)/np.float32(math.sqrt(2))
  if k=='dense64':return ((np.concatenate([x,onehot(s)/8.],axis=1)-self.mean)@self.PCA).astype(np.float32)
  if k=='typed60':return normalize(x@self.P[:,:60]),pack(s)
  raise KeyError(k)
 def statuses(self,k,e):
  if k=='category64':return np.rint(e*1.5+1.5).astype(np.uint8)
  if k=='typed60':return unpack(e[1])
  return decode(e,self.decoders[k])
 def params(self,k):
  # Counts per model, no shared codebook free ride in reported totals. Identity60 uses first60 of fixed orthogonal chart; count just active stored weights.
  return {'identity64':self.decoders['identity64'].nbytes,'category64':0,'split32':ID*32*4+self.R.nbytes+self.decoders['split32'].nbytes,'dense64':self.PCA.nbytes+self.mean.nbytes+self.decoders['dense64'].nbytes,'typed60':ID*60*4}[k]
def dense_vector(k,e):return e[0]if k=='typed60'else e
def row_bytes(k,e,i):return e[0][i].tobytes()+e[1][i].tobytes()if k=='typed60'else e[i].tobytes()
def lookup(gallery,q,expected):
 g=normalize(gallery);v=normalize(q);s=v@g.T;mx=s.max(1);tie=(np.abs(s-mx[:,None])<=2e-6).sum(1)>1;out=s.argmax(1);correct=(out==expected)&~tie
 return {'n':len(expected),'unique_correct':int(correct.sum()),'forced_top1_correct':int((out==expected).sum()),'tied':int(tie.sum()),'wrong_unique':int(((out!=expected)&~tie).sum())}
def evaluate(seed,n,alias=False):
 m=Models(seed);z,s=base_data(seed,100+n,n);g=rng(seed,200+n)
 if alias:z[1::2]=z[::2]
 gallery=normalize(z+(.0 if alias else .014)*g.normal(size=z.shape).astype(np.float32));query=normalize(z+(.0 if alias else .014)*g.normal(size=z.shape).astype(np.float32));ix=g.permutation(n)[:min(n,QMAX)];new=s[ix].copy();j=g.integers(0,C,size=(len(ix),16));new[np.arange(len(ix))[:,None],j]=(new[np.arange(len(ix))[:,None],j]+1)%4;out={}
 for k in KEYS:
  a=m.encode(k,gallery,s);q=m.encode(k,query[ix],s[ix]);v=m.encode(k,query[ix],new);assert len(row_bytes(k,a,0))==256 and len(row_bytes(k,v,0))==256
  pred=m.statuses(k,v);same_q=m.statuses(k,q);identity=lookup(dense_vector(k,a),dense_vector(k,q),ix);changed=lookup(dense_vector(k,a),dense_vector(k,v),ix)
  twin_count=sum(row_bytes(k,a,i)==row_bytes(k,a,i+1)for i in range(0,n,2));stable=np.array_equal(dense_vector(k,q),dense_vector(k,v));out[k]={'record_bytes':256,'shared_model_bytes':m.params(k),'identity':identity,'changed_categories':changed,'gallery_exact_twin_collisions':twin_count,'gallery_twin_pairs':n//2,'category_cell_accuracy':float((pred==new).mean()),'category_full_exact':int(np.sum((pred==new).all(1))),'category_unchanged_cell_accuracy':float((same_q==s[ix]).mean()),'unknown_conflict_distinct_exact':bool(np.all(pred[new==0]==0)and np.all(pred[new==3]==3)),'same_identity_feature_bytes_after_revision':bool(stable),'category_pred_counts':np.bincount(pred.reshape(-1),minlength=4).tolist()}
 if alias:
  assert all(v['identity']['unique_correct']==0 and v['identity']['tied']==v['identity']['n']for v in out.values())
 assert out['typed60']['same_identity_feature_bytes_after_revision'] and out['typed60']['category_full_exact']==len(ix)
 return dict(seed=seed,n=n,alias=alias,gallery_input_sha=sha(gallery),query_input_sha=sha(query),category_state_sha=sha(s),models=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();start=time.perf_counter();r={'protocol':'HMCE-H4-20261230-v1','seeds':list(SEEDS),'scope':'detached supplied-state storage and retrieval; not category learning or ontology/truth','rows':[],'native_learning':False,'release_permitted':False}
 for seed in SEEDS:
  for n in SIZES:
   x=evaluate(seed,n);r['rows'].append(x);print(seed,n,'A',x['models']['identity64']['changed_categories']['unique_correct'],'B',x['models']['category64']['changed_categories']['unique_correct'],'C',x['models']['typed60']['changed_categories']['unique_correct'],flush=True)
  r['rows'].append(evaluate(seed,128,alias=True))
 r['wall_s']=time.perf_counter()-start
 with open(a.out,'x')as f:json.dump(r,f,sort_keys=True,indent=2,allow_nan=False)
if __name__=='__main__':main()
