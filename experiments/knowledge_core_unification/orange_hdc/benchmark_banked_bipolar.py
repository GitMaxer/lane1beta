import json,sys,time
from pathlib import Path
import numpy as np
from banked_bipolar import BankedBipolar,commitment
from factorized_collision import POPC
SHAPES={'map1':((4096,),),'r2b1':((64,64),),'r2b2':((32,64),)*2,'r2b4':((32,32),)*4,'r3b1':((16,16,16),),'r3b2':((8,16,16),)*2,'r3b4':((8,8,16),)*4}
def raw_score(s,idx):
 z=np.zeros(s.vocab,dtype=np.int64)
 for bank in s.banks:
  a=np.ones(s.vocab,dtype=np.int64)
  for b,d in zip(bank.books,bank.shape):a*=d-2*np.sum(POPC[np.bitwise_xor(b,b[idx])],axis=1,dtype=np.int64)
  z+=a
 return z

def collision(s):
 # Each bank's rank-one factors normalized to first bit one; preserve each bank's overall sign.
 codes=[];signs=[]
 for bank in s.banks:
  sign=np.zeros(s.vocab,dtype=np.uint8)
  for book in bank.books:
   flip=(book[:,0]&1)==0;sign^=flip.astype(np.uint8);codes.append(np.where(flip[:,None],np.bitwise_not(book),book))
  signs.append(sign)
 b=np.concatenate(codes,axis=1);sign=np.stack(signs,axis=1);seen=set();duplicates=anti=0
 for i,x in enumerate(b):
  k=x.tobytes();q=sign[i].tobytes();duplicates+=(k,q)in seen;seen.add((k,q));anti+=(k,(1-sign[i]).tobytes())in seen
 return dict(duplicate_rows=duplicates,antipodal_rows=anti,distinct=len(seen))

def capacity(seed,m,vocab,depth):
 r=np.random.default_rng(seed+depth*10000+vocab);paths=[];seen=set()
 while len(paths)<m:
  x=tuple(map(int,r.choice(256,depth,replace=False)));y=x[::-1]
  if x in seen or y in seen:continue
  seen.update((x,y));paths.extend((x,y))
 vals=[]
 for _ in range(m//2):vals.extend(map(int,r.choice(vocab,2,replace=False)))
 probe=r.choice(m,32,replace=False);out={}
 for mode,sh in SHAPES.items():
  s=BankedBipolar(seed,sh,vocab);t=time.perf_counter()
  for x,v in zip(paths,vals):s.insert(x,0,v)
  write_s=time.perf_counter()-t;t=time.perf_counter();rows=[]
  for ii in probe:
   i=int(ii);x=paths[i];v=vals[i];scores=s.scores(x);p=int(scores.argmax());ok=commitment(x,0,p)==s.directory[x].digest;assert not ok or p==v;other=vals[i^1];rival=int(np.max(np.delete(scores,v)));rows.append([int(ok),int(scores[v])-rival,int(scores[v])-int(scores[other]),int(p==other)])
  out[mode]=dict(verified=sum(x[0]for x in rows),opposite_winner=sum(x[3]for x in rows),mean_margin=float(np.mean([x[1]for x in rows])),write_s=write_s,query_s=time.perf_counter()-t,book_bytes=s.book_bytes,trace_bytes=s.trace_bytes,rows=rows)
 return dict(seed=seed,m=m,vocab=vocab,depth=depth,systems=out)
def tails(seed):
 r=np.random.default_rng(seed);indices=r.choice(50257,16,replace=False);out={}
 for mode,sh in SHAPES.items():
  s=BankedBipolar(seed,sh,50257);rows=[];c=collision(s)
  for ii in indices:
   i=int(ii);z=raw_score(s,i);assert z[i]==4096;z[i]=0;sim=z/4096;rows.append(dict(max_abs=float(np.max(np.abs(sim))),above=[int((np.abs(sim)>q).sum())for q in(.1,.2,.3)]))
  out[mode]=dict(book_bytes=s.book_bytes,trace_bytes=s.trace_bytes,**c,rows=rows)
 return dict(seed=seed,vocab=50257,systems=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);res=dict(status='in_progress',capacity=[],tails=[])
 for seed in(9211,9213,9217,9219):
  for m in(256,1024):
   for vocab in(16,128):
    for depth in(2,4):
     res['capacity'].append(capacity(seed,m,vocab,depth));print(seed,m,vocab,depth,flush=True);out.write_text(json.dumps(res,indent=2)+'\n')
  res['tails'].append(tails(seed));print(seed,'tails',flush=True);out.write_text(json.dumps(res,indent=2)+'\n')
 res['status']='complete';out.write_text(json.dumps(res,indent=2)+'\n')
