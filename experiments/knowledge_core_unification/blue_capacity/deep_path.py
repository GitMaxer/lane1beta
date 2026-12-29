"""Exact deeper ordered path endpoints on fixed actual native source projections."""
import argparse,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
from capacity import req,RISK,MERGE,SEEDS
def matrices():
 rng=np.random.default_rng(83263);out=[]
 for i in range(6):
  q,r=np.linalg.qr(rng.normal(size=(24,24)));q*=np.where(np.diag(r)<0,-1.,1.)
  out.append(q.astype(np.float32))
 return np.stack(out)
def all_ops(mats,phase,k,depth):
 root=np.eye(24,dtype=np.float32);stack=[((),root,root)];codes=[];static=[]
 for d in range(depth):
  nxt=[]
  for prefix,a,b in stack:
   for j in range(k):
    na=phase[d]@mats[j]@a;nb=mats[j]@b;nxt.append((prefix+(j,),na,nb));codes.append(na);static.append(nb)
  stack=nxt
 A=np.stack(codes);B=np.stack(static);req(np.max(np.abs(A@np.swapaxes(A,1,2)-np.eye(24)))<5e-6,'orthogonal deeper operator products')
 # Canonicalize signed zero (static signed permutation products).
 B[B==0]=0
 from collections import Counter
 c=Counter(x.tobytes()for x in B)
 equal=sum(n*(n-1)//2 for n in c.values())
 anti=sum(n*c.get(np.where(-np.frombuffer(k,dtype=np.float32)==0,0,-np.frombuffer(k,dtype=np.float32)).astype(np.float32).tobytes(),0)for k,n in c.items())//2
 return A,dict(static_unique=len(c),static_equal_pairs=equal,static_antipodal_pairs=anti)
def evaluate(A,x):
 f=np.einsum('nd,ped->npe',x,A,optimize=True)
 req(np.max(np.abs(np.linalg.norm(f,axis=-1)-1))<5e-6,'deeper path norm')
 n=len(A);counts={'near':0,'possible':0,'max':-2.0};per=[]
 for u,z in enumerate(f):
  near=0;possible=0;mx=-2.
  for i in range(0,n,160):
   j=min(n,i+160);d=z[i:j]@z.T;d[np.arange(n)[None,:]<=np.arange(i,j)[:,None]]=-2
   near+=int((d>=MERGE).sum());possible+=int((d>=RISK).sum());mx=max(mx,float(d.max()))
  counts['near']+=near;counts['possible']+=possible;counts['max']=max(counts['max'],mx);per.append(dict(source_index=u,near=near,possible=possible,max=mx))
 return dict(counts,source_count=len(x),pairs=len(x)*n*(n-1)//2,per_source=per)
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--previous-position',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 t=time.monotonic();mats=np.load(a.input/'octonion.npy',allow_pickle=False)[1:];phase=matrices();req(np.array_equal(phase[:3],np.load(a.previous_position,allow_pickle=False)),'identical initial positional transforms')
 np.save(a.out/'position6.npy',phase,allow_pickle=False);out={'status':'DETACHED_DEEP_PATH','families':{}}
 for k,depth in ((4,6),(7,4)):
  A,static=all_ops(mats,phase,k,depth);result=dict(relations=k,depth=depth,paths=len(A),**static,seeds={})
  for seed in SEEDS:
   x=np.load(a.input/f'projected-{seed}.npy',allow_pickle=False)[:64];result['seeds'][seed]=evaluate(A,x)
  out['families'][f'{k}x{depth}']=result
  (a.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 out['wall_s']=time.monotonic()-t;(a.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 print(out['wall_s'],[(k,v['paths'],v['static_unique'],[(s,x['near'],x['possible'],x['max'])for s,x in v['seeds'].items()])for k,v in out['families'].items()])
if __name__=='__main__':main()
