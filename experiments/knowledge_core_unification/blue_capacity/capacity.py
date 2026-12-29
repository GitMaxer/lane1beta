"""Capacity audit of exact VSA encoder source vectors before Mesh; detached only."""
import argparse,hashlib,itertools,json,math,random,re,time
from pathlib import Path
import numpy as np
import role_source_panel as rp
import acquired_position_runner as ar
SEEDS=(3013,3041,3067);COUNT=1024;ANGLE=.0625;MERGE=.985
RISK=math.cos(math.acos(MERGE)+2*ANGLE)
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def conjugate(x):
 y=x.copy();y[1:]*=-1;return y
def cd(a,b):
 if len(a)==1:return a*b
 m=len(a)//2;x,y=a[:m],a[m:];u,v=b[:m],b[m:]
 return np.concatenate([cd(x,u)-cd(conjugate(v),y),cd(v,x)+cd(y,conjugate(u))])
def oct_matrices():
 e=np.eye(8);ms=[np.stack([cd(e[i],e[j]) for j in range(8)],axis=1)for i in range(8)]
 for i,m in enumerate(ms):
  req(np.array_equal(m.T@m,np.eye(8)),'octonion matrix orthogonal')
  for n in ms[:i]:
   z=m.T@n;req(np.array_equal(z+z.T,np.zeros((8,8))),'cross-facet orthogonality')
 return np.stack([np.kron(np.eye(3),m)for m in ms]).astype(np.float32)
def random_matrices():
 rng=np.random.default_rng(83261);out=[]
 for i in range(8):
  q,r=np.linalg.qr(rng.normal(size=(24,24)));q*=np.where(np.diag(r)<0,-1.,1.)
  out.append(q.astype(np.float32))
 return out
def metrics(mats,x,kind):
 if kind=='split8':
  ys=[norm(x[:,i*3:i*3+3])for i in range(8)]
  ys=[np.pad(y,((0,0),(i*3,24-(i+1)*3)))for i,y in enumerate(ys)]
 else:ys=[x@m.T for m in mats]
 req(all(np.isfinite(y).all() and np.max(np.abs(np.linalg.norm(y,axis=1)-1))<2e-6 for y in ys),'unit codes')
 n=len(x);I=np.eye(n,dtype=bool);take=np.triu_indices(n,1)
 base=x@x.T
 within=[];cross=[];same=[];nearest=np.full(n*len(ys),-1.,dtype=np.float32);cross_near=0;cross_possible=0;cross_literal_near=0;cross_literal_possible=0
 for i,y in enumerate(ys):
  d=y@y.T;diff=d[take];within.append(dict(max=float(diff.max()),near=int((diff>=MERGE).sum()),possible=int((diff>=RISK).sum()),geometry_max_abs_delta=float(np.max(np.abs(d-base)))))
  d[I]=-2;nearest[i*n:(i+1)*n]=d.max(axis=1)
 for i,j in itertools.combinations(range(len(ys)),2):
  d=ys[i]@ys[j].T;s=d.diagonal().copy();same.append(dict(max=float(s.max()),min=float(s.min()),max_abs=float(np.abs(s).max()),near=int((s>=MERGE).sum()),possible=int((s>=RISK).sum())))
  cross_near+=int((d>=MERGE).sum());cross_possible+=int((d>=RISK).sum())
  nearest[i*n:(i+1)*n]=np.maximum(nearest[i*n:(i+1)*n],d.max(axis=1));nearest[j*n:(j+1)*n]=np.maximum(nearest[j*n:(j+1)*n],d.max(axis=0))
  d[I]=-2;cross.append(float(d.max()));cross_literal_near+=int((d>=MERGE).sum());cross_literal_possible+=int((d>=RISK).sum())
 return dict(facets=len(ys),literal_count=n,within_pairs=n*(n-1)//2*len(ys),within_near=sum(z['near']for z in within),within_possible=sum(z['possible']for z in within),within_max=max(z['max']for z in within),within_geometry_error=max(z['geometry_max_abs_delta']for z in within),cross_same_literal_max=max(z['max']for z in same),cross_same_literal_max_abs=max(z['max_abs']for z in same),cross_same_literal_min=min(z['min']for z in same),cross_same_literal_near=sum(z['near']for z in same),cross_all_near=cross_near,cross_all_possible=cross_possible,cross_different_literal_near=cross_literal_near,cross_different_literal_possible=cross_literal_possible,cross_different_literal_max=max(cross),nearest_q99=float(np.quantile(nearest,.99)),near_ambiguous_codes=int((nearest>=MERGE).sum()),possible_ambiguous_codes=int((nearest>=RISK).sum()),total_codes=len(nearest))
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 t=time.monotonic();torch,Flat,*_=ar.source(a.repo.resolve(),a.assets.resolve())
 from ziwago.core.sdr import CompositionalVSABPEEncoder
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 vpath=a.assets/'data/gpt2/vocab.json';mpath=a.assets/'data/gpt2/merges.txt';vocab=json.loads(vpath.read_text())
 literals=[(int(i),s[1:])for s,i in vocab.items()if re.fullmatch(r'Ġ[A-Z][a-z]{2,11}',s)]
 literals=sorted(literals,key=lambda i:sha(('blue-capacity-v1:'+i[1]).encode()))[:COUNT];req(len(literals)==COUNT,'fixed literal inventory')
 ids=[i for i,n in literals];out={'status':'DETACHED_GEOMETRY','source':ar.RUNTIME,'torch':torch.__version__,'literals':literals,'RISK':RISK,'threshold':MERGE,'ANGLE':ANGLE,'seed_results':{},'sources':'exact public GPT2 VSA token IDs, not autonomous semantic identities'}
 mats=oct_matrices();randoms=random_matrices()
 np.save(a.out/'octonion.npy',mats,allow_pickle=False);np.save(a.out/'random.npy',np.stack(randoms),allow_pickle=False)
 for seed in SEEDS:
  enc=CompositionalVSABPEEncoder(vocab_path=str(vpath),merges_path=str(mpath),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=seed)
  raw=np.stack([enc.project_token_to_cortex(i).detach().numpy()for i in ids]);req(raw.shape==(COUNT,64)and np.isfinite(raw).all()and np.min(np.linalg.norm(raw,axis=1))>0,'actual native VSA vectors')
  x=norm(norm(raw)@rp.role_projection()[:,:24]);np.save(a.out/f'raw-{seed}.npy',raw,allow_pickle=False);np.save(a.out/f'projected-{seed}.npy',x,allow_pickle=False)
  results={}
  for kind,ops in [('scope_only8',[np.eye(24,dtype=np.float32)]*8),('random8',randoms),('split8',None),('octonion8',mats),('signed16',np.concatenate((mats,-mats)))]:
   results[kind]=metrics(ops,x,kind)
  out['seed_results'][seed]=results
  (a.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 out['wall_s']=time.monotonic()-t;(a.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False));print('DETACHED_GEOMETRY complete',out['wall_s'])
if __name__=='__main__':main()
