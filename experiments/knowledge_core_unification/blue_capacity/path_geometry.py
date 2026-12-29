"""Detached ordered relation-path geometry on exact source VSA vectors."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from capacity import req,RISK,MERGE,SEEDS
NREL=4;REL=tuple(range(NREL));PATHS=[p for n in (1,2,3)for p in itertools.product(REL,repeat=n)]
def rotations():
 rng=np.random.default_rng(83263);out=[]
 for i in range(3):
  q,r=np.linalg.qr(rng.normal(size=(24,24)));q*=np.where(np.diag(r)<0,-1.,1.)
  out.append(q.astype(np.float32))
 return np.stack(out)
def operator(path,ops,phase=None):
 m=np.eye(24,dtype=np.float32);trajectory=[]
 for i,r in enumerate(path):
  a=ops[r] if phase is None else phase[i]@ops[r]
  m=a@m;trajectory.append(m)
 return m,trajectory
def examine(ops,phase,x):
 mats,traj=zip(*(operator(p,ops,phase)for p in PATHS));mats=np.stack(mats)
 req(np.max(np.abs(mats@np.swapaxes(mats,1,2)-np.eye(24)))<3e-6,'operator norm')
 m=len(PATHS);pairs=np.triu_indices(m,1);a,b=pairs
 repeated=[];reverse=[];common=[]
 for i,j in zip(a,b):
  p,q=PATHS[i],PATHS[j]
  if p==q[::-1]and p!=q:reverse.append((i,j))
  if len(set(p))<len(p) or len(set(q))<len(q):repeated.append((i,j))
  n=0
  for u,v in zip(p,q):
   if u!=v:break
   n+=1
  if n:
   req(all(np.array_equal(traj[i][k],traj[j][k])for k in range(n)),'same prefix must match exactly')
   common.append((i,j,n))
 # Count operator aliases independent of seed, plus realized pairs over actual vectors.
 md=np.max(np.abs(mats[a]-mats[b]),axis=(1,2));neg=np.max(np.abs(mats[a]+mats[b]),axis=(1,2))
 def subset(ps):
  if not ps:return None
  i,j=zip(*ps);d=np.sum(feats[:,i,:]*feats[:,j,:],axis=-1)
  return dict(path_pair_count=len(ps),same_source_comparisons=int(d.size),near=int((d>=MERGE).sum()),possible=int((d>=RISK).sum()),min=float(d.min()),max=float(d.max()),mean=float(d.mean()))
 feats=np.einsum('nd,ped->npe',x,mats,optimize=True)
 sims=feats@np.swapaxes(feats,1,2);d=sims[:,a,b]
 req(np.max(np.abs(np.linalg.norm(feats,axis=-1)-1))<3e-6,'path norm')
 return {'paths':m,'operator_equal_pairs':int((md<1e-6).sum()),'operator_antipodal_pairs':int((neg<1e-6).sum()),'real_same_source_pairs':int(d.size),'near_alias':int((d>=MERGE).sum()),'possible_alias':int((d>=RISK).sum()),'max_cos':float(d.max()),'min_cos':float(d.min()),'reverse':subset(reverse),'repeat_involved':subset(repeated),'shared_prefix_pairs':len(common),'max_prefix_length':max(v[2]for v in common),'per_path_within_literal_gram_error':max(float(np.max(np.abs(y@y.T-x@x.T)))for y in feats.transpose(1,0,2)[::7])}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 mats=np.load(a.input/'octonion.npy',allow_pickle=False)[1:5];phase=rotations();np.save(a.out/'position.npy',phase,allow_pickle=False);out={'status':'DETACHED_PATH_GEOMETRY','paths':PATHS,'seed_results':{},'matrix_sha':hashlib.sha256(mats.tobytes()).hexdigest()}
 for seed in SEEDS:
  x=np.load(a.input/f'projected-{seed}.npy',allow_pickle=False)
  out['seed_results'][seed]={'static':examine(mats,None,x),'position_tagged':examine(mats,phase,x)}
 (a.out/'path_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
