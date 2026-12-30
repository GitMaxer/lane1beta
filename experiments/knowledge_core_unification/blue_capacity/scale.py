"""Full fixed public-BPE uppercase literal pool, exact chunked relation geometry."""
import argparse,hashlib,json,math,re,time
from pathlib import Path
import numpy as np
from capacity import req,sha,norm,MERGE,RISK,oct_matrices
import role_source_panel as rp
import acquired_position_runner as ar
SEEDS=(3013,3041);SUB=4096;CHUNK=160
def exact_geometry(x,literals):
 n=len(x);mats=oct_matrices()
 # Same-facet comparisons reduce to the original Gram by orthogonality.
 # Cross-facet relative transforms are explicitly included, with no ANN.
 pairs=[(0,0,np.eye(24,dtype=np.float32))]+[(i,j,mats[i].T@mats[j])for i in range(8)for j in range(i+1,8)]
 pos=np.arange(n);out={};near_codes=np.zeros((8,n),dtype=bool);possible_codes=near_codes.copy()
 for i,j,relative in pairs:
  z=x@relative;counts={'full':dict(near=0,possible=0,max=-2.0),'sub4096':dict(near=0,possible=0,max=-2.0)};top=[]
  for start in range(0,n,CHUNK):
   end=min(n,start+CHUNK);d=z[start:end]@x.T
   # Count unique intrafacet pairs; cross-facet directed pairs are unique
   # unordered code indices because the facets themselves are ordered.
   row=np.arange(start,end);diag=np.arange(end-start)
   if i==j:d[pos[None,:]<=row[:,None]]=-2
   else:d[diag,row]=-2 # exact same-source checked independently
   for label,limit in [('full',n),('sub4096',SUB)]:
    if start>=limit:continue
    view=d[:min(end,limit)-start,:limit];rec=counts[label];rec['near']+=int((view>=MERGE).sum());rec['possible']+=int((view>=RISK).sum());rec['max']=max(rec['max'],float(view.max()))
   for threshold,flags in [(MERGE,near_codes),(RISK,possible_codes)]:
    ii,jj=np.nonzero(d>=threshold)
    if i==j:
     flags[:,start+ii]=True;flags[:,jj]=True
    else:
     flags[i,start+ii]=True;flags[j,jj]=True
    if threshold==MERGE:
     for u,v in zip(ii[:30],jj[:30]):top.append((float(d[u,v]),int(start+u),int(v)))
  # The same-source cross facet value should be essentially zero by
  # skew-symmetric relative transform, not reliance on numerical masking.
  s=np.sum(z*x,axis=1)if i!=j else np.zeros(n)
  req(np.max(np.abs(s))<1e-6,'same-literal relation orthogonality')
  top=sorted(top,reverse=True)[:30];out[f'{i}-{j}']={'counts':counts,'same_literal_max_abs':float(np.max(np.abs(s))),'examples':[(a,literals[u],literals[v])for a,u,v in top]}
 aggregate={}
 for label in ('full','sub4096'):
  within=out['0-0']['counts'][label]
  cs=[v['counts'][label]for k,v in out.items()if k!='0-0'];aggregate[label]={'within':{**within,'near_all8':within['near']*8,'possible_all8':within['possible']*8},'cross_literal_near':sum(v['near']for v in cs),'cross_literal_possible':sum(v['possible']for v in cs),'cross_literal_max':max(v['max']for v in cs)}
 return {'aggregate':aggregate,'full_near_ambiguous_codes':int(near_codes.sum()),'full_possible_ambiguous_codes':int(possible_codes.sum()),'facets':8,'full_codes':8*n,'pair_details':out}
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 t=time.monotonic();torch,Flat,*_=ar.source(a.repo.resolve(),a.assets.resolve())
 from ziwago.core.sdr import CompositionalVSABPEEncoder
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 vpath=a.assets/'data/gpt2/vocab.json';mpath=a.assets/'data/gpt2/merges.txt';vocab=json.loads(vpath.read_text())
 literals=sorted([(int(i),s[1:])for s,i in vocab.items()if re.fullmatch(r'Ġ[A-Z][a-z]{2,11}',s)],key=lambda i:sha(('blue-capacity-v1:'+i[1]).encode()));req(len(literals)==10391,'fixed whole uppercase literal pool')
 ids=[i for i,n in literals];out={'status':'DETACHED_SCALE','source':ar.RUNTIME,'literal_count':len(literals),'literals':literals,'RISK':RISK,'threshold':MERGE,'seed_results':{}}
 for seed in SEEDS:
  enc=CompositionalVSABPEEncoder(vocab_path=str(vpath),merges_path=str(mpath),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=seed)
  raw=np.stack([enc.project_token_to_cortex(i).detach().numpy()for i in ids]);req(raw.shape==(len(ids),64)and np.isfinite(raw).all()and np.min(np.linalg.norm(raw,axis=1))>0,'actual native VSA vectors')
  x=norm(norm(raw)@rp.role_projection()[:,:24]);np.save(a.out/f'raw-{seed}.npy',raw,allow_pickle=False);np.save(a.out/f'projected-{seed}.npy',x,allow_pickle=False)
  out['seed_results'][seed]=exact_geometry(x,literals)
  (a.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 out['wall_s']=time.monotonic()-t;(a.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False));print('DETACHED_SCALE complete',out['wall_s'])
if __name__=='__main__':main()
