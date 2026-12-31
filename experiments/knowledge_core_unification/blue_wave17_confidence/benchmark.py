import argparse,json
from pathlib import Path
import numpy as np
from .carrier import basis,transmit,recover,H
from ..blue_distributed_tangent.gram_sham import compile_sham,interact,unit
from ..blue_wave17_hypergraph.benchmark import fixture,FACETS
from ..blue_wave17_hypergraph.hypergraph import fit,observations,predict
from ..blue_wave17_hypergraph.spectral import fit_spectral,joint

def run(seed):
 owner,fq,cq,held,hq,order=fixture(seed,'parity-noisy',144,72,48);model,models,cal=fit(owner,fq,cq,FACETS);plan=fit_spectral(owner,model,fq,cq);rows=observations(held,hq,FACETS,'validate');rng=np.random.default_rng(seed+31);b=basis(seed+17);ps=[];cues=[];source_refusal=0
 for i,r in enumerate(rows):
  target=FACETS[i%len(FACETS)];cue={f:v for f,v in zip(FACETS,r.labels)if f!=target};st,p=joint(owner,model,plan,cue,(target,),location=r.location)
  if p is None:source_refusal+=1;continue
  ps.append(p);cues.append(rng.normal(size=64))
 # 48 unique cues may leave small complement; Gram control must verify.
 rot,rank,dim=compile_sham(np.array(cues),seed+91);base=[];sham=[];errors=[];fp32=[];dose=[];radial=[];fixedradial=[]
 for x,p in zip(cues,ps):
  st,y,r=transmit(x,b,p);ss,z,rr=transmit(x,rot@b,p);assert y is not None and z is not None
  base.append(y);sham.append(z);estimate=recover(x,b,y);assert estimate is not None;errors.append(float(np.max(abs(estimate-p))))
  r32=recover(x.astype('<f4').astype(float),b,y.astype('<f4').astype(float),tolerance=5e-6);assert r32 is not None;fp32.append(float(np.max(abs(r32-p))));dose.append(r['gain'])
  # Along each observed source posterior ray, confidence changes with no
  # argmax change. A rank-only carrier collapses the ray by normalization.
  q=np.ones(3)/3+.5*(p-1/3)
  if np.linalg.norm(p-1/3)>1e-10:
   v=transmit(x,b,q)[1];radial.append(float(np.linalg.norm(v-y)))
   a=interact(x,unit(b@((p-1/3)@H)),.35);c=interact(x,unit(b@((q-1/3)@H)),.35);fixedradial.append(float(np.linalg.norm(a-c)))
 A=np.array(base);B=np.array(sham);scale=max(1.,float(np.max(abs(A@A.T))));delta=float(np.max(abs(A@A.T-B@B.T))/scale);F=A.astype('<f4').astype(float);G=B.astype('<f4').astype(float);fpgram=float(np.max(abs(F@F.T-G@G.T))/scale)
 return dict(seed=seed,source_records=528,held=len(rows),qualified=len(ps),source_refusal=source_refusal,model=model.method,gram_rank=rank,gram_complement=dim,gram_relative=delta,fp32_gram_relative=fpgram,posterior_inverse_max_error=max(errors),fp32_inverse_max_error=max(fp32),gain_min=min(dose),gain_max=max(dose),confidence_ray_cases=len(radial),min_radial_difference=min(radial),fixed_ray_max_difference=max(fixedradial),native_ticks=0)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for s in (11693,11701,11717):
  r=run(s);rows.append(r);print(r,flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
