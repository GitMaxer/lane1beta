import json
import numpy as np
from .interval import query,error_bound
from .complete import CompleteSession
from ..hkb.bound_world import HOME,world
from ..hkb.superposition import Memory,_probe,TOL
from ..hkb.sealed_read import SealedMemory
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..hkb.content_search import distance
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route


def run():
 out=[];bounds=[]
 for seed in (18531,18537,18541):
  rng=np.random.default_rng(seed)
  for weight in (0.,.5,1.):
   max_ratio=0.;worst=0.
   for _ in range(1000):
    p=rng.dirichlet([2,2,2]);q=rng.dirichlet([2,2,2]);d=rng.uniform(-1,1,3);d-=d.mean();d*=TOL/(max(abs(d))+1e-30)*.999
    a=Field(((0,12,tuple(p)),));b=Field(((0,33,tuple(q)),));c=Field(((0,33,tuple(q+d)),))
    change=abs(distance(a,b,weight)[0]-distance(a,c,weight)[0]);bound=error_bound(weight)
    max_ratio=max(max_ratio,change/bound);worst=max(worst,change)
    assert change<=bound
   bounds.append(dict(seed=seed,weight=weight,cases=1000,max_ratio=max_ratio,max_delta=worst,bound=error_bound(weight)))
  for width in (256,512):
   w=world(seed,12);m=Memory.acquire(w.body,('sense',),seed=seed,width=width)
   sess=CompleteSession(SealedMemory(m),w.body)
   f=factual(w.body,_probe((*HOME,'sense','agent','held-0','patient'))).paired
   rows=list(f.rows);i,l,p=rows[0];rows[0]=(i,l,(0.2,0.3,0.5));rs=(Route(HOME,'sense','agent','patient',Field(tuple(rows))),)
   raw=sess.query(rs,top_k=2,max_score=1.,min_margin=0.)
   a,b=raw.route_outputs[0].hits[:2];gap=b.distance-a.distance
   assert gap>2e-8 and a.distance>0
   boundary1=query(sess,rs,top_k=1,max_score=a.distance,min_margin=0.)
   boundary2=query(sess,rs,top_k=1,max_score=1.,min_margin=gap-error_bound(.5)/2)
   normal=query(sess,rs,top_k=1,max_score=1.,min_margin=0.)
   assert boundary1.status==boundary2.status=='numerical_abstain' and normal.selected==raw.selected and normal.status==raw.status
   out.append(dict(seed=seed,width=width,status=normal.status,threshold=boundary1.status,margin=boundary2.status,normal_parity=True,best=a.distance,gap=gap))
 return dict(panels=out,bounds=bounds)

if __name__=='__main__':print(json.dumps(run(),indent=2))
