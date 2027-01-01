import itertools,json,time,sys
import numpy as np
from resonator import books,bind,factorize

def run():
  out=[]
  for width in (256,512):
    for seed in (30101,30103,30107):
      b=books(seed,width,(12,10,12)); keys=list(itertools.product(*[range(len(x)) for x in b]))
      arr=np.stack([bind(b,k) for k in keys]); rng=np.random.default_rng(seed+1)
      chosen=rng.choice(len(keys),48,replace=False)
      known={keys[i]:(f"source-{i}",) for i in chosen[:36]}
      flat=np.stack([bind(b,k) for k in known]); flat_keys=list(known)
      for mode in ('new_context','known','noisy','ambiguous','unknown','noise','correction','composition'):
        for j in range(12):
          a=keys[chosen[j]]; c=keys[chosen[j+12]]
          truth=(a,); support=known.copy()
          if mode=='unknown': a=keys[chosen[j+36]]; truth=(a,)
          if mode=='new_context':
            a=(a[0],a[1],(a[2]+1)%len(b[2])); truth=(a,)
            support.pop(a,None)
          if mode=='composition':
            # new mixed tuple from known ingredients; no proof of relational fact
            a=(a[0],c[1],a[2]); truth=(a,);support.pop(a,None)
          if mode=='correction':
            # separate revision snapshot: absence of old support, source for corrected tuple
            support.pop(a,None); a=c; truth=(a,);support[a]=(f"revised-{j}",)
          q=bind(b,a).copy()
          if mode=='noisy': q+=rng.normal(0,.4,width).astype(np.float32)
          if mode=='ambiguous': q+=bind(b,c); truth=(a,c)
          if mode=='noise': q=rng.normal(size=width).astype(np.float32); truth=()
          t=time.perf_counter_ns(); res=factorize(b,q,support=support,seed=seed+j)
          htime=time.perf_counter_ns()-t
          qn=q/np.linalg.norm(q)
          t=time.perf_counter_ns(); ex=arr@qn/np.sqrt(width); ix=np.argsort(-ex)[:3]; etime=time.perf_counter_ns()-t
          current_keys=list(support); current_flat=np.stack([bind(b,k) for k in current_keys])
          t=time.perf_counter_ns(); fs=current_flat@qn/np.sqrt(width); fx=np.argsort(-fs)[:3]; ftime=time.perf_counter_ns()-t
          top=[c.factors for c in res.hypotheses]
          out.append(dict(width=width,seed=seed,mode=mode,trial=j,status=res.status,
                          truth=truth,top=top,exhaustive=[keys[i] for i in ix],
                          flat=[current_keys[i] for i in fx],
                          candidate_scores=[c.cosine for c in res.hypotheses],
                          support=[c.support for c in res.hypotheses],
                          steps=res.steps,comparisons=res.comparisons,
                          converged_starts=res.converged_starts,
                          recurrent_ns=htime,exhaustive_ns=etime,flat_ns=ftime,
                          codebook_bytes=sum(x.nbytes for x in b),
                          exhaustive_bytes=arr.nbytes,flat_bytes=flat.nbytes))
  return out

if __name__=='__main__':
  records=run()
  print(json.dumps(records))
