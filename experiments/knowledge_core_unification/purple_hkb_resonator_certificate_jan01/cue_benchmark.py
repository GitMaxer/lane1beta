"""A role cue is provided for *every* query, including ambiguity/noise."""
import itertools,json,time,numpy as np
from resonator import books,bind,factorize
rows=[]
for w in (256,512):
 for seed in (31101,31103,31107):
  b=books(seed,w,(16,24,16))
  rng=np.random.default_rng(seed+99)
  for mode in ('known','noisy','ambiguous','unknown','noise'):
   for j in range(16):
    a=tuple(int(rng.integers(len(x))) for x in b); c=(a[0],(a[1]+1)%len(b[1]),(a[2]+1)%len(b[2]))
    truth=(a,); support={a:('evidence',)} if mode not in ('unknown','noise') else {}
    q=bind(b,a).copy()
    if mode=='noisy': q+=rng.normal(0,.4,w).astype(np.float32)
    if mode=='ambiguous': q+=bind(b,c); truth=(a,c);support[c]=('other evidence',)
    if mode=='noise': q=rng.normal(size=w).astype(np.float32);truth=()
    fixed={0:a[0]}; keys=[(a[0],i,k) for i in range(len(b[1])) for k in range(len(b[2]))]
    qn=q/np.linalg.norm(q)
    # Strong exact conditioned geometry, no cached Cartesian combinations.
    t=time.perf_counter_ns(); scores=(b[1]*(qn*b[0][a[0]])) @ b[2].T / np.sqrt(w); order=np.argsort(-scores.ravel())[:3]; etime=time.perf_counter_ns()-t
    for starts in (4,8,16):
     t=time.perf_counter_ns();r=factorize(b,q,support=support,starts=starts,seed=seed+j,fixed=fixed);dt=time.perf_counter_ns()-t
     rows.append(dict(width=w,seed=seed,trial=j,mode=mode,starts=starts,truth=truth,top=[c.factors for c in r.hypotheses],support=[c.support for c in r.hypotheses],status=r.status,exact=[keys[i] for i in order],exact_ns=etime,rec_ns=dt,comparisons=r.comparisons,codebook_bytes=sum(x.nbytes for x in b),exact_score_bytes=scores.nbytes))
print(json.dumps(rows))
