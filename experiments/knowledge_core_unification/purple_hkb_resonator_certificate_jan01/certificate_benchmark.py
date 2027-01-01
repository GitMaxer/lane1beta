import itertools,json,time,numpy as np
from certificate import solve
rows=[]
for d in (256,512):
 for seed in (10973,10979):
  rng=np.random.default_rng(seed+d); sizes=(8,8,6,4,3)
  books=tuple(rng.choice(np.array([-1,1],np.int16), (n,d)) for n in sizes)
  def product(k):return np.prod(np.stack([b[i] for b,i in zip(books,k)]),axis=0,dtype=np.int16)
  left=list(itertools.product(*[range(n) for n in sizes[:2]]));right=list(itertools.product(*[range(n) for n in sizes[2:]]))
  A=np.stack([np.prod([b[i] for b,i in zip(books[:2],k)],axis=0,dtype=np.int16) for k in left]);B=np.stack([np.prod([b[i] for b,i in zip(books[2:],k)],axis=0,dtype=np.int16) for k in right])
  keys=[a+b for a in left for b in right]
  total=len(keys);book_bytes=sum(b.nbytes for b in books);ref_workspace=A.nbytes+B.nbytes+A.nbytes+2*total
  cases=[(tuple(int(rng.integers(n)) for n in sizes)) for _ in range(24)]
  for mode in ('clean','noise10','ambiguous'):
   for j,k in enumerate(cases):
    q=product(k); truth=k
    if mode=='noise10': q[rng.choice(d,d//10,replace=False)]*=-1
    if mode=='ambiguous': q+=product(cases[(j+1)%len(cases)]);truth=None
    t=time.perf_counter_ns();s=((A*q)@B.T).reshape(-1);ix=int(np.argmax(s));top=int(s[ix]);second=int(np.partition(s,-2)[-2]);ref=keys[ix] if top>=.5*d and top-second>=.15*d else None;ref_ns=time.perf_counter_ns()-t
    factor=np.sqrt(d)/max(float(np.linalg.norm(q)),1)
    for budget in (65536,262144):
     t=time.perf_counter_ns();r=solve(books,q,workspace=budget,floor=.5*factor,margin=.15*factor);dt=time.perf_counter_ns()-t
     pred=r.top[0] if r.status=='certified_proposal' else None
     rows.append(dict(width=d,seed=seed,mode=mode,trial=j,workspace=budget,status=r.status,truth=truth,exact=ref,pred=pred,parity=ref==pred,score_parity=bool(np.allclose(r.scores,[top/(d/factor),second/(d/factor)],atol=1e-10)) if len(r.scores)==2 else False,ref_ns=ref_ns,cert_ns=dt,book_bytes=book_bytes,ref_workspace_bytes_upper_estimate=ref_workspace,workspace_bytes=r.workspace_bytes,examined=r.examined))
print(json.dumps(rows))
