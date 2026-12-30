import json,time,sys,resource
from pathlib import Path
import numpy as np
from packed_quadrature import PackedQ4,accum,bind
from packed_quad_native import NativePackedQ4

def run(seed,m,d,n,binary):
 rng=np.random.default_rng(seed);book=rng.integers(0,4,(n,d),dtype=np.uint8);keys=rng.integers(0,4,(m,d),dtype=np.uint8);ids=rng.integers(0,n,m);lut=np.array([1,1j,-1,-1j],dtype=np.complex64);u,v=accum(keys,book[ids]);z=lut[bind(keys,book[ids])].sum(0,dtype=np.complex64)
 t=time.perf_counter();p=NativePackedQ4(book,binary);build=time.perf_counter()-t
 t=time.perf_counter();cb=lut[book].conj();cbuild=time.perf_counter()-t
 q=keys[rng.choice(m,32,replace=False)];qvec=z[None,:]*lut[q].conj()
 # Warm up both before interleaved timing; exact all-column comparisons.
 p.score(u,v,q[0]);cb@qvec[0]
 s_native=s_numpy=s_complex=0.;correct=0;expected=[]
 for j,k in enumerate(q):
  # Alternate method order; same arrays, no candidate exclusion.
  methods=[('native',lambda:p.score(u,v,k)),('numpy',lambda:PackedQ4.score(p,u,v,k)),('complex',lambda:(cb@qvec[j]).real)]
  if j%2:methods.reverse()
  results={}
  for name,fn in methods:
   t=time.perf_counter();score=fn();elapsed=time.perf_counter()-t;results[name]=score
   if name=='native':s_native+=elapsed
   elif name=='numpy':s_numpy+=elapsed
   else:s_complex+=elapsed
  assert np.array_equal(results['native'],results['numpy'])and np.array_equal(results['native'],results['complex'])
  expected.append(results['native']);correct+=len(book)
 t=time.perf_counter();batch=(cb@qvec.T).real.T;batch_s=time.perf_counter()-t;assert np.array_equal(batch,np.stack(expected))
 return dict(seed=seed,m=m,d=d,vocab=n,queries=len(q),exact_scores=correct,packed_bytes=p.nbytes+u.nbytes+v.nbytes,complex_bytes=cb.nbytes+z.nbytes,packed_build_s=build,complex_build_s=cbuild,native_s=s_native,numpy_s=s_numpy,complex_s=s_complex,complex_batch_s=batch_s,process_peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 out=Path(sys.argv[1]);binary=Path(sys.argv[2]);rows=[]
 for seed in(8951,8953,8957,8959):
  for m in(128,512):
   for d,n in ((512,128),(2048,128),(512,4096),(2048,4096),(512,50257)):
    r=run(seed,m,d,n,binary);rows.append(r);print(seed,m,d,n,'packed C/complex',round(r['complex_s']/r['native_s'],2),'exact',r['exact_scores'],flush=True)
    out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
