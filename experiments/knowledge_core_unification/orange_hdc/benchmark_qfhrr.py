import json,time,sys
from pathlib import Path
import numpy as np
from packed_quadrature import PackedQ4,accum,U,V,decode

def phase_indices(rad,q):return np.rint(rad*(q/(2*np.pi))).astype(np.int32)%q

def run(seed,m,d,q):
 rng=np.random.default_rng(seed);vocab=128
 bphase=rng.uniform(-np.pi,np.pi,(vocab,d));kphase=rng.uniform(-np.pi,np.pi,(m,d));pointers=rng.integers(0,vocab,m);jitter=rng.normal(size=(m,d))
 if q:
  bi=phase_indices(bphase,q);ki=phase_indices(kphase,q);lut=np.exp(2j*np.pi*np.arange(q)/q).astype(np.complex64);book=lut[bi];key=lut[ki];z=(key*book[pointers]).sum(0,dtype=np.complex64)
 else:
  book=np.exp(1j*bphase).astype(np.complex64);key=np.exp(1j*kphase).astype(np.complex64);z=(key*book[pointers]).sum(0,dtype=np.complex64)
 bc=book.conj();packed=None
 if q==4:
  # Exact Cartesian representation, not rounded floating trig zeros.
  lut=np.array([1,1j,-1,-1j],dtype=np.complex64);book=lut[bi];bc=book.conj();key=lut[ki];z=(key*book[pointers]).sum(0,dtype=np.complex64)
  u,v=accum(ki,bi[pointers]);packed=PackedQ4(bi);du=U[bi].astype(np.int32);dv=V[bi].astype(np.int32)
 results=[]
 for noise in (0,np.pi/16,np.pi/4):
  if q:
   # Jitter applied to the already emitted discrete phases, then quantized as receiver bins.
   noisy=(ki+phase_indices(jitter*noise,q))%q;recv=lut[noisy]
  else:recv=np.exp(1j*(kphase+jitter*noise)).astype(np.complex64)
  t=time.perf_counter();scores=np.stack([(bc@(z*r.conj())).real for r in recv]);complex_s=time.perf_counter()-t
  hit=int((scores.argmax(1)==pointers).sum());row=dict(jitter_std=noise,correct=hit,total=m,complex_s=complex_s)
  if q==4:
   t=time.perf_counter();ps=np.stack([packed.score(u,v,k)for k in noisy]);packed_s=time.perf_counter()-t
   t=time.perf_counter();ds=[]
   for k in noisy:
    a,b=decode(u,v,k);ds.append((du@a+dv@b)//2)
   ds=np.stack(ds);int_s=time.perf_counter()-t
   assert np.array_equal(ps,ds)and np.array_equal(ps,scores)
   row.update(packed_s=packed_s,integer_s=int_s,exact_rows=m)
  results.append(row)
 return dict(seed=seed,m=m,d=d,q=q,book_phase_bytes=packed.nbytes if packed else (bi.size if q else book.nbytes),accumulator_bytes=(u.nbytes+v.nbytes)if packed else z.nbytes,complex_working_book_bytes=book.nbytes,tests=results)
if __name__=='__main__':
 path=Path(sys.argv[1]);rows=[]
 for seed in(8931,8933,8937,8939):
  for m in(32,128,512):
   for d,q in [(512,0),(512,4),(512,8),(512,16),(2048,0),(2048,4),(2048,8),(2048,16),(8192,4)]:
    z=run(seed,m,d,q);rows.append(z);print(seed,m,d,q,[r['correct']for r in z['tests']],flush=True)
   path.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 path.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
