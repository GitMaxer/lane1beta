"""Pure geometry microbenchmark separate from any source/authority issuance."""
import numpy as np,time,statistics,json,sys
T=bytes([255,1]+list(range(2,256)))
LUT=np.array([[(1 if (x>>j)&1 else 255)for j in range(8)]for x in range(256)],dtype=np.uint8)
BYTES=tuple(row.tobytes()for row in LUT)

def old(p,d):return (np.unpackbits(np.frombuffer(p,np.uint8),count=d,bitorder='little').astype(np.int8)*2-1).tobytes()
def inplace(p,d):
 u=np.unpackbits(np.frombuffer(p,np.uint8),count=d,bitorder='little');u*=np.uint8(2);u-=np.uint8(1);return u.tobytes()
def translate(p,d):return np.unpackbits(np.frombuffer(p,np.uint8),count=d,bitorder='little').tobytes().translate(T)
def lookup(p,d):return LUT[np.frombuffer(p,np.uint8)].reshape(-1)[:d].tobytes()
def pyjoin(p,d):return b''.join(BYTES[x]for x in p)[:d]
def run(d):
 rng=np.random.default_rng(42+d);n=128;rows=[x.tobytes()for x in rng.integers(0,256,(n,(d+7)//8),dtype=np.uint8)];fns=(old,inplace,translate,lookup,pyjoin);ref=[old(p,d)for p in rows];assert all([f(p,d)for p in rows]==ref for f in fns)
 samples={f.__name__:[]for f in fns}
 for trial in range(9):
  for f in fns[trial%len(fns):]+fns[:trial%len(fns)]:
   t=time.perf_counter_ns();
   for _ in range(16):
    for p in rows:f(p,d)
   samples[f.__name__].append((time.perf_counter_ns()-t)/(16*n))
 return dict(dim=d,methods_ns={k:statistics.median(v)for k,v in samples.items()},samples=samples)
if __name__=='__main__':
 x=[run(d)for d in (516,527,2048,8192)];open(sys.argv[1],'w').write(json.dumps(x,indent=2)+'\n');print([(q['dim'],q['methods_ns'])for q in x])
