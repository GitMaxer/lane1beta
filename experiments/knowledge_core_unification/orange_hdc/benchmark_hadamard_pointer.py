import os,sys,time,json,ctypes
from pathlib import Path
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from source_key_capacity import address
class Packed:
 def __init__(self,p):
  self.lib=ctypes.CDLL(p);self.f=self.lib.fb_scores;self.f.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*5+[ctypes.c_void_p];self.f.restype=ctypes.c_int
 def score(self,book,t):
  t=np.ascontiguousarray(t,dtype=np.int32);out=np.empty(len(book),dtype=np.int32);assert self.f(t.ctypes.data,book.ctypes.data,None,None,1,len(t),1,1,len(book),out.ctypes.data)==0;return out

def run(seed,v,f,p):
 d=4096;r=np.random.default_rng(seed+v);b=WalshBook(seed,d,v);packed=b.packed();random=r.integers(0,256,packed.shape,dtype=np.uint8);rows=[];rec=[]
 for i in range(8):
  t=r.integers(-32768,32768,d,dtype=np.int16);a=[];times={}
  for mode,fn in [('packed',lambda:p.score(packed,t)),('numpy',lambda:b.scores(t)),('fwht',lambda:f.scores(b,t))]:
   tt=time.perf_counter();z=fn();times[mode]=time.perf_counter()-tt;a.append(z)
  np.testing.assert_array_equal(a[0],a[1]);np.testing.assert_array_equal(a[0],a[2]);
  if i<2:
   for st in range(0,v,128):
    ids=np.arange(st,min(st+128,v));ref=b.rows(ids).astype(np.int64)@t.astype(np.int64);np.testing.assert_array_equal(ref,a[2][ids])
  rows.append(dict(**times,scores=v,dense_oracle=(i<2)))
 for m in(64,256,1024):
  paths=[(i//64,i%64,seed)for i in range(m)];keys=np.stack([address(seed,x,d)for x in paths]);vals=r.integers(0,v,m);ids=r.choice(m,32,replace=False);randomrows=np.unpackbits(random[vals],axis=1,bitorder='little').astype(np.int8)*2-1
  for kind,words in[('walsh',b.rows(vals)),('random',randomrows)]:
   trace=np.sum(keys*words,axis=0,dtype=np.int32);errors=ties=0;elapsed=0
   for i in ids:
    q=keys[i]*trace;t=time.perf_counter();z=f.scores(b,q)if kind=='walsh'else p.score(random,q);elapsed+=time.perf_counter()-t;target=int(z[vals[i]]);z[vals[i]]=-2**31;gap=target-int(z.max());errors+=gap<=0;ties+=gap==0
   rec.append(dict(m=m,kind=kind,queries=len(ids),errors=int(errors),ties=int(ties),score_s=elapsed))
 return dict(seed=seed,v=v,d=d,book_bytes=b.book_bytes,packed_book_bytes=packed.nbytes,trace_bytes=d*2,cpp_temporary_bytes=d*4,output_bytes=v*4,geometry=b.cross_geometry(),rows=rows,recall=rec)
if __name__=='__main__':
 out=[];o=Path(sys.argv[1]);f=FastWalsh(os.environ['ORANGE_WALSH_BINARY']);p=Packed(os.environ['ORANGE_FB_BINARY'])
 for seed in(9451,9453,9457,9459):
  for v in(128,4096,50257):
   out.append(run(seed,v,f,p));print(seed,v,flush=True);o.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 o.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
