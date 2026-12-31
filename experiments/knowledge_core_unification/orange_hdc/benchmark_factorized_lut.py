import os,sys,time,json
from pathlib import Path
import numpy as np
from factorized_bipolar import FactorizedBipolar
from factorized_lut import PackedLUT

def run(seed,vocab,sh,k):
 s=FactorizedBipolar(seed,sh,vocab);r=np.random.default_rng(seed);s.trace=r.integers(-1024,1025,size=sh,dtype=np.int16);rows=[]
 for i in range(8):
  x=(100+i,12,17);t=time.perf_counter();a=s.scores(x);old=time.perf_counter()-t;t=time.perf_counter();b=k.scores(s,x);new=time.perf_counter()-t;np.testing.assert_array_equal(a,b);rows.append(dict(old_s=old,new_s=new,score_count=len(a),winner=int(a.argmax())))
 return dict(seed=seed,vocab=vocab,shape=sh,book_bytes=s.book_bytes,trace_bytes=s.trace.nbytes,lut_temporary_bytes=k.temporary_bytes(s),reference_expanded_candidate_bytes=4*vocab*sum(sh),rows=rows)
if __name__=='__main__':
 k=PackedLUT(os.environ['ORANGE_FB_BINARY']);o=Path(sys.argv[1]);rows=[]
 for seed in(9191,9193,9197,9199):
  for v in(128,4096,50257):
   for sh in((4096,),(64,64),(16,16,16)):
    rows.append(run(seed,v,sh,k));print(seed,v,sh,flush=True);o.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 o.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
