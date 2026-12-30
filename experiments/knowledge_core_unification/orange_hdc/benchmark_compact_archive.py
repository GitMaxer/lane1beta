import sys,json,time,zlib,hashlib,tempfile
from pathlib import Path
import numpy as np
from banked_bipolar import BankedBipolar
from banked_archive import snapshot,load_raw
from banked_archive_compact import pack_v1,unpack_v2,save_compact,load_compact

def run(seed,m,vocab,kind):
 r=np.random.default_rng(seed);s=BankedBipolar(seed,((32,32),)*4,vocab);source=hashlib.sha256(f'fixture:{seed}:{m}:{vocab}:{kind}'.encode()).hexdigest();paths=[(seed,i//64,i%64) for i in range(m)]if kind=='cluster'else[(int(r.integers(0,2**31)),int(r.integers(0,2**31)),i)for i in range(m)];values=list(map(int,r.integers(0,vocab,m)))
 for x,v in zip(paths,values):s.insert(x,0,v)
 for i in range(32):s.replace(paths[i],0,values[i],1,(values[i]+1)%vocab)
 for i in range(32,64):s.retract(paths[i],0,values[i],1)
 t=time.perf_counter();old=snapshot(s,source)[0];olds=time.perf_counter()-t;t=time.perf_counter();new=pack_v1(old);news=time.perf_counter()-t;t=time.perf_counter();z1=zlib.compress(old,6);z1s=time.perf_counter()-t;t=time.perf_counter();z2=zlib.compress(new,6);z2s=time.perf_counter()-t;assert zlib.decompress(z1)==old and zlib.decompress(z2)==new
 t=time.perf_counter();re=unpack_v2(new,new[-32:].hex(),source);q=load_raw(re,re[-32:].hex(),source);newload=time.perf_counter()-t;t=time.perf_counter();q0=load_raw(old,old[-32:].hex(),source);oldload=time.perf_counter()-t;assert re==old and snapshot(q,source)[0]==old and snapshot(q0,source)[0]==old
 for i in r.choice(m,16,replace=False):np.testing.assert_array_equal(s.scores(paths[int(i)]),q.scores(paths[int(i)]))
 assert all(q.verified(paths[i],0)is None for i in range(64))
 for a in(s,q):
  for i in range(32):a.replace(paths[i],1,(values[i]+1)%vocab,2,(values[i]+2)%vocab)
  for i in range(32,64):a.insert(paths[i],2,values[i])
 assert snapshot(s,source)[0]==snapshot(q,source)[0]
 return dict(seed=seed,m=m,vocab=vocab,kind=kind,v1=len(old),v2=len(new),v1_zlib=len(z1),v2_zlib=len(z2),v1_snapshot_s=olds,v2_pack_s=news,v1_zlib_s=z1s,v2_zlib_s=z2s,v1_load_s=oldload,v2_load_s=newload,exact_scores=16*vocab,stale_refusals=64,continuation_exact=True)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[]
 for seed in(9431,9433,9437,9439):
  for m in(1024,4096):
   for vocab in(128,4096):
    for kind in('cluster','random'):
     out.append(run(seed,m,vocab,kind));print(seed,m,vocab,kind,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
