"""Fresh arbitrary-weight score proof and stronger packed exact flat baseline."""
import json,math,time,tracemalloc,statistics
from pathlib import Path
import numpy as np
from source30strict import *
from deep30strict import *
from canonical30 import scores_canonical
from carrier29 import CarrierAdapter
from public29 import Flat
from bench29 import theta,prof
def exact_fsum(p):
 a=p.a;out=[]
 for i,pair in enumerate(a.A):
  for j,ob in enumerate(a.O):
   z=math.fsum(float(x)*float(v) for x,v in zip(pair[p.ix]*ob[p.ix],p.y));out.append(z+p.pair_side[i]+p.obj_side[j])
 return np.round(np.array(out),12)
def peak(fn):
 tracemalloc.start();v=fn();_,p=tracemalloc.get_traced_memory();tracemalloc.stop();return v,p
def run(seed,mode):
 w=build(seed,mode);a=CarrierAdapter(w,theta());f=Flat(a);packed=(a.A[:,None,:]*a.O[None,:,:]).reshape(-1,a.access_width).astype(np.int8);rng=np.random.default_rng(seed+999101);qs=panel(w);rows=[];other=[]
 for i in range(48):
  q=qs['clean'][i%w['depth']];y=rng.uniform(-1,1,w['width'])
  if i%4==0:y=np.sign(y)
  if i%4==1:y*=np.power(10.,rng.uniform(-12,0,w['width']))
  if i%4==2:y=np.round(y,3)
  if i%4==3:y=np.sign(y)*rng.choice((.2,.7,1.),w['width'])
  y[rng.random(w['width'])<.1+.2*(i%4)]=0
  cue=FactorCue(q.width,tuple(map(float,y)),q.markers,q.content);p=prepare(a,cue);x,ns=prof(lambda:scores_canonical(p));v,vns=prof(lambda:scores_canonical(p,f.full));z,zns=prof(lambda:scores_canonical(p,packed));ref=exact_fsum(p)
  require(np.array_equal(x,v) and np.array_equal(x,z) and np.array_equal(x,ref),'canonical complete score differs from exact fsum')
  rows.append(dict(index=i,products=p.total(),score_sha=sha(tuple(map(float,x))),factor_ns=ns,flat_float_ns=vns,flat_int8_ns=zns))
 for k,v in qs.items():
  q=PathCue(v);g,gn=prof(lambda:graph_strict(a,q));r=dp_strict(g)[0];wire=frame_strict(a,q,g,r);d=Direct(a);fg,fgn=prof(lambda:graph_strict(a,q,packed,d.route));fw=frame_strict(a,q,fg,enum_strict(fg)[0]);require(wire==fw,'packed full exact source path mismatch');pk1=pk2=None
  if k in ('role_mix','continuity_mix'):
   _,pk1=peak(lambda:graph_strict(a,q));_,pk2=peak(lambda:graph_strict(a,q,packed,d.route))
  other.append(dict(kind=k,status=r['status'],count=r['count'],sha=sha256(wire).hexdigest(),factor_graph_ns=gn,packed_flat_graph_ns=fgn,factor_peak_B=pk1,packed_peak_B=pk2))
 return dict(seed=seed,mode=mode,score_rows=rows,path_rows=other,factor_matrix_B=a.A.nbytes+a.O.nbytes,flat_float_B=f.full.nbytes,flat_packed_B=packed.nbytes)
if __name__=='__main__':
 for seed,mode in zip((80201,80203,80209),('persistent','flat','raw')):
  v=run(seed,mode);Path(f'numeric-{seed}.json').write_text(json.dumps(v,indent=1));print(seed,'score cases',len(v['score_rows']),'path cases',len(v['path_rows']),'factor/flat8',v['factor_matrix_B'],v['flat_packed_B'],flush=True)
