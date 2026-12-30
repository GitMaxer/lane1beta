import os,sys,json,time
from pathlib import Path
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from source_key_capacity import address,commitment
from counter_lattice import read_view,invalid

def run(seed,f):
 d=4096;v=50257;r=np.random.default_rng(seed);book=WalshBook(seed,d,v);out=[]
 for m in(64,128):
  paths=[(i//16,i%16,seed)for i in range(m)];keys=np.stack([address(seed,x,d)for x in paths]);stats={}
  for trial in range(4):
   vals=r.integers(0,v,m);ids=r.choice(m,32,replace=False);trace=np.sum(keys*book.rows(vals),axis=0,dtype=np.int32).astype(np.int16);assert not invalid(trace,m).any()
   for kind in('healthy','random16','plausible'):
    for frac in((0.,)if kind=='healthy'else(.1,.25,.5)):
     n=int(frac*d);pos=r.choice(d,n,replace=False);bad=np.zeros(d,dtype=bool);bad[pos]=True;x=trace.copy()
     if kind=='random16':x[pos]=r.integers(-32768,32768,n,dtype=np.int16)
     if kind=='plausible':x[pos]=(2*r.integers(0,m+1,n)-m).astype(np.int16)
     actual=x!=trace;oracle=x.copy();oracle[actual]=0;rangev,rm=read_view(x,m,False);full,fm=read_view(x,m,True)
     for mode,q,det in(('raw',x,np.zeros(d,dtype=bool)),('range',rangev,rm),('lattice',full,fm),('oracle',oracle,actual)):
      z=stats.setdefault((kind,frac,mode),dict(tp=0,fp=0,actual_damage=0,queries=0,verified=0,wrong_verified=0,ties=0))
      z['tp']+=int((det&actual).sum());z['fp']+=int((det&~actual).sum());z['actual_damage']+=int(actual.sum())
      for i0 in ids:
       i=int(i0);scores=f.scores(book,keys[i].astype(np.int32)*q.astype(np.int32));p=int(scores.argmax());tie=np.count_nonzero(scores==scores[p])!=1;ok=not tie and commitment(paths[i],0,p)==commitment(paths[i],0,int(vals[i]));z['queries']+=1;z['verified']+=int(ok);z['wrong_verified']+=int(ok and p!=vals[i]);z['ties']+=int(tie)
   assert not invalid(trace,m).any()
  for (kind,frac,mode),z in stats.items():assert z['wrong_verified']==0;out.append(dict(m=m,kind=kind,frac=frac,mode=mode,**z))
 return dict(seed=seed,rows=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[];f=FastWalsh(os.environ['ORANGE_WALSH_BINARY'])
 for seed in(9511,9513,9517,9519):
  out.append(run(seed,f));print(seed,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
