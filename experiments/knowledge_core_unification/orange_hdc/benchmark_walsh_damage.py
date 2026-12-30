import os,sys,time,json,collections
from pathlib import Path
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from bent_walsh import make
from source_key_capacity import address,commitment

def direct(x,mask,i,m,v):
 a=x[i::m];keep=~mask[i::m];z=a[keep].astype(np.int32);z=z[(0<=z)&(z<v)]
 if not len(z):return None,False
 n=collections.Counter(map(int,z));rank=n.most_common(2);tie=len(rank)>1 and rank[0][1]==rank[1][1];return (None if tie else rank[0][0]),tie

def hdc(f,b,x,key):
 z=f.scores(b,key.astype(np.int32)*x.astype(np.int32));i=int(z.argmax());tie=np.count_nonzero(z==z[i])!=1;return (None if tie else i),tie

def run(seed,f):
 d=4096;v=50257;r=np.random.default_rng(seed);books={'walsh':WalshBook(seed,d,v),'bent':make(seed,d,v)[0]};out=[]
 for m in(64,128):
  paths=[(i//16,i%16,seed)for i in range(m)];keys=np.stack([address(seed,x,d)for x in paths]);stats={}
  for trial in range(4):
   vals=r.integers(0,v,m,dtype=np.int32);ids=r.choice(m,32,replace=False);words={k:np.sum(keys*b.rows(vals),axis=0,dtype=np.int32).astype(np.int16)for k,b in books.items()};# direct pointer 0..50256 fits uint16, exact corruption shares bit patterns
   replicas=np.tile(vals,d//m).astype(np.uint16);single=vals.astype(np.uint16);assert len(replicas)==d
   for damage in('none','random_erase','block_erase','replace_bits'):
    for frac in((0.,)if damage=='none'else(.1,.25,.5,.75)):
     n=int(frac*d);pos=(np.arange(n)+r.integers(0,d))%d if damage=='block_erase'else r.choice(d,n,replace=False);mask=np.zeros(d,dtype=bool);mask[pos]=True;corrupt=r.integers(0,65536,n,dtype=np.uint16);erase=mask if damage.endswith('erase')else np.zeros(d,dtype=bool)
     direct_cells=replicas.copy();one=single.copy();one_mask=erase[:m];traces={k:x.copy()for k,x in words.items()}
     if damage=='replace_bits':
      direct_cells[pos]=corrupt;hit=pos<m;one[pos[hit]]=corrupt[hit];
      for x in traces.values():x[pos]=corrupt.view(np.int16)
     elif damage.endswith('erase'):
      for x in traces.values():x[pos]=0
     for mode in('walsh','bent','direct_replicated','direct_single'):
      key0=(m,damage,frac,mode);s=stats.setdefault(key0,dict(queries=0,verified=0,ties=0,wrong_verified=0,gross_wrong=0,seconds=0.))
      for i0 in ids:
       i=int(i0);t=time.perf_counter()
       if mode in books:p,tie=hdc(f,books[mode],traces[mode],keys[i])
       elif mode=='direct_replicated':p,tie=direct(direct_cells,erase,i,m,v)
       else:p,tie=(None,False)if one_mask[i] or one[i]>=v else(int(one[i]),False)
       s['seconds']+=time.perf_counter()-t;s['queries']+=1;s['ties']+=tie;s['gross_wrong']+=p is not None and p!=vals[i];ok=p is not None and commitment(paths[i],0,p)==commitment(paths[i],0,int(vals[i]));s['verified']+=ok;s['wrong_verified']+=ok and p!=vals[i]
  for (m,damage,frac,mode),s in stats.items():assert s['wrong_verified']==0;out.append(dict(m=m,damage=damage,frac=frac,mode=mode,cells=m if mode=='direct_single'else d,**{k:(float(v)if k=='seconds'else int(v))for k,v in s.items()}))
 return dict(seed=seed,rows=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[];f=FastWalsh(os.environ['ORANGE_WALSH_BINARY'])
 for seed in(9491,9493,9497,9499):
  out.append(run(seed,f));print(seed,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
