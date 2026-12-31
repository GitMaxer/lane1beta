import json,sys,time,collections
from pathlib import Path
import numpy as np
from shift_equivariant_sequence import SequenceSketch,edit_distances
from osc_recognition import rng
POS=(5,13,20);MODES=('edit','typed_edit','r1','r3','typed_r1','mixed25','mixed50')
def unit(x):return x/max(1e-12,float(np.linalg.norm(x)))
class Mixed:
 def __init__(self,seed,alpha):self.ctx=SequenceSketch(seed,512,256,1);self.seed=seed;self.alpha=alpha
 def field(self,fs):
  z=np.zeros(512,dtype=np.complex64)
  for i,t in enumerate(fs):z+=np.exp(1j*rng(self.seed,'observed-role-field',[i,int(t)]).uniform(-np.pi,np.pi,512)).astype(np.complex64)
  return unit(z)
 def matrix(self,seq,fields):return self.ctx.matrix(seq),np.stack([self.field(f)for f in fields])
 def scores(self,m,seq,fields,origin):
  c=self.ctx.normalize(self.ctx.encode(seq,origin));z=np.stack([self.ctx.shift(c,k)for k in range(-3,4)]);return (1-self.alpha)*np.real(m[0].conj()@z.T).max(axis=1)+self.alpha*np.real(m[1].conj()@self.field(fields))
def run(seed,n):
 r=np.random.default_rng(seed);paths=[];fields=[];ordinary=[]
 for family in range(n//8):
  base=r.integers(0,32,24,dtype=np.int16);f0=int(r.integers(16));f1=int(r.integers(4));role=int(r.integers(2))
  for i in range(8):
   x=base.copy();f=(f0+(i//2))%16;g=f1;h=role;fs=(64+f,96+g,128+h);x[list(POS)]=fs;x[23]=int((base[23]+i%2)%32);o=np.delete(x,POS);paths.append(x);ordinary.append(o);fields.append(fs)
 data=np.stack(paths);ordinary=np.stack(ordinary);fields=tuple(fields)
 groups=collections.defaultdict(list)
 for i,f in enumerate(fields):groups[f].append(i)
 r1=SequenceSketch(seed,1024,256,1);r3=SequenceSketch(seed,1024,256,3);fm=(r1.matrix(data),r3.matrix(data));om=r1.matrix(ordinary);a=Mixed(seed,.25);b=Mixed(seed,.5);am=a.matrix(ordinary,fields);bm=b.matrix(ordinary,fields);out={m:[]for m in MODES}
 for ii in r.choice(n,32,replace=False):
  i=int(ii);base=data[i];f=fields[i]
  for kind in('exact','substitute','indel','shift','missing','corrupt'):
   x=ordinary[i].copy();origin=0;observed=f;source_current=True
   if kind=='substitute':p=r.choice(len(x),4,replace=False);x[p]=(x[p]+r.integers(1,32,4))%32
   elif kind=='indel':j=int(r.integers(len(x)));x=np.delete(x,j);k=int(r.integers(len(x)+1));x=np.insert(x,k,int(r.integers(32)))
   elif kind=='shift':origin=int(r.choice([-3,-2,2,3]))
   elif kind=='missing':observed=None;source_current=False
   elif kind=='corrupt':observed=(64+((f[0]-64+1)%16),f[1],f[2]);source_current=False
   # Reinsert observed typed positions into source order when present. Source-current
   # flag is an independent fixture proof, not a feature from true answer.
   full=x.copy()
   if observed is not None:
    for pos,val in zip(POS,observed):full=np.insert(full,pos,val)
   for mode in MODES:
    t=time.perf_counter();allowed=np.array(groups.get(observed,[]),dtype=np.int64)if observed is not None and source_current else np.empty(0,dtype=np.int64);top=[]
    if mode.startswith('typed_') and not len(allowed):pass
    else:
     if mode=='edit':z=-edit_distances(data,full);ix=np.arange(n)
     elif mode=='typed_edit':z=-edit_distances(ordinary[allowed],x);ix=allowed
     elif mode=='r1':z=r1.scores(fm[0],full,origin);ix=np.arange(n)
     elif mode=='r3':z=r3.scores(fm[1],full,origin);ix=np.arange(n)
     elif mode=='typed_r1':z=r1.scores(om[allowed],x,origin);ix=allowed
     elif mode.startswith('mixed'):
      if observed is None:continue
      z=(a if mode=='mixed25'else b).scores(am if mode=='mixed25'else bm,x,observed,origin);ix=np.arange(n)
     top=list(map(int,ix[np.argsort(-z,kind='stable')[:5]]))
    out[mode].append(dict(kind=kind,top1=bool(top and top[0]==i),top5=i in top,wrong_field=bool(top and fields[top[0]]!=f),unqualified=not bool(top),candidate_size=int(len(allowed))if mode.startswith('typed_')else n,seconds=time.perf_counter()-t))
 return dict(seed=seed,n=n,source_bytes=data.nbytes,stored_sketch_bytes=n*1024*8,field_groups=len(groups),results=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[]
 for seed in(9391,9393,9397,9399):
  for n in(512,2048):
   r.append(run(seed,n));print(seed,n,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
