"""Y446 gain allocation on Y451/Y436 actual event-aligned source-free slots.
Full factual coordinate inventory, exact dyadic mass per slot, no extra ticks.
"""
from fractions import Fraction
import numpy as np
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import TemporalMap,PacketPin,_validate_map
from experiments.knowledge_core_unification.yellow.y446.weighted import allocate,EXP
from experiments.knowledge_core_unification.yellow.y451.event import opportunities,branch_increment


def schedule_event(mapping,qualified,memory,pin,g,anchor_op,dose=.9,*,sham=False,neutral_first=True):
 if type(mapping) is not TemporalMap or type(pin) is not PacketPin:raise ValueError('actual complete temporal/source pin required')
 pin.verify(qualified,memory);packet=qualified.validate(memory);before=packet.payload
 gg=np.asarray(g,dtype=float);f=packet.h().reshape(2,128)
 if gg.shape!=(8,) or not np.isfinite(gg).all() or np.any(gg<0) or abs(gg.sum()-1)>1e-12 or not np.isfinite(dose) or not 0<dose<=1:raise ValueError('invalid fixed gain/dose')
 _validate_map(mapping);mapping.verify_opportunities(anchor_op);T=mapping.ticks
 if mapping.min_active_facets and int(np.count_nonzero(np.any(f.reshape(64,4)>0,axis=1)))<mapping.min_active_facets:raise ValueError('insufficient factual facet support for fixed map')
 if type(neutral_first) is not bool or T!=8 or neutral_first and any(t==0 for rows in mapping.assignments for p,t,b in rows):raise ValueError('fixed eight-slot horizon/declared neutral first policy required')
 raw=[];weighted=[];assigned=[]
 for z,(rows,c) in enumerate(zip(mapping.assignments,mapping.codecs)):
  a=np.zeros((T,c.k));w=np.zeros_like(a);mask=np.zeros(128,bool);slots=[[] for _ in range(T)]
  for p,t,b in rows:
   if mask[p] or b in slots[t]:raise ValueError('duplicate factual coordinate or branch slot')
   mask[p]=True;slots[t].append(b);v=f[z,p];gain=gg[(z*128+p)//32]
   if v>0 and gain<=0:raise ValueError('partial g field support')
   a[t,b]=v/c.gains[b];w[t,b]=a[t,b]*gain
  if np.any(f[z,~mask]>0):raise ValueError('partial temporal field support')
  raw.append(a);weighted.append(w);assigned.append(slots)
 total=sum(float(a.sum()) for a in raw)
 if not total>0:raise ValueError('empty field')
 ds=[];sc=[];units=[]
 for z,c in enumerate(mapping.codecs):
  d=np.zeros((T,c.width),dtype='f4');s=[];u=[]
  for t in range(T):
   a,w=raw[z][t],weighted[z][t];target=int(round(dose*a.sum()/total*2**EXP))
   b=allocate(w,target);s.append((target/2**EXP)/w.sum() if target else 1.);u.append(target)
   if sham:
    ids=sorted(assigned[z][t]);b[ids]=np.roll(b[ids],1)
   d[t,list(c.electrodes)]=b.astype('f4')/2**EXP
   if sum(Fraction(float(v)) for v in d[t])!=Fraction(target,2**EXP):raise ValueError('unrepresentable exact slot mass')
  ds.append(d);sc.append(tuple(s));units.append(tuple(u))
 if neutral_first and any(np.any(v[0]) for v in ds):raise ValueError('nonzero neutral first slot')
 pin.verify(qualified,memory)
 if qualified.validate(memory).payload!=before:raise ValueError('factual packet changed')
 return ds,tuple(sc),tuple(units)


def recover_event(mapping,trees,rows,frames,scales,g,field):
 """Forensic inverse uses only **observed** own-column spike and Mesh winner slots.
 Missing event leaves positive support absent, never inferred from plan/drive.
 """
 gg=np.asarray(g,dtype=float);f=np.asarray(field,dtype=float);T=mapping.ticks
 if f.shape!=(2,128) or gg.shape!=(8,) or len(frames)!=T or len(rows)!=2 or any(len(z)!=T for z in rows):raise ValueError('mandatory observed window required')
 _validate_map(mapping);mapping.verify_trees(trees);op=opportunities(frames,trees[0].k);v=np.zeros_like(f);seen=np.zeros_like(f,dtype=bool);qualified=slots=0;zero_gain_residual=0.
 for z,assignments in enumerate(mapping.assignments):
  cache={}
  for p,t,b in assignments:
   slots+=1
   if not op[t,z,b]:continue
   qualified+=1
   if t not in cache:cache[t]=branch_increment(trees[z],rows[z][t])
   gain=gg[(z*128+p)//32];scale=scales[z][t];raw=float(cache[t][b])
   if gain<=0:
    if f[z,p]>0:raise ValueError('omitted positive factual support')
    zero_gain_residual=max(zero_gain_residual,abs(raw));continue
   if not np.isfinite(scale) or scale<=0:raise ValueError('invalid fixed inverse scale')
   v[z,p]=raw/(gain*scale);seen[z,p]=True
 return dict(qualified_slots=qualified,total_slots=slots,observed_support=int(np.count_nonzero(seen&(f>0))),required_support=int(np.count_nonzero(f>0)),event_complete=bool(np.all(seen[f>0])),event_error=float(np.max(abs(v-f))),zero_gain_residual=zero_gain_residual,actual_event_mask=op.tolist())
