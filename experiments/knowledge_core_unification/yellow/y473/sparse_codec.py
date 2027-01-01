"""Conservative real positive-afferent branch selection.
Never invent missing physical branches: logical slot maps carry explicit actual
branch index; full declared factual coordinates remain mandatory.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,schedule as base_schedule,PacketPin
from experiments.knowledge_core_unification.yellow.y451.event import opportunities,branch_increment
from experiments.knowledge_core_unification.yellow.y437.audit import unpack
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt,digest

def _hash(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def valid(tree):
 w=tree.w_syn.detach().cpu().double().numpy();m=tree.mask.detach().cpu().numpy()
 if w.shape!=(tree.k,tree.d) or m.shape!=(tree.d,) or not np.isfinite(w).all():raise ValueError('native branch geometry mismatch')
 a=[]
 for b in range(tree.k):
  idx=np.flatnonzero(m==b)
  if len(idx):
   j=int(idx[np.argmax(w[b,idx])]);g=float(w[b,j])
   if g>1e-6:a.append((int(b),j,g))
 return tuple(sorted(a,key=lambda r:(-r[2],r[0])))

@dataclass(frozen=True)
class SparseCodec:
 positions:tuple;actual_branches:tuple;electrodes:tuple;gains:tuple;width:int;physical_k:int;k:int;tree_sha:str;map_sha:str
 @classmethod
 def fit(cls,tree,positions,k):
  pos=tuple(positions);a=valid(tree)
  if not pos or len(set(pos))!=len(pos) or any(type(p) is not int or not 0<=p<128 for p in pos) or type(k) is not int or not 3<=k<=len(a):raise ValueError('insufficient actual positive branch capacity')
  kept=tuple(sorted(a[:k]));b,e,g=tuple(zip(*kept));tree_sha=BranchCodec.pin(tree);pin=_hash([pos,b,e,g,tree.d,tree.k,k,tree_sha]);return cls(pos,b,e,g,tree.d,tree.k,k,tree_sha,pin)
 @property
 def logical(self):return BranchCodec(self.positions,self.electrodes,self.gains,self.width,self.k,self.map_sha)
 def verify(self,tree):
  if self!=type(self).fit(tree,self.positions,self.k):raise ValueError('stale or forged sparse physical map')
 @property
 def ticks(self):return math.ceil(len(self.positions)/self.k)

def pair(trees,positions):
 if len(trees)!=2 or len(positions)!=2:raise ValueError('two physical columns required')
 k=min(len(valid(t)) for t in trees)
 return tuple(SparseCodec.fit(t,p,k) for t,p in zip(trees,positions,strict=True))

@dataclass(frozen=True)
class SparsePlan:
 codecs:tuple;temporal:object;physical_opportunities:tuple;map_sha:str
 @property
 def ticks(self):return self.temporal.ticks
 def verify(self,trees):
  for c,t in zip(self.codecs,trees,strict=True):c.verify(t)
  if self!=make_plan(self.codecs,trees,np.asarray(self.physical_opportunities)):raise ValueError('altered sparse physical plan')

def make_plan(codecs,trees,physical):
 if len(codecs)!=2 or len(trees)!=2:raise ValueError('two physical columns')
 for c,t in zip(codecs,trees,strict=True):c.verify(t)
 p=np.asarray(physical);assert p.dtype==bool and p.ndim==3 and p.shape[1]==2 and all(c.physical_k==p.shape[2] for c in codecs)
 logical=np.stack([p[:,z,list(c.actual_branches)] for z,c in enumerate(codecs)],axis=1);mp=plan(tuple(c.logical for c in codecs),logical,support_version='Y473-sparse-positive-native-branches',method='facet',min_active_facets=4);ph=tuple(tuple(tuple(map(bool,b)) for b in t) for t in p);return SparsePlan(tuple(codecs),mp,ph,_hash([mp.map_sha,ph,[c.map_sha for c in codecs]]))

def schedule(mp,trees,qualified,memory,pin,dose,*,mode='temporal'):
 mp.verify(trees);return base_schedule(mp.temporal,qualified,memory,pin=pin,dose=dose,actual_opportunities=np.asarray(mp.temporal.opportunities),mode=mode)

def admit(mp,trees,q,m,pin,run,max_error=1e-4):
 mp.verify(trees);pin.verify(q,m);packet=q.validate(m)
 if not 0<max_error<=1e-3 or run.get('source')!=packet.source_pin or run.get('field_sha')!=packet.h_sha or tuple(run.get('source_address',()))!=q.address or not run.get('complete'):raise ValueError('invalid native source receipt')
 frames=run['frames'];rows=run['rows'];n=len(frames);ticks=[f['tick'] for f in frames]
 if n!=mp.ticks or run['physical_ticks']!=n or len(rows)!=2 or any(len(z)!=n for z in rows) or any(b!=a+1 for a,b in zip(ticks,ticks[1:])):raise ValueError('incomplete physical window')
 op=opportunities(frames,mp.codecs[0].physical_k);v=np.zeros((2,128),float);seen=np.zeros_like(v,dtype=bool);slots=0;observed=0;scale=run['scale']
 if not math.isfinite(scale) or scale<=0:raise ValueError('invalid actual scale')
 for z,c in enumerate(mp.codecs):
  mask=np.zeros((n,c.width),bool);cache={}
  for p,t,b in mp.temporal.assignments[z]:mask[t,c.electrodes[b]]=True
  for t,r in enumerate(rows[z]):
   if r['index']!=t or tuple(r['tick'])!=(ticks[t],ticks[t]):raise ValueError('actual branch clock mismatch')
   d=unpack(r['delivered']).reshape(-1);e=unpack(r['realized']).reshape(-1)
   if d.shape!=(c.width,) or e.shape!=d.shape or np.any(d[~mask[t]]!=0) or not np.array_equal(d,e):raise ValueError('unassigned or unequal realized drive')
  for p,t,b in mp.temporal.assignments[z]:
   slots+=1;actual=c.actual_branches[b]
   if not op[t,z,actual]:continue
   observed+=1
   if t not in cache:cache[t]=branch_increment(trees[z],rows[z][t])
   v[z,p]=cache[t][actual]/scale;seen[z,p]=True
 source=packet.h().reshape(2,128);positive=source>0;er=float(np.max(abs(v-source)));count=int(np.count_nonzero(seen&positive));required=int(positive.sum());native=digest([run['source'],run['field_sha'],run['scale'],frames,rows]);events=tuple(map(int,np.flatnonzero(op.any(axis=(1,2)))));pin.verify(q,m)
 status='qualified_observation';reason='complete_current_event_geometry'
 if slots!=observed:status='refused';reason='missing_current_own_zone_event'
 elif er>max_error:status='refused';reason='factual_resonance_mismatch'
 return Receipt(status,reason,packet.source_pin,q.generation,mp.map_sha,packet.h_sha,native,observed,slots,count,required,er,None if status=='refused' else v.astype('<f8').tobytes(),events)
