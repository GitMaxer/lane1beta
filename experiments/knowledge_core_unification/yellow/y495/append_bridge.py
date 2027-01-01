"""Append-only continuous field-to-chart operator, detached qualification.
Rank-one update preserves previously declared field trajectories in numerical
span and keeps all previous factor bytes and chart codes immutable. No native
field receipt fabricated; physical trajectory evidence must be separately owned.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import json,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y464.append_chart import AppendChart,requalify

def _hash(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def blob(v):return np.asarray(v,dtype='<f8').tobytes()
def ar(b,n):
 a=np.frombuffer(b,dtype='<f8');assert a.shape==(n,) and np.isfinite(a).all();return a

def prefix(chart):return tuple((e.address,e.fact_sha,e.qualified.packet.source_pin,sha256(e.code64).hexdigest()) for e in chart.entries)
@dataclass(frozen=True)
class Factor:
 dual:bytes;correction:bytes
@dataclass(frozen=True)
class Protected:
 vector:bytes;provenance:str;kind:str
 @classmethod
 def capture(cls,x,provenance,kind='synthetic_stress'):
  a=np.asarray(x,float);assert a.shape==(256,) and np.isfinite(a).all() and isinstance(provenance,str) and provenance and kind in ('authoritative_field','synthetic_stress','detached_observed_numeric');return cls(blob(a),provenance,kind)
@dataclass(frozen=True)
class AppendBridge:
 owner:str;generation:str;chart_sha:str;entries:tuple;factors:tuple;protected:tuple;identity:str;owner_ref:object=field(default=None,repr=False,compare=False)
 def apply(self,x):
  a=np.asarray(x,float);assert a.shape==(256,) and np.isfinite(a).all();z=np.zeros(64,float)
  for f in self.factors:z+=ar(f.correction,64)*float(ar(f.dual,256)@a)
  return z
 def matrix(self):return sum((np.outer(ar(f.correction,64),ar(f.dual,256)) for f in self.factors),np.zeros((64,256)))
 def digest(self):return _hash([self.owner,self.generation,self.chart_sha,self.entries,[(sha256(f.dual).hexdigest(),sha256(f.correction).hexdigest()) for f in self.factors],[(sha256(p.vector).hexdigest(),p.provenance,p.kind) for p in self.protected]])

def _new(chart,factors,protected):
 from dataclasses import replace
 b=AppendBridge(chart.owner,chart.generation,chart.map_sha,prefix(chart),tuple(factors),tuple(protected),'',chart.owner_ref);return replace(b,identity=b.digest())

def start(chart,core,lex,memory):
 if type(chart) is not AppendChart or len(chart.entries)!=0 or requalify(chart,core,lex,memory)!=chart:raise ValueError('empty current typed chart')
 return _new(chart,(),())

def extend(old,chart,core,lex,memory,*,extra_protected=(),floor=1e-8,max_operator=1000.):
 """One actual chart entry. Preserve stored factor bytes; constraints are old
 authoritative fields + explicit existing trajectories. Never silently omit
 dependent required fields or certify exact physical observation from noise.
 """
 if type(old) is not AppendBridge or old.identity!=old.digest() or type(chart) is not AppendChart or requalify(chart,core,lex,memory)!=chart or old.owner!=chart.owner or old.owner_ref is not chart.owner_ref or chart.owner_ref is not memory.owner or len(chart.entries)!=len(old.entries)+1 or prefix(chart)[:-1]!=old.entries:raise ValueError('invalid current typed append bridge')
 if not 1e-12<=floor<=1e-3 or not math.isfinite(max_operator) or max_operator<=0:raise ValueError('bounded rank/conditioning guard')
 if len(old.factors)!=len(old.entries):raise ValueError('old factor inventory mismatch')
 extra=tuple(extra_protected)
 if any(type(r) is not Protected or r.kind=='authoritative_field' for r in extra):raise ValueError('explicit labelled diagnostic trajectory, not arbitrary authoritative fact')
 existing=tuple(old.protected)+extra;old_current=tuple(Protected.capture(e.qualified.packet.h().ravel(),e.fact_sha,'authoritative_field') for e in chart.entries[:-1]);rows=existing+old_current;z=chart.entries[-1];f=z.qualified.packet.h().ravel();q=z.vector();r=f.copy();rank=0
 if rows:
  X=np.stack([ar(v.vector,256) for v in rows]);_,s,Vh=np.linalg.svd(X,full_matrices=False);rank=int((s>s[0]*1e-11).sum());U=Vh[:rank].T;r-=U@(U.T@r);r-=U@(U.T@r)
 n=float(np.linalg.norm(r));fn=float(np.linalg.norm(f))
 if n<=floor*max(fn,1.):raise ValueError('new factual field lies in protected prior span; no safe append')
 denom=float(r@f)
 if denom<=0:raise ValueError('nonpositive residual normalization')
 u=r/denom;delta=q-old.apply(f);F=Factor(blob(u),blob(delta));new=_new(chart,old.factors+(F,),existing+tuple(Protected.capture(e.qualified.packet.h().ravel(),e.fact_sha,'authoritative_field') for e in chart.entries))
 if float(np.linalg.norm(new.matrix(),ord=2))>max_operator:raise ValueError('new operator amplification bound')
 old_drift=max((float(np.max(abs(new.apply(ar(p.vector,256))-old.apply(ar(p.vector,256))))) for p in rows),default=0.)
 factual=max(float(np.max(abs(new.apply(e.qualified.packet.h().ravel())-e.vector()))) for e in chart.entries)
 if old_drift>1e-8 or factual>1e-6:raise ValueError('protected old/current field constraint failed')
 assert new.factors[:-1]==old.factors
 return new,dict(old_factor_bytes_exact=True,old_protected_rows=len(rows),protected_rank=rank,new_residual_norm=n,new_relative_residual=n/max(fn,1e-30),old_output_max_drift=old_drift,current_factual_max_error=factual,operator_spectral_norm=float(np.linalg.norm(new.matrix(),ord=2)))
