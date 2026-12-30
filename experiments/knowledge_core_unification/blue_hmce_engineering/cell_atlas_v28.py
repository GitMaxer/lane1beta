"""V28: independently qualified local A/B support-cell lifecycle, source-only.
Append-only identity/schema stays in V25; this module adds a bounded atlas of
learnable local relation operators with separate suspension/reactivation.
No native q mutation, no target/token/teacher API, no native owner.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import defaultdict
from itertools import product
import copy,math
import numpy as np
from expandable_property_chart_v25 import ExpandableChart,FAMILIES,A_DIM,label_of
from bridge_lifecycle_v21 import CONTEXTS
from typed_geometry import require,canon,sha

DIRECTIONS=('A_to_B','B_to_A')
@dataclass(frozen=True)
class Cell:
    value: str|int|None=None
    state: str='UNQUALIFIED'
    pending: str|int|None=None
    window: int=-1
    failures: int=0
    evidence: tuple=()

class CellAtlas:
    """One independent operator cell per (family, direction, context, coordinate).
    FIT chooses the local value. CAL verifies specific current independent
    sources. Two consecutive independent windows are necessary to activate.
    Contradiction immediately suspends; second explicit conflict drops.
    Missing support never invents or confirms a relation. Old coordinate
    assignments and initial coefficient values are retained in V25 archive.
    """
    def __init__(self, schema:ExpandableChart):
        require(type(schema)is ExpandableChart and not schema._windows,'fresh exact V25 schema');self.schema=schema;self.cells={};self.first={};self.events=[];self._pins=(schema.registry.digest,schema.config.digest)
    def _check(self):require((self.schema.registry.digest,self.schema.config.digest)==self._pins,'immutable registry/config')
    @staticmethod
    def _record(m,f,d):
        # Only exact integer basis observations authorize a cell. Continuous
        # between-bin evaluation is possible only when both neighbors agree.
        if m.mass!=int(m.mass):return None
        b=int(m.mass);l=label_of(m,f);return (b,l)if d=='A_to_B'else(l,b)
    def _groups(self,rows,f,d,c):
        out=defaultdict(lambda:{'fit':defaultdict(set),'cal':defaultdict(set)})
        for m in rows:
            if m.situation!=c:continue
            z=self._record(m,f,d)
            if z is None:continue
            k,v=z;out[k][m.split][v].add(m.group)
        return out
    @staticmethod
    def _evidence(group):
        # One deterministic mapping; complete pair groups both FIT and CAL.
        fit,cal=group['fit'],group['cal'];constraint=set(fit)|set(cal)
        value=next(iter(fit))if len(fit)==1 else None
        qualifies=value is not None and set(cal)=={value}and len(fit[value])==len(cal[value])==2
        receipt=tuple((s,tuple(sorted(((str(v),tuple(sorted(g)))for v,g in group[s].items()))))for s in ('fit','cal'))
        return value if qualifies else None,constraint,receipt
    def observe(self,rows,w):
        self._check();candidate=copy.deepcopy(self);r=candidate._admit(tuple(rows),w);self.__dict__=candidate.__dict__;return copy.deepcopy(r)
    def _admit(self,rows,w):
        sr=self.schema.observe(rows,w);ms=self.schema._windows[w];changes=[]
        for f,d,c in product(FAMILIES,DIRECTIONS,CONTEXTS):
            cur=self._groups(ms,f,d,c)
            coords=range(A_DIM)if d=='A_to_B'else self.schema._slots[f]
            for k in coords:
                key=(f,d,c,k);old=self.cells.get(key,Cell());group=cur.get(k,{'fit':{},'cal':{}});v,observed,e=self._evidence(group)
                # B schema activation is independent. A cell cannot learn a
                # label which has not yet been allocated from two windows.
                if d=='A_to_B' and v not in self.schema._slots[f]:v=None
                # A confirmed value may first become eligible only on the
                # same window that allocated its label. Re-evaluate the exact
                # predecessor evidence from immutable observed FIT/CAL.
                prior=None
                if w>0:
                    pg=self._groups(self.schema._windows[w-1],f,d,c).get(k,{'fit':{},'cal':{}});prior,_,_=self._evidence(pg)
                conflict=old.value is not None and any(x!=old.value for x in observed)
                state=old.state;value=old.value;failure=old.failures
                if conflict:
                    failure+=1;state='DROPPED' if failure>=2 else 'SUSPENDED'
                    if state=='DROPPED':value=None
                elif old.state=='ACTIVE' and v==old.value:
                    failure=0;state='ACTIVE'
                elif old.state=='ACTIVE' and not observed:
                    state='SUSPENDED' # no current evidence, do not claim freshness
                elif old.state=='ACTIVE' and v!=old.value:
                    state='SUSPENDED' # incomplete support but not contradiction
                if v is not None and prior==v:
                    # No update on conflicting current evidence: by definition
                    # _evidence requires singleton FIT and CAL agreement.
                    state='ACTIVE';value=v;failure=0;self.first.setdefault(key,v)
                elif value is None and state not in ('DROPPED','SUSPENDED'):
                    state='PENDING' if v is not None else 'UNQUALIFIED'
                new=Cell(value,state,v,w,failure,e)
                if new!=old:self.cells[key]=new;changes.append(dict(key=list(key),before=asdict(old),after=asdict(new),previous_qualified=prior,current_qualified=v,explicit_conflict=conflict))
        # Dense matched reserve includes both contexts; each learned value is
        # represented as support-cell subset of that same full operator shape.
        require(self.capacity()['active_cells']<=self.capacity()['dense_reserved_coefficients'],'bounded cell operator storage')
        out=dict(window=w,schema=sr,changes=changes,capacity=self.capacity(),native_updates=0);self.events.append(out);return out
    def capacity(self):
        cap=2*len(FAMILIES)*len(CONTEXTS)*self.schema.config.max_labels*A_DIM
        active=sum(x.state=='ACTIVE' for x in self.cells.values());return dict(dense_reserved_coefficients=cap,active_cells=active,allocated_cells=len(self.cells),archive_cells=len(self.first),native64=64,internal_schema=self.schema.capacity())
    @staticmethod
    def _input(m,f,d):return m.mass if d=='A_to_B'else label_of(m,f)
    def _cell(self,f,d,c,k,policy,dense):
        key=(f,d,c,k)
        if policy=='dense':return dense.get(key)
        if policy=='fixed':return self.first.get(key)
        valid=self.cells.get(key,Cell());return valid.value if valid.state=='ACTIVE'else None
    def _predict(self,m,f,d,policy,dense):
        k=self._input(m,f,d);c=m.situation
        if d=='B_to_A':return self._cell(f,d,c,k,policy,dense)
        a,b=int(math.floor(k)),int(math.ceil(k));x=self._cell(f,d,c,a,policy,dense);y=self._cell(f,d,c,b,policy,dense)
        return x if x is not None and x==y else None
    def _dense(self,w):
        # Matched capacity dense categorical refit, FIT only and deterministic
        # ties, no abstentions when any historical FIT supports that cell.
        out={}
        for f,d,c in product(FAMILIES,DIRECTIONS,CONTEXTS):
            cur=self._groups(tuple(m for wi in range(max(0,w-1),w+1)for m in self.schema._windows[wi]),f,d,c)
            for k,g in cur.items():
                fit=g['fit'];opts=sorted(fit,key=lambda v:(-len(fit[v]),str(v)))
                if opts and ((d=='A_to_B' and opts[0] in self.schema._slots[f])or(d=='B_to_A' and k in self.schema._slots[f])):out[f,d,c,k]=opts[0]
        return out
    def snapshot(self):
        self._check();d=dict(schema=self.schema.snapshot()['sha256'],cells=[(list(k),asdict(v))for k,v in sorted(self.cells.items(),key=lambda x:repr(x[0]))],first=[(list(k),v)for k,v in sorted(self.first.items(),key=lambda x:repr(x[0]))],event_hashes=[sha(canon(x))for x in self.events],capacity=self.capacity());return dict(d,sha256=sha(canon(d)))
    def diagnostic(self,rows,q):
        before=self.snapshot()['sha256'];base=self.schema.diagnostic(rows,q);w=max(self.schema._windows);_,ms=self.schema._prepare(rows,w,('heldout',),False);dense=self._dense(w);report={}
        for f,d in product(FAMILIES,DIRECTIONS):
            report[f+':'+d]={}
            for p in ('adaptive','fixed','dense'):
                obs=[]
                for m in ms:
                    y=label_of(m,f)if d=='A_to_B'else m.mass;pval=self._predict(m,f,d,p,dense);ok=pval==y if d=='A_to_B'else pval is not None and abs(pval-y)<=1
                    obs.append(dict(source=m.digest,group=list(m.group),context=m.situation,actual=y,observed_input=self._input(m,f,d),prediction=pval,correct=bool(ok)))
                report[f+':'+d][p]=dict(n=len(obs),covered=sum(x['prediction']is not None for x in obs),correct=sum(x['correct']for x in obs),wrong=sum(x['prediction']is not None and not x['correct']for x in obs),rows=obs)
        require(self.snapshot()['sha256']==before and base['native_vector_sha']==sha(np.asarray(q).tobytes()),'exact read-only/pass-through diagnostic')
        return dict(window=w,native_vector_sha=base['native_vector_sha'],state=before,metrics=report,baseline_v25=base['metrics'],native_updates=0,release_permitted=False)
