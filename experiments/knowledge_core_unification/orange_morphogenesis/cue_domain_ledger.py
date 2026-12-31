"""M131 current-source cue association ledger; set-valued candidates.

A cue may attach only to a witnessed SUPPORT observation already admitted
by the current physical-domain inventory. Query returns a bounded set
with physical and lexical source proofs, not a decoded answer or
execution permission. New owner generation requires explicit refresh;
revoked source associations are removed, stale candidates refuse.
"""
from dataclasses import dataclass,field,astuple,replace
import math
import numpy as np
from .intervention_geometry import _pin
from .physical_domain_inventory import verify
from .local_dendritic_intervention import unit

def _cue(x):
    a=np.asarray(x,float)
    if a.shape!=(64,) or not np.isfinite(a).all() or np.linalg.norm(a)<1e-12:raise ValueError('finite nonzero 64D cue')
    return tuple(map(float,unit(a)))
def _seal(x):object.__setattr__(x,'_seal',x.digest());return x

@dataclass(frozen=True)
class Association:
    source:str
    observation_pin:str
    domain:int
    cue:tuple
    def digest(self):return _pin(('domain-cue-association.v1',astuple(self)))

@dataclass(frozen=True)
class Ledger:
    geometry_pin:str
    inventory_pin:str
    rows:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('domain-cue-ledger.v1',self.geometry_pin,self.inventory_pin,tuple(astuple(v) for v in self.rows)))
    def current(self):return self._seal==self.digest()

@dataclass(frozen=True)
class CandidateSet:
    geometry_pin:str
    inventory_pin:str
    ledger_pin:str
    cue_pin:str
    support:float
    policy:tuple
    candidates:tuple # (domain, mass, field, physical evidence, lexical evidence)
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('domain-cue-candidates.v1',self.geometry_pin,self.inventory_pin,self.ledger_pin,self.cue_pin,self.support,self.policy,self.candidates))

def empty(g,o,*,expected_geometry,expected_owner):
    verify(g,o,expected_geometry,expected_owner);return _seal(Ledger(expected_geometry,expected_owner,()))

def check(g,o,l,gp,op,lp):
    verify(g,o,gp,op)
    if type(l)is not Ledger or not l.current() or l.digest()!=lp or l.geometry_pin!=gp or l.inventory_pin!=op:raise ValueError('stale association ledger')
    inv={v.source:v for v in o.observations}
    if any(v.source not in inv or inv[v.source].digest()!=v.observation_pin or inv[v.source].domain!=v.domain for v in l.rows):raise ValueError('foreign witnessed association')

def attach(g,o,l,source,cue,*,expected_geometry,expected_owner,expected_ledger):
    check(g,o,l,expected_geometry,expected_owner,expected_ledger)
    inv={v.source:v for v in o.observations}
    if source not in inv:raise ValueError('current witnessed source required')
    v=inv[source];a=Association(source,v.digest(),v.domain,_cue(cue))
    if a in l.rows:raise ValueError('duplicate cooccurrence')
    if len(l.rows)>=4096:raise ValueError('bounded cooccurrence inventory')
    return _seal(replace(l,rows=tuple(sorted(l.rows+(a,),key=lambda z:(z.source,z.cue)))))

def refresh(g,old,new,l,*,expected_geometry,expected_old,expected_new,expected_ledger):
    check(g,old,l,expected_geometry,expected_old,expected_ledger);verify(g,new,expected_geometry,expected_new)
    if not set(old.retired)<=set(new.retired):raise ValueError('nonmonotone support generation')
    inv={v.source:v for v in new.observations}
    rows=[]
    for a in l.rows:
        if a.source not in inv:
            if a.source not in new.retired:raise ValueError('unwitnessed removal')
            continue
        if inv[a.source].digest()!=a.observation_pin or inv[a.source].domain!=a.domain:raise ValueError('foreign source replacement')
        rows.append(a)
    return _seal(Ledger(expected_geometry,expected_new,tuple(rows)))

def query(g,o,l,cue,*,expected_geometry,expected_owner,expected_ledger,min_support,temp,max_candidates):
    check(g,o,l,expected_geometry,expected_owner,expected_ledger)
    if not math.isfinite(min_support) or not -1<=min_support<=1 or not math.isfinite(temp) or not .001<=temp<=1 or type(max_candidates)is not int or not 1<=max_candidates<=8:raise ValueError('bounded calibrated candidate policy')
    active={d:o.field(d) for d in set(v.domain for v in l.rows)};active={d:v for d,v in active.items() if v is not None}
    rows=tuple(v for v in l.rows if v.domain in active)
    if not rows:return None
    x=np.asarray(_cue(cue));a=np.stack([v.cue for v in rows]);s=a@x;top=float(np.max(s))
    if top<min_support:return None
    weights=np.exp((s-top)/temp);mass={}
    for v,w in zip(rows,weights):mass[v.domain]=mass.get(v.domain,0.)+float(w)
    total=sum(mass.values());out=[]
    for domain,m in sorted(mass.items(),key=lambda z:(-z[1],z[0])):
        f=active[domain]
        proof=tuple(v.digest() for v in rows if v.domain==domain)
        # Lexical support is current witnessed source only; full physical
        # and lexical proof returned, no fabricated extra domain.
        out.append((domain,m/total,f,o.proof(domain),proof))
        if len(out)==max_candidates:break
    if not out:return None
    return _seal(CandidateSet(expected_geometry,expected_owner,expected_ledger,_pin(tuple(x)),top,(float(min_support),float(temp),max_candidates),tuple(out)))

def requalify(g,o,l,candidate,cue,*,expected_geometry,expected_owner,expected_ledger,expected_candidate,min_support,temp,max_candidates):
    if type(candidate)is not CandidateSet or candidate._seal!=candidate.digest() or candidate.digest()!=expected_candidate or candidate.geometry_pin!=expected_geometry or candidate.inventory_pin!=expected_owner or candidate.ledger_pin!=expected_ledger:return None
    try:q=query(g,o,l,cue,expected_geometry=expected_geometry,expected_owner=expected_owner,expected_ledger=expected_ledger,min_support=min_support,temp=temp,max_candidates=max_candidates)
    except ValueError:return None
    return candidate.candidates if q==candidate else None
