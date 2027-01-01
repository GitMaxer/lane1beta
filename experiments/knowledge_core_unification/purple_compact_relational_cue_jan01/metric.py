"""Role/context-scoped candidate-only cue search. No evidence or writes."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require,name
from ..hkb.lattice import Field
from ..hkb.content_search import distance
from ..hkb.superposition import Slot
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued
from ..purple_compact_walsh_jan01.session import WalshSession

MODES=('scalar','nearest','huber','relative','blend')
PARAMS=dict(weight=.45,delta=.13,min_overlap=3,min_coverage=.5)
def vector(row):
    i,l,p=row
    return i,np.array((l/63.,*p),dtype=float)
def huber(z,d=.13):
    z=np.abs(z)
    return np.where(z<=d,z*z,2*d*z-d*d)
def scores(cue,stored):
    """Same information for all carriers. Relative = pair differences via
    removing common component, not a feature learned from answer labels.
    Coordinate weights match triangle/ordinal geometric scale."""
    d,c,n=distance(cue,stored,.5)
    if n<PARAMS['min_overlap'] or c<PARAMS['min_coverage']:return None
    r={i:v for i,v in map(vector,stored.rows)}
    v=np.stack([q-r[i]for i,q in map(vector,cue.rows)if i in r])
    # Simplex Euclidean squared distance is the isometric triangle metric.
    weights=np.array((.5,.25,.25,.25))
    penalty=1-c
    scalar=float(np.mean(np.abs(v[:,0]))+penalty)
    raw=float(np.mean(huber(v)*weights)*4+penalty)
    # Median centering robust to one bad facet; relative contrast across all
    # matched named facets, invariant to shared offset.
    residual=v-np.median(v,axis=0)
    rel=float(np.mean(huber(residual)*weights)*4+penalty)
    return dict(scalar=scalar,nearest=d,huber=raw,relative=rel,blend=PARAMS['weight']*raw+(1-PARAMS['weight'])*rel)

@dataclass(frozen=True)
class Cue:
    scope:str
    contexts:tuple
    time:int
    predicate:str
    role:str
    to:str
    field:Field
    def __post_init__(self):
        require(type(self.field)is Field and type(self.contexts)is tuple and 1<=len(self.contexts)<=8 and len(set(self.contexts))==len(self.contexts),'bounded cue')
        require(all(name(x)==x for x in (self.scope,*self.contexts,self.predicate,self.role,self.to))and type(self.time)is int and self.time>=0,'typed context')
    def wire(self):return (self.scope,self.contexts,self.time,self.predicate,self.role,self.to,self.field.rows)
@dataclass(frozen=True)
class Frame:
    status:str
    epoch:int
    source_seal:str
    generation:str
    request:str
    rows:tuple=()
    execution_permitted:bool=field(default=False,init=False)

class Search:
    def __init__(self,issued,cache=None):
        require(type(issued)is CompactIssued and type(issued.gate)is CompactGate and issued.current(),'qualified sole issuance')
        require(cache is None if issued.memory.policy.representation=='flat' else cache is not None,'typed decoder')
        self.issue=issued;self.wh=None if cache is None else WalshSession(issued,cache)
    def search(self,cue):
        return self.batch((cue,))[0]
    def batch(self,cues):
        require(type(cues)is tuple and 1<=len(cues)<=8 and all(type(q)is Cue for q in cues),'bounded cue batch')
        issue=self.issue
        def frame(q,status,rows=()):
            return Frame(status,issue.epoch,issue.source_seal,issue.generation,sha256(encode([q.wire(),issue.epoch,issue.source_seal,issue.generation])).hexdigest(),tuple(rows))
        if not issue.current():return tuple(frame(q,'stale')for q in cues)
        # Expected candidate set originates in source-complete directory, not
        # an approximate geometry index or selected page. No content cache.
        inventory=records(issue.root);subset=[]
        for q in cues:
            role=issue.gate.owner.roles.get(q.predicate)
            if role is None or (q.role,q.to)not in (role,role[::-1])or not q.field.rows:subset.append(None);continue
            subset.append(tuple(sorted(k for k,(mask,_)in inventory.items()if k[0]==q.scope and k[1]in q.contexts and k[2:5]==(q.time,q.predicate,q.role)and k[6]==q.to and (int(mask,16)&q.field.mask).bit_count()>=PARAMS['min_overlap'] and (int(mask,16)&q.field.mask).bit_count()/len(q.field.rows)>=PARAMS['min_coverage'])))
        keys=tuple(sorted({k for sub in subset if sub is not None for k in sub}))
        if len(keys)>256:return tuple(frame(q,'budget')for q in cues)
        reads=(self.wh.read_batch(keys)if self.wh else issue.read_batch(keys))if keys else ()
        if not issue.current()or any(s!='recovered' or f is None for s,f in reads):return tuple(frame(q,'interference')for q in cues)
        fields={k:f for k,(_,f)in zip(keys,reads,strict=True)}
        out=[]
        for q,s in zip(cues,subset,strict=True):
            if s is None:out.append(frame(q,'unqualified'));continue
            rows=[]
            for k in s:
                sc=scores(q.field,fields[k]);require(sc is not None,'geometry/mask mismatch')
                rows.append((k,sc,inventory[k][1]))
            out.append(frame(q,'candidates'if rows else'unknown',rows))
        return tuple(out)if issue.current()else tuple(frame(q,'stale')for q in cues)

def ranking(frame,metric):
    return sorted(((s[metric],k)for k,s,_ in frame.rows),key=lambda x:(x[0],x[1]))
def choose(frame,mode,maximum,margin):
    r=ranking(frame,mode)
    if frame.status!='candidates'or not r:return None
    s,k=r[0];gap=r[1][0]-s if len(r)>1 else float('inf')
    # Shared conservative numeric buffer including medians and Huber.
    return k if s+1e-8<maximum and gap>margin+2e-8 else None
