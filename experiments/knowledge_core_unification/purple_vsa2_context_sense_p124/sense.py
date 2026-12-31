"""Role/domain/scope candidate with independently witnessed sense M."""
from dataclasses import dataclass,field
from hashlib import sha256
import json
import numpy as np
from ..purple_vsa2_compositional_source_p113.composition import Memory,Grammar,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin

def _pin(o):return sha256(json.dumps(o,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()
def _sha(s):
    if type(s) is not str or len(s)!=64 or any(c not in "0123456789abcdef" for c in s):raise ValueError("source SHA")
def _name(s):
    if type(s) is not str or not 1<=len(s)<=256:raise ValueError("bounded label")

@dataclass(frozen=True)
class Evidence:
    source:str
    group:str
    lexical:str
    domain:str
    sense:str
    revision:int=0
    origin:str="observed"
    def __post_init__(self):
        _sha(self.source)
        for s in (self.group,self.lexical,self.domain,self.sense):_name(s)
        if type(self.revision) is not int or self.revision<0 or self.origin!="observed":raise ValueError("observed external sense")
    def wire(self):return (self.source,self.group,self.lexical,self.domain,self.sense,self.revision,self.origin)

@dataclass(frozen=True)
class SenseMemory:
    rows:tuple=()
    retired:tuple=()
    def __post_init__(self):
        if type(self.rows) is not tuple or type(self.retired) is not tuple or len(self.rows)+len(self.retired)>8192:
            raise ValueError("bounded sense witnesses")
        if any(type(r) is not Evidence for r in self.rows):raise ValueError("typed observations")
        active={(r.source,r.group) for r in self.rows}
        if len(active)!=len(self.rows) or len({s for s,g in active})!=len(active) or len({g for s,g in active})!=len(active):
            raise ValueError("duplicate sense sources")
        if any(type(p) is not tuple or len(p)!=2 for p in self.retired):raise ValueError("retired receipts")
        for a,b in self.retired:_sha(a);_name(b)
        merged=tuple(active)+self.retired
        if len({s for s,g in merged})!=len(merged) or len({g for s,g in merged})!=len(merged):
            raise ValueError("duplicate or retired sense source")
    @property
    def digest(self):return _pin((tuple(r.wire() for r in self.rows),self.retired))
    def write(self,r,*,expected_digest,expected_prior=None):
        if type(r) is not Evidence or expected_digest!=self.digest:raise ValueError("stale memory")
        if any(r.source==s or r.group==g for s,g in self.retired):raise ValueError("retired evidence")
        rows={o.source:o for o in self.rows};old=rows.get(r.source)
        if old is not None:
            if old==r and expected_prior==old.revision:return self
            if r.revision!=old.revision+1 or expected_prior!=old.revision or r.group!=old.group:raise ValueError("revision")
        elif r.revision!=0 or expected_prior is not None:raise ValueError("initial revision")
        if any(r.group==o.group and r.source!=o.source for o in self.rows):raise ValueError("alias group")
        rows[r.source]=r
        return SenseMemory(tuple(rows[k] for k in sorted(rows)),self.retired)
    def revoke(self,source,revision,*,expected_digest):
        if expected_digest!=self.digest:raise ValueError("stale memory")
        r=next((x for x in self.rows if x.source==source),None)
        if r is None or revision!=r.revision:raise ValueError("stale receipt")
        return SenseMemory(tuple(x for x in self.rows if x.source!=source),tuple(sorted((*self.retired,(r.source,r.group)))))
    def support(self,lex,domain):
        choices={}
        for r in self.rows:
            if (r.lexical,r.domain)==(lex,domain):choices.setdefault(r.sense,set()).add(r.group)
        if len(choices)>1:return "conflict",None
        if not choices:return "unknown_sense",None
        label,g=next(iter(choices.items()))
        return ("qualified",label) if len(g)>=2 else ("insufficient_support",None)

@dataclass(frozen=True)
class Compiled:
    """Fixed deterministic codebook, only M changes on qualified evidence."""
    memory:SenseMemory
    width:int
    seed:int
    theta:str=field(init=False)
    labels:tuple=field(init=False)
    keys:tuple=field(init=False)
    vector_blob:bytes=field(init=False,repr=False)
    pin:str=field(init=False)
    def __post_init__(self):
        m,width,seed=self.memory,self.width,self.seed
        if type(m) is not SenseMemory or width not in (256,512) or type(seed) is not int:raise ValueError("typed sense M")
        object.__setattr__(self,"theta",_pin((width,seed,"lexical-domain-sense-v1")))
        object.__setattr__(self,"labels",tuple(sorted({r.sense for r in m.rows})))
        object.__setattr__(self,"keys",tuple(sorted({(r.lexical,r.domain) for r in m.rows})))
        vector=np.zeros(width,dtype=np.int32)
        for a,b in self.keys:
            status,s=m.support(a,b)
            if status=="qualified":vector+=self.code("lexical",a)*self.code("domain",b)*self.code("sense",s)
        blob=vector.astype("<i4").tobytes()
        object.__setattr__(self,"vector_blob",blob)
        object.__setattr__(self,"pin",_pin((self.theta,m.digest,sha256(blob).hexdigest())))
    @property
    def vector(self):return np.frombuffer(self.vector_blob,dtype="<i4")
    def code(self,kind,label):
        raw=sha256(json.dumps([self.seed,self.width,kind,label],separators=(",",":")).encode()).digest()
        rng=np.random.default_rng(int.from_bytes(raw[:8],"little"))
        return rng.choice(np.array([-1,1],np.int32),size=self.width)
    def read(self,lex,domain):
        status,truth=self.memory.support(lex,domain)
        if status!="qualified":return status,None
        z=self.vector*self.code("lexical",lex)*self.code("domain",domain)
        scores=sorted(((int(z.astype(np.int64)@self.code("sense",s).astype(np.int64)),s) for s in self.labels),reverse=True)
        if not scores or scores[0][0]<self.width//2 or len(scores)>1 and scores[0][0]-scores[1][0]<self.width//4:
            return "interference",None
        # Evidence only vetoes; never replace the numerical winner.
        if scores[0][1]!=truth:return "interference",None
        return "candidate_only",scores[0][1]

@dataclass(frozen=True)
class Candidate:
    status:str
    role:int|None=None
    lexical:str|None=None
    domain:str|None=None
    scope:str|None=None
    sense:str|None=None
    execution_permitted:bool=False
    fact_authority:bool=False

def validate_lanes(grammar,lexical,domain,scope,memory):
    if type(grammar) is not Grammar or not grammar.current or any(type(m) is not Memory for m in (lexical,domain,scope)):
        raise ValueError("qualified source lanes")
    sources=set(grammar.sources);groups=set(grammar.groups)
    for m in (lexical,domain,scope,memory):
        for r in m.rows:
            if r.source in sources or r.group in groups:raise ValueError("source reused across evidence lanes")
            sources.add(r.source);groups.add(r.group)
        for s,g in m.retired:
            if s in sources or g in groups:raise ValueError("retired receipt reused across lanes")
            sources.add(s);groups.add(g)

def read(grammar,lexical,domain,scope,compiled,tokens,spans,receipt,*,expected_source,expected_pins):
    if expected_pins!=(grammar.digest,lexical.digest,domain.digest,scope.digest,compiled.pin):
        return Candidate("stale_lane")
    validate_lanes(grammar,lexical,domain,scope,compiled.memory)
    if type(receipt) is not ContextReceipt or receipt.origin!="observed" or receipt.source_sha!=expected_source or receipt.view_sha!=input_pin(tokens,spans):
        return Candidate("foreign_source")
    pre,mid,post=segments(tokens,spans)
    if pre:return Candidate("unknown_prefix")
    roles=set()
    for r in grammar.rules:
        if len(mid)<=len(r.before)+len(r.after) or mid[:len(r.before)]!=r.before or r.after and mid[-len(r.after):]!=r.after:continue
        core=mid[len(r.before):len(mid)-len(r.after)]
        name=lexical.read("predicate",core)
        if name is not None:roles.add((r.actor,name))
    if len(roles)!=1:return Candidate("unknown_role")
    contexts=set()
    # Jointly match independently witnessed terminal scope and the remaining
    # context marker, never assume bare punctuation means factual scope.
    for r in scope.rows:
        s=scope.read("scope",r.view)
        if s is None or len(post)<=len(r.view) or post[-len(r.view):]!=r.view:continue
        d=domain.read("predicate",post[:-len(r.view)])
        if d is not None:contexts.add((d,s))
    if len(contexts)!=1:return Candidate("unknown_context")
    actor,lex=next(iter(roles));d,s=next(iter(contexts))
    if s!=receipt.context:return Candidate("scope_disagreement")
    status,label=compiled.read(lex,d)
    return Candidate(status,actor,lex,d,s,label)
