"""Domain-scoped alias bridge; only qualified address navigation."""
from dataclasses import dataclass
from ..purple_vsa2_context_sense_p124.sense import _pin,_sha,_name,Compiled,validate_lanes
from ..purple_vsa2_context_consensus_p125.multi import read_multi,Candidate

@dataclass(frozen=True)
class Evidence:
    source_a:str
    source_b:str
    group:str
    surface:str
    domain:str
    canonical:str
    revision:int=0
    def __post_init__(self):
        _sha(self.source_a);_sha(self.source_b)
        for s in (self.group,self.surface,self.domain,self.canonical):_name(s)
        if self.source_a==self.source_b or self.surface==self.canonical or type(self.revision) is not int or self.revision<0:
            raise ValueError("distinct externally attested alias pair")

@dataclass(frozen=True)
class AliasMemory:
    rows:tuple=()
    retired:tuple=()
    def __post_init__(self):
        if type(self.rows) is not tuple or type(self.retired) is not tuple or len(self.rows)+len(self.retired)>8192:
            raise ValueError("bounded alias memory")
        sources=[];groups=[]
        for r in self.rows:
            if type(r) is not Evidence:raise ValueError("typed witness")
            sources.extend((r.source_a,r.source_b));groups.append(r.group)
        for a,b,g in self.retired:_sha(a);_sha(b);_name(g);sources.extend((a,b));groups.append(g)
        if len(set(sources))!=len(sources) or len(set(groups))!=len(groups):raise ValueError("alias source reuse")
    @property
    def digest(self):return _pin((tuple((r.source_a,r.source_b,r.group,r.surface,r.domain,r.canonical,r.revision) for r in self.rows),self.retired))
    def write(self,r,*,expected_digest,expected_prior=None):
        if type(r) is not Evidence or expected_digest!=self.digest:raise ValueError("stale alias memory")
        old=next((x for x in self.rows if x.group==r.group),None)
        if old is not None:
            if r==old and expected_prior==old.revision:return self
            if r.revision!=old.revision+1 or expected_prior!=old.revision or (r.source_a,r.source_b)!=(old.source_a,old.source_b):
                raise ValueError("alias revision")
        elif r.revision!=0 or expected_prior is not None:raise ValueError("initial alias")
        rows=tuple(sorted((x for x in self.rows if x.group!=r.group),key=lambda x:x.group))
        return AliasMemory(tuple(sorted(rows+(r,),key=lambda x:x.group)),self.retired)
    def revoke(self,group,revision,*,expected_digest):
        if expected_digest!=self.digest:raise ValueError("stale alias memory")
        r=next((x for x in self.rows if x.group==group),None)
        if r is None or revision!=r.revision:raise ValueError("stale alias receipt")
        return AliasMemory(tuple(x for x in self.rows if x.group!=group),tuple(sorted((*self.retired,(r.source_a,r.source_b,r.group)))))
    def support(self,surface,domain):
        choices={}
        for r in self.rows:
            if (r.surface,r.domain)==(surface,domain):choices.setdefault(r.canonical,set()).add(r.group)
        if len(choices)>1:return "alias_conflict",None
        if not choices:return "unknown_alias",None
        label,g=next(iter(choices.items()))
        return ("qualified",label) if len(g)>=2 else ("insufficient_alias",None)

@dataclass(frozen=True)
class Aware:
    base:object
    aliases:AliasMemory
    @property
    def memory(self):return self.base.memory
    @property
    def theta(self):return getattr(self.base,"theta","flat")
    @property
    def pin(self):return _pin((self.base.pin,self.aliases.digest))
    def read(self,surface,domain):
        direct=self.base.read(surface,domain)
        status,target=self.aliases.support(surface,domain)
        if status=="unknown_alias":return direct
        if status!="qualified":return status,None
        # The target must have direct independent support in the existing
        # sense owner, not be resolved via another alias recursively.
        if self.memory.support(target,domain)[0]!="qualified":return "alias_target_unqualified",None
        other=self.base.read(target,domain)
        if direct[0]=="candidate_only":
            return direct if other==direct else ("direct_alias_conflict",None)
        if self.memory.support(surface,domain)[0]!="unknown_sense":return direct
        return other

def read_alias(grammar,lexical,domain,scope,connector,aware,tokens,spans,receipt,*,expected_source,expected_pins):
    used_s=set(grammar.sources);used_g=set(grammar.groups)
    for m in (lexical,domain,scope,connector,aware.memory):
        for r in m.rows:used_s.add(r.source);used_g.add(r.group)
        for a,b in m.retired:used_s.add(a);used_g.add(b)
    for r in aware.aliases.rows:
        if r.source_a in used_s or r.source_b in used_s or r.group in used_g:raise ValueError("alias source reused across lanes")
    for a,b,g in aware.aliases.retired:
        if a in used_s or b in used_s or g in used_g:raise ValueError("retired alias source reused")
    return read_multi(grammar,lexical,domain,scope,connector,aware,tokens,spans,receipt,
                      expected_source=expected_source,expected_pins=expected_pins)
