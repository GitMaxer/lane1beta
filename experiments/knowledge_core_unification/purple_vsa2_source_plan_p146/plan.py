"""Compiled immutable source lookup schema, every query still numerical M."""
from dataclasses import dataclass,field
from types import MappingProxyType
from hashlib import sha256
import sys
from ..purple_vsa2_context_sense_p124.sense import validate_lanes,_pin
from ..purple_vsa2_context_consensus_p125.multi import Candidate,parse_context
from ..purple_vsa2_compositional_source_p113.composition import Memory,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin

def lookup(m,kind):
    rows={}
    for r in m.rows:
        if r.kind==kind:rows.setdefault(r.view,{}).setdefault(r.label,set()).add(r.group)
    out={}
    for v,z in rows.items():
        if len(z)==1:
            label,g=next(iter(z.items()))
            if len(g)>=2:out[v]=label
    return MappingProxyType(out)

@dataclass(frozen=True)
class Plan:
    grammar:object
    lexical:Memory
    domain:Memory
    scope:Memory
    connector:Memory
    aware:object
    pins:tuple
    _lex:object=field(init=False,repr=False,compare=False)
    _markers:tuple=field(init=False,repr=False)
    _scopes:tuple=field(init=False,repr=False)
    _joins:tuple=field(init=False,repr=False)
    digest:str=field(init=False)
    def __post_init__(self):
        g,l,d,s,j,a=self.grammar,self.lexical,self.domain,self.scope,self.connector,self.aware
        expected=(g.digest,l.digest,d.digest,s.digest,j.digest,a.pin)
        if self.pins!=expected or type(j) is not Memory:raise ValueError("current qualified lane pins")
        validate_lanes(g,l,d,s,a.memory)
        used_s=set(g.sources);used_g=set(g.groups)
        for m in (l,d,s,a.memory):
            for r in m.rows:used_s.add(r.source);used_g.add(r.group)
            for x,y in m.retired:used_s.add(x);used_g.add(y)
        for r in j.rows:
            if r.source in used_s or r.group in used_g:raise ValueError("connector source reuse")
            used_s.add(r.source);used_g.add(r.group)
        for x,y in j.retired:
            if x in used_s or y in used_g:raise ValueError("retired connector reuse")
            used_s.add(x);used_g.add(y)
        for r in a.aliases.rows:
            if r.source_a in used_s or r.source_b in used_s or r.group in used_g:raise ValueError("alias source reuse")
            used_s.update((r.source_a,r.source_b));used_g.add(r.group)
        for x,y,z in a.aliases.retired:
            if x in used_s or y in used_s or z in used_g:raise ValueError("retired alias reuse")
            used_s.update((x,y));used_g.add(z)
        object.__setattr__(self,"_lex",lookup(l,"predicate"))
        object.__setattr__(self,"_markers",tuple(sorted(lookup(d,"predicate").items(),key=repr)))
        object.__setattr__(self,"_scopes",tuple(sorted(lookup(s,"scope").items(),key=repr)))
        object.__setattr__(self,"_joins",tuple(sorted(lookup(j,"predicate"),key=repr)))
        object.__setattr__(self,"digest",_pin(("purple.source-plan.v1",self.pins)))
    def read(self,tokens,spans,receipt,*,expected_source,expected_pins,expected_plan):
        if expected_pins!=self.pins or expected_plan!=self.digest:return Candidate("stale_lane")
        if type(receipt) is not ContextReceipt or receipt.origin!="observed" or receipt.source_sha!=expected_source or receipt.view_sha!=input_pin(tokens,spans):
            return Candidate("foreign_source")
        pre,mid,post=segments(tokens,spans)
        if pre:return Candidate("unknown_prefix")
        roles=set()
        for r in self.grammar.rules:
            if len(mid)<=len(r.before)+len(r.after) or mid[:len(r.before)]!=r.before or r.after and mid[-len(r.after):]!=r.after:continue
            name=self._lex.get(mid[len(r.before):len(mid)-len(r.after)])
            if name is not None:roles.add((r.actor,name))
        if len(roles)!=1:return Candidate("unknown_role")
        contexts=set()
        for v,s in self._scopes:
            if len(post)<=len(v) or post[-len(v):]!=v:continue
            for path in parse_context(post[:-len(v)],self._markers,self._joins):
                contexts.add((s,path))
        if len(contexts)!=1:return Candidate("unknown_or_ambiguous_context")
        s,path=next(iter(contexts));actor,lex=next(iter(roles))
        if s!=receipt.context:return Candidate("scope_disagreement")
        ds=tuple(sorted({a for a,_,_ in path}));votes=set()
        for d in ds:
            # No cached semantic answer. Numerical M and independent
            # support/alias veto executed for every qualified source read.
            status,label=self.aware.read(lex,d)
            if status!="candidate_only":return Candidate(status,actor,lex,ds,s,None)
            votes.add(label)
        if len(votes)!=1:return Candidate("sense_conflict",actor,lex,ds,s,None)
        return Candidate("candidate_only",actor,lex,ds,s,next(iter(votes)))
    def allocation(self):
        return dict(lexical=len(self._lex),markers=len(self._markers),scopes=len(self._scopes),connectors=len(self._joins),
                    shallow_bytes=sys.getsizeof(dict(self._lex))+sys.getsizeof(self._markers)+sys.getsizeof(self._scopes)+sys.getsizeof(self._joins))
