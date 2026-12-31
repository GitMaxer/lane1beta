"""Conservative bounded context-set composition atop source-qualified sense M."""
from dataclasses import dataclass
from functools import lru_cache
from ..purple_vsa2_context_sense_p124.sense import validate_lanes
from ..purple_vsa2_compositional_source_p113.composition import Memory,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin

LIMIT=8

@dataclass(frozen=True)
class Candidate:
    status:str
    role:int|None=None
    lexical:str|None=None
    domains:tuple=()
    scope:str|None=None
    sense:str|None=None
    execution_permitted:bool=False
    fact_authority:bool=False

def parse_context(seq,markers,connectors):
    # Return at most two paths, including boundaries. Identical semantic
    # labels from different segmentations are still ambiguous.
    @lru_cache(None)
    def walk(pos,left):
        if not left:return ()
        paths=[]
        for span,label in markers:
            end=pos+len(span)
            if seq[pos:end]!=span:continue
            if end==len(seq):paths.append(((label,pos,end),))
            else:
                for join in connectors:
                    j=end+len(join)
                    if seq[end:j]!=join or j>=len(seq):continue
                    for rest in walk(j,left-1):
                        paths.append(((label,pos,end),)+rest)
                        if len(paths)>=2:return tuple(paths[:2])
            if len(paths)>=2:return tuple(paths[:2])
        return tuple(paths)
    if not seq:return ()
    return walk(0,LIMIT)

def read_multi(grammar,lexical,domain,scope,connector,compiled,tokens,spans,receipt,*,expected_source,expected_pins):
    if expected_pins!=(grammar.digest,lexical.digest,domain.digest,scope.digest,connector.digest,compiled.pin):
        return Candidate("stale_lane")
    validate_lanes(grammar,lexical,domain,scope,compiled.memory)
    if type(connector) is not Memory:raise ValueError("qualified connector")
    used_s=set(grammar.sources);used_g=set(grammar.groups)
    for m in (lexical,domain,scope,compiled.memory):
        for r in m.rows:used_s.add(r.source);used_g.add(r.group)
        for a,b in m.retired:used_s.add(a);used_g.add(b)
    if any(r.source in used_s or r.group in used_g for r in connector.rows) or any(a in used_s or b in used_g for a,b in connector.retired):
        raise ValueError("cross-lane connector evidence reuse")
    if type(receipt) is not ContextReceipt or receipt.origin!="observed" or receipt.source_sha!=expected_source or receipt.view_sha!=input_pin(tokens,spans):
        return Candidate("foreign_source")
    pre,mid,post=segments(tokens,spans)
    if pre:return Candidate("unknown_prefix")
    roles=set()
    for r in grammar.rules:
        if len(mid)<=len(r.before)+len(r.after) or mid[:len(r.before)]!=r.before or r.after and mid[-len(r.after):]!=r.after:continue
        name=lexical.read("predicate",mid[len(r.before):len(mid)-len(r.after)])
        if name is not None:roles.add((r.actor,name))
    if len(roles)!=1:return Candidate("unknown_role")
    markers=tuple(sorted({(r.view,domain.read("predicate",r.view)) for r in domain.rows if domain.read("predicate",r.view) is not None},key=repr))
    joins=tuple(sorted({r.view for r in connector.rows if connector.read("predicate",r.view) is not None},key=repr))
    contexts=set()
    for r in scope.rows:
        s=scope.read("scope",r.view)
        if s is None or len(post)<=len(r.view) or post[-len(r.view):]!=r.view:continue
        for path in parse_context(post[:-len(r.view)],markers,joins):
            contexts.add((s,path))
    if len(contexts)!=1:return Candidate("unknown_or_ambiguous_context")
    s,path=next(iter(contexts));actor,lex=next(iter(roles))
    if s!=receipt.context:return Candidate("scope_disagreement")
    ds=tuple(sorted({a for a,_,_ in path}));votes=set()
    for d in ds:
        status,label=compiled.read(lex,d)
        if status!="candidate_only":return Candidate(status,actor,lex,ds,s,None)
        votes.add(label)
    if len(votes)!=1:return Candidate("sense_conflict",actor,lex,ds,s,None)
    return Candidate("candidate_only",actor,lex,ds,s,next(iter(votes)))
