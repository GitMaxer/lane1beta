"""Batched independent source receipt validation and transient numeric evaluation."""
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_context_consensus_p125.multi import Candidate,parse_context
from ..purple_vsa2_compositional_source_p113.composition import segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin
from dataclasses import dataclass

def resolve(plan,tokens,spans,receipt,*,expected_source,expected_pins,expected_plan):
    if expected_pins!=plan.pins or expected_plan!=plan.digest:return Candidate("stale_lane")
    if type(receipt) is not ContextReceipt or receipt.origin!="observed" or receipt.source_sha!=expected_source or receipt.view_sha!=input_pin(tokens,spans):
        return Candidate("foreign_source")
    pre,mid,post=segments(tokens,spans)
    if pre:return Candidate("unknown_prefix")
    roles=set()
    for r in plan.grammar.rules:
        if len(mid)<=len(r.before)+len(r.after) or mid[:len(r.before)]!=r.before or r.after and mid[-len(r.after):]!=r.after:continue
        name=plan._lex.get(mid[len(r.before):len(mid)-len(r.after)])
        if name is not None:roles.add((r.actor,name))
    if len(roles)!=1:return Candidate("unknown_role")
    contexts=set()
    for v,s in plan._scopes:
        if len(post)<=len(v) or post[-len(v):]!=v:continue
        for path in parse_context(post[:-len(v)],plan._markers,plan._joins):
            contexts.add((s,path))
    if len(contexts)!=1:return Candidate("unknown_or_ambiguous_context")
    s,path=next(iter(contexts));actor,lex=next(iter(roles))
    if s!=receipt.context:return Candidate("scope_disagreement")
    return actor,lex,tuple(sorted({a for a,_,_ in path})),s

@dataclass(frozen=True)
class Batch:
    plan:Plan
    code:Codes
    def __post_init__(self):
        if self.code.page is not self.plan.aware.base:raise ValueError("foreign code memory")
    def read(self,rows,*,expected_pins,expected_plan,expected_code):
        p=self.plan;a=p.aware
        if expected_code!=self.code.pin or expected_pins!=p.pins or expected_plan!=p.digest:
            return [Candidate("stale_lane") for _ in rows],0
        items=[resolve(p,v,sp,r,expected_source=h,expected_pins=expected_pins,expected_plan=expected_plan) for v,sp,r,h in rows]
        needed=set();alias={}
        for item in items:
            if isinstance(item,Candidate):continue
            _,lex,ds,_=item
            for d in ds:
                k=(lex,d);needed.add(k);st,t=a.aliases.support(*k);alias[k]=(st,t)
                if st=="qualified" and a.memory.support(t,d)[0]=="qualified":needed.add((t,d))
        keys=sorted(needed)
        values,_=self.code.read_batch(keys,expected_page=a.base.pin,expected_code=expected_code)
        numeric=dict(zip(keys,values))
        def read(k):
            direct=numeric[k];st,t=alias[k];lex,d=k
            if st=="unknown_alias":return direct
            if st!="qualified":return st,None
            if a.memory.support(t,d)[0]!="qualified":return "alias_target_unqualified",None
            other=numeric[t,d]
            if direct[0]=="candidate_only":return direct if other==direct else ("direct_alias_conflict",None)
            if a.memory.support(*k)[0]!="unknown_sense":return direct
            return other
        out=[]
        for item in items:
            if isinstance(item,Candidate):out.append(item);continue
            actor,lex,ds,s=item;votes=set()
            for d in ds:
                st,t=read((lex,d))
                if st!="candidate_only":out.append(Candidate(st,actor,lex,ds,s,None));break
                votes.add(t)
            else:
                out.append(Candidate("candidate_only",actor,lex,ds,s,next(iter(votes))) if len(votes)==1 else Candidate("sense_conflict",actor,lex,ds,s,None))
        return out,len(keys)
