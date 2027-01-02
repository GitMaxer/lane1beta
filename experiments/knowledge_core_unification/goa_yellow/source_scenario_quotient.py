"""Exact independent current source-scenario semantic equivalence quotient.

Group named single-label scenarios only when their complete actual current
acceptance, transition and direct-observation effect masks agree at every
strict unfiltered demanded product state. No source receipt identity merge;
actual selected source witnesses are independently verified separately for
every original scenario bit. No empirical source independence, no global
source census, no HKB write or persistence.
"""
from dataclasses import dataclass
from .recursive_reasoning import _Stop,_Refuse
from .regular_recursive import ProductState

@dataclass(frozen=True)
class ScenarioQuotientStats:
    labels:int
    classes:int|None
    distinct_effects:int
    grouping_work:int
    propagation_work:int
    applied:bool=True
    partition_complete:bool=True
    lower_bound_classes:int|None=None
    reason:str='exact_current_effect_quotient'


def _partition(s,accept,trans,direct,*,gated=False):
    start=s.e.engine.work;effects=set();allmask=s.all
    r=len(s.e.queries);orig_words=max(1,(r*len(s.labels)+63)//64)
    if gated:
        s.charge()
        if max(1,(r+63)//64)>=orig_words:
            return None,None,None,None,0,s.e.engine.work-start,1,'minimum_class_width_cannot_reduce_packed_words'
    # Both acceptance and direct status must be equivalent. Distinct actual
    # observed/conditional status is not allowed to collapse even if all
    # endpoint reachability is identical.
    for table in (accept,trans,direct):
        s.charge(len(table))
        for data in table.values():
            for m in data.values():
                s.tick(s.word)
                if type(m) is not int or not 0<m<=allmask:raise _Refuse('invalid_current_scenario_effect')
                if m!=allmask:effects.add(min(m,allmask^m))
    s.charge(len(effects)*(1+len(effects).bit_length()));classes=[allmask]
    for effect in sorted(effects):
        nxt=[]
        for c in classes:
            s.tick(s.word);a=c&effect;b=c&~effect
            if a:nxt.append(a)
            if b:nxt.append(b)
        classes=nxt
        if gated:
            s.charge()
            # Refinement can only increase the number of classes. Once this
            # lower bound reaches original word width, no remaining effect
            # can create a reduction. No complete equivalence claim on the
            # declined path; all partition work already paid.
            if max(1,(r*len(classes)+63)//64)>=orig_words:
                return None,None,None,None,len(effects),s.e.engine.work-start,len(classes),'partition_lower_bound_cannot_reduce_packed_words'
        if len(classes)==len(s.labels):break
    s.charge(len(classes)*(1+len(classes).bit_length()));classes=tuple(sorted(classes,key=lambda x:(x&-x).bit_length()))
    covered=0
    for c in classes:
        s.tick(s.word)
        if not c or covered&c:raise _Refuse('invalid_scenario_partition')
        covered|=c
    if covered!=allmask:raise _Refuse('incomplete_scenario_partition')
    cn=len(classes);cw=max(1,(cn+63)//64);ca=(1<<cn)-1;compressed={0:0,allmask:ca}
    # Compression independently checks each full original mask is an exact
    # union of equivalence classes before use (not merely hash equality).
    def pack(m):
        s.charge(cw)
        if m not in compressed:
            k=0
            for i,c in enumerate(classes):
                s.tick(s.word);q=m&c
                if q and q!=c:raise _Refuse('nonuniform_scenario_class_effect')
                if q:k|=1<<i
            compressed[m]=k
        return compressed[m]
    def table_pack(table):
        out={}
        for x,data in table.items():
            s.charge();out[x]={k:pack(m) for k,m in data.items()}
        return out
    ac=table_pack(accept);tr=table_pack(trans);di=table_pack(direct)
    return classes,ac,tr,di,len(effects),s.e.engine.work-start,len(classes),'exact_current_effect_quotient'


def independent_forward_quotient(s,states,accept,trans,direct,*,gated=False):
    """Independent root×class forward closure and exact original-label expansion."""
    # Lazy import avoids a circular module dependency in original verifier.
    from .multi_root_source_sensitivity import SourceRootValue,SourceRootOutcome,_independent_forward
    classes,ac,tr,di,effects,grouping,lower,reason=_partition(s,accept,trans,direct,gated=gated)
    if classes is None:
        start=s.e.engine.work;out=_independent_forward(s,states,accept,trans,direct)
        stats=ScenarioQuotientStats(len(s.labels),None,effects,grouping,s.e.engine.work-start,False,False,lower,reason)
        return out,stats
    accept,trans,direct=ac,tr,di
    start=s.e.engine.work;n=len(classes);r=len(s.e.queries);cw=max(1,(n+63)//64);words=max(1,(n*r+63)//64);rep={};allmask=(1<<n)-1
    def repeat(m):
        s.charge(words)
        if m not in rep:
            z=0
            for i in range(r):s.charge(cw);z|=m<<(i*n)
            rep[m]=z
        return rep[m]
    expand_cache={0:0,allmask:s.all}
    def expand(m):
        s.charge(s.word)
        if m not in expand_cache:
            z=0;k=m
            while k:
                s.tick(s.word);bit=k&-k;k^=bit;z|=classes[bit.bit_length()-1]
            expand_cache[m]=z
        return expand_cache[m]
    reached={};front={};out={}
    for i,q in enumerate(s.e.queries):
        x=ProductState(q.subject,q.predicate);m=allmask<<(i*n);s.tick(words);reached[x]=reached.get(x,0)|m;front[x]=front.get(x,0)|m
    while front:
        nxt={}
        for x,bm in front.items():
            s.tick(words)
            for v,m in accept[x].items():
                s.tick(words);k=bm&repeat(m)
                if k:out[v]=out.get(v,0)|k
            for y,m in trans[x].items():
                s.tick(words);k=(bm&repeat(m))&~reached.get(y,0)
                if k:reached[y]=reached.get(y,0)|k;nxt[y]=nxt.get(y,0)|k
        front=nxt
    result=[];total=0;s.charge(len(out)*(1+len(out).bit_length()));ordered=tuple(sorted(out.items()))
    for i,q in enumerate(s.e.queries):
        x=ProductState(q.subject,q.predicate);values=[];facts=cond=0
        for v,m in ordered:
            s.tick(cw);k=(m>>(i*n))&allmask
            if not k:continue
            ob=k&direct[x].get(v,0);co=k&~ob;om=expand(ob);cm=expand(co);facts|=om;cond|=cm;values.append(SourceRootValue(v,om,cm));total+=(om|cm).bit_count()
            if total>s.b.max_output:raise _Stop('source_root_output_limit')
        s.charge(len(s.labels));result.append(SourceRootOutcome(q,tuple(values),tuple('conditional_derived' if cond>>j&1 else 'fact' if facts>>j&1 else 'unknown' for j in range(len(s.labels)))))
    return tuple(result),ScenarioQuotientStats(len(s.labels),n,effects,grouping,s.e.engine.work-start,True,True,n,reason)
