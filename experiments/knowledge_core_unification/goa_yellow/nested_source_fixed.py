"""Exact candidate-bitset specialization when EVERY selected law has same fit set.

For a fixed common fit provenance F and no pairwise leaf disjointness constraint,
all permissible subproofs for a candidate head group are interchangeable at the
same typed endpoint. Witness existence transports candidate bitsets through
nested Law AND joins and OR alternatives. Keep one actual compatible predecessor
per newly covered bit, not every used-source combination. A root conditional
derivation necessarily includes a law and hence the common F. Variable fit sets
or strict pairwise leaf disjointness are explicitly ineligible.
"""
from dataclasses import dataclass

from .nested_source_independence import (_Arena,_head_candidates,_Limit,_Invalid,
                                         SourceCandidate)


@dataclass(frozen=True)
class _Choice:
    mask:int
    payload:object


class _Bucket:
    __slots__=("covered","choices")
    def __init__(self):self.covered=0;self.choices=[]


class _FixedSearch:
    def __init__(self,index,arena,groups,common_fit):
        self.i=index;self.a=arena;self.b=index.b;self.m=index.m
        self.fit=common_fit;self.groups=groups
        self.words=max(1,(len(groups)+63)//64)
        self.m.charge(len(groups)*self.words)
        self.bits={g:1<<i for i,g in enumerate(groups)}
        self.full=(1<<len(groups))-1
        self.memo={};self.active=set()
        self.relations=self.states=self.dominated=0
    def allowed(self,source):
        self.m.charge(2*self.words)
        if source in self.fit:return 0
        # Caller exclusions are global and not functionally filtered out of
        # actual HKB slots. Candidate source itself is omitted from this leaf.
        bit=self.i.bits[source]
        self.m.charge(self.i.words)
        if bit&self.i.excluded:return 0
        return self.full&~self.bits.get(source,0)
    def insert(self,bucket,mask,materialize):
        self.m.charge(2*self.words)
        new=mask&~bucket.covered
        if not new:self.dominated+=1;return
        if len(bucket.choices)>=self.b.max_states_per_bucket or self.states>=self.b.max_states:
            raise _Limit("fixed_candidate_state_limit")
        self.m.charge(1+self.words);bucket.covered|=new
        bucket.choices.append(_Choice(new,materialize()));self.states+=1
    def resolve(self,subject,predicate):
        self.m.charge();key=subject,predicate
        if key in self.memo:return self.memo[key]
        if key in self.active:raise _Invalid("recursive_source_dependency")
        if self.relations>=self.b.max_relation_states:raise _Limit("source_relation_state_limit")
        self.relations+=1;self.active.add(key);out={}
        for eid in self.i.rows(subject,predicate):
            self.m.charge();e=self.i.edges[eid];mask=self.allowed(e.source)
            if mask:
                self.insert(out.setdefault((e.object,"observed"),_Bucket()),mask,
                            lambda e=e:self.a.add("observed",subject,predicate,e.object,edge=e.id))
        for law in self.i.by_head.get(predicate,()):
            self.m.charge();start=_Bucket()
            if law.guard is None:
                self.insert(start,self.full,lambda:((),None))
            else:
                gp,gv=law.guard
                for eid in self.i.rows(subject,gp):
                    self.m.charge();e=self.i.edges[eid]
                    if e.object!=gv:continue
                    mask=self.allowed(e.source)
                    if mask:self.insert(start,mask,lambda e=e:((),e.id))
            frontier={subject:start} if start.covered else {}
            for p in law.path:
                nxt={}
                for entity,prior in frontier.items():
                    children=self.resolve(entity,p)
                    for (obj,_),bucket in children.items():
                        # Upper bitset test prunes all incompatible choice pairs.
                        self.m.charge(self.words)
                        if not prior.covered&bucket.covered:continue
                        for s in prior.choices:
                            for t in bucket.choices:
                                self.m.charge(1+self.words);both=s.mask&t.mask
                                if not both:continue
                                cs,g=s.payload
                                self.insert(nxt.setdefault(obj,_Bucket()),both,
                                            lambda cs=cs,t=t,g=g:((*cs,t.payload),g))
                frontier=nxt
                if not frontier:break
            for obj,bucket in frontier.items():
                for s in bucket.choices:
                    self.m.charge();children,guard=s.payload
                    self.insert(out.setdefault((obj,"conditional"),_Bucket()),s.mask,
                         lambda obj=obj,children=children,guard=guard:self.a.add("conditional",subject,predicate,obj,
                                                        law=law.key,children=children,guard=guard))
        self.active.remove(key);self.memo[key]=out
        return out


def _fit_set(index):
    m=index.m;reference=None
    for law in index.laws.values():
        m.charge(1+len(law.sources));current=frozenset(law.sources)
        if reference is None:reference=current
        elif reference!=current:raise _Invalid("fixed_fit_specialization_ineligible")
    return reference or frozenset()


def fixed_support(index,base,mode,pairwise):
    if pairwise:raise _Invalid("fixed_fit_pairwise_ineligible")
    m=index.m;a=_Arena(index.b,m)
    fit=_fit_set(index)
    excluded_fit=False
    for g in fit:
        m.charge(index.words)
        if index.bits[g]&index.excluded:excluded_fit=True
    heads=_head_candidates(index,base)
    seen_values={x[0][0] for x in heads};m.charge(len(base.values))
    unobserved=tuple(v.object for v in base.values if v.object not in seen_values)
    grouped={};out=[];stats=[0,0,0]
    for (obj,g),eid in heads:
        m.charge(1+index.words)
        if index.bits[g]&index.excluded:
            out.append(SourceCandidate(obj,g,eid,"excluded_head_group"))
        elif g in fit or excluded_fit:
            out.append(SourceCandidate(obj,g,eid,"no_independent_derivation"))
        else:grouped.setdefault(g,[]).append((obj,eid))
    # Compute actual chosen leaf groups from the witness DAG. Same fit set
    # applies to every conditional node; the root is conditional by design.
    leaf_cache={}
    def leaves(k):
        m.charge()
        if k in leaf_cache:return leaf_cache[k]
        node=a.nodes[k];groups=set()
        if node.kind=="observed":
            m.charge();groups.add(index.edges[node.observed_edge_id].source)
        else:
            if node.guard_edge_id is not None:
                m.charge();groups.add(index.edges[node.guard_edge_id].source)
            for child in node.children:
                other=leaves(child);m.charge(len(other));groups.update(other)
        leaf_cache[k]=frozenset(groups)
        return leaf_cache[k]
    fit_groups=m.sort(fit)
    def run(groups):
        engine=_FixedSearch(index,a,groups,fit)
        paths=engine.resolve(base.query.subject,base.query.predicate)
        stats[0]+=engine.relations;stats[1]+=engine.states;stats[2]+=engine.dominated
        return engine,paths
    if mode=="fixed_fit_masks" and grouped:
        shared=run(tuple(grouped))
    else:shared=None
    for g,cases in grouped.items():
        engine,paths=shared if shared is not None else run((g,))
        bit=engine.bits[g]
        for obj,eid in cases:
            m.charge();bucket=paths.get((obj,"conditional"));root=None
            if bucket is not None:
                for choice in bucket.choices:
                    m.charge(engine.words)
                    if choice.mask&bit:root=choice.payload;break
            if root is None:
                out.append(SourceCandidate(obj,g,eid,"no_independent_derivation"))
            else:
                out.append(SourceCandidate(obj,g,eid,"independent_conditional",root,
                                           m.sort(leaves(root)),fit_groups))
    out=m.sort(out,key=lambda c:(c.object,c.head_group))
    used=set();pending=[v.root_node for v in out if v.root_node is not None]
    while pending:
        k=pending.pop();m.charge()
        if k in used:continue
        if len(used)>=index.b.max_witness_nodes:raise _Limit("witness_output_limit")
        used.add(k);node=a.nodes[k];m.charge(len(node.children));pending.extend(node.children)
    nodes=tuple(a.nodes[k] for k in m.sort(used))
    return tuple(out),unobserved,nodes,stats
