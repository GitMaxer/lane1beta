"""Independent witness-free exact closure of minimal nested evidence repair sets.

This verifies a proposed complete plan frontier against an already internally
strict current unfiltered/source base. It recomputes every actual compatible
endpoint repair state from closed slots and actual selected laws, without
producer proof nodes/frontier or digests. Actual plan witnesses are verified
separately. No authority on an externally supplied unverified base.
"""
from dataclasses import dataclass

from .nested_evidence_obligations import (_RepairIndex,_Meter,_Limit,_Invalid,
                                         Proposition)


@dataclass(frozen=True)
class EvidenceFrontierVerification:
    ok:bool
    reason:str
    mode:str
    work_units:int
    routes_checked:int
    alternatives_checked:int
    relations:int
    states:int
    execution_permitted:bool=False
    write_permitted:bool=False


def _le(a,b,m):
    m.charge(len(a)+len(b));d=dict(b)
    return all(d.get(c,0)>=n for c,n in a)


def _merge(a,b,pairwise,m,bound):
    m.charge(len(a)+len(b));out=dict(a)
    for c,n in b:out[c]=out.get(c,0)+n if pairwise else max(out.get(c,0),n)
    m.charge(len(out))
    if sum(out.values())>bound:raise _Limit("independent_evidence_observation_limit")
    return m.canonical(tuple(out.items()))


class _Table:
    """Independent exact endpoint antichain, no witness materialization."""
    def __init__(self,index,blocked,pairwise,projection):
        self.i=index;self.m=index.m;self.b=index.b;self.words=index.words
        self.blocked=blocked;self.pairwise=pairwise;self.projection=projection
        self.memo={};self.active=set();self.leaf_memo={};self.relations=self.states=0

    def admit(self,table,obj,state):
        self.m.charge(1+2*self.words);bucket=table.setdefault(obj,set())
        if state in bucket:return
        l,f,r,v=state;remove=[]
        for a,z,s,u in bucket:
            self.m.charge(2*self.words)
            if a&l==a and z&f==z and u<=v and _le(s,r,self.m):return
            self.m.charge(2*self.words)
            if l&a==l and f&z==f and v<=u and _le(r,s,self.m):remove.append((a,z,s,u))
        if len(bucket)-len(remove)>=self.b.max_states_per_bucket or self.states>=self.b.max_states:
            raise _Limit("independent_evidence_state_limit")
        self.m.charge(1+len(remove))
        for x in remove:bucket.remove(x)
        bucket.add(state);self.states+=1

    def join(self,a,b):
        l,f,r,v=a;y,z,s,u=b
        self.m.charge(3*self.words);leaf=l|y;fit=f|z
        if leaf&fit:return None
        if self.pairwise:
            self.m.charge(self.words)
            if l&y:return None
        return leaf,fit,_merge(r,s,self.pairwise,self.m,self.b.max_new_observations),v or u

    def leaf_options(self,c,rows):
        self.m.charge()
        if c in self.leaf_memo:return self.leaf_memo[c]
        tmp={}
        for e in rows:
            self.m.charge(self.words);mask=self.i.bits[e.source]
            if mask&self.blocked:continue
            if self.projection is not None:
                self.m.charge(self.words);mask&=self.projection
            self.admit(tmp,c,(mask,0,(),False))
        if self.b.max_new_observations<1:raise _Limit("independent_evidence_observation_limit")
        self.admit(tmp,c,(0,0,((self.i.claim_index[c],1),),False))
        result=tmp[c];self.leaf_memo[c]=result;return result

    def resolve(self,x,p):
        self.m.charge();key=x,p
        if key in self.memo:return self.memo[key]
        if key in self.active:raise _Invalid("independent_recursive_evidence_dependency")
        if self.relations>=self.b.max_relations:raise _Limit("independent_evidence_relation_limit")
        self.relations+=1;self.active.add(key);plain={};conditional={}
        for c,rows in self.i.observed(x,p).items():
            for s in self.leaf_options(c,rows):self.admit(plain,c.object,s)
        for law in self.i.by_head.get(p,()):
            self.m.charge(self.words);fit=self.i.fit_masks[law.key];rv=self.i.revalidates[law.key]
            if fit&self.blocked:continue
            seed=(0,fit,(),rv);front={}
            if law.guard is None:self.admit(front,x,seed)
            else:
                guard=Proposition(x,*law.guard);rows=self.i.observed(x,law.guard[0]).get(guard)
                if rows is None:continue
                for gs in self.leaf_options(guard,rows):
                    s=self.join(seed,gs)
                    if s is not None:self.admit(front,x,s)
            for role in law.path:
                following={}
                for y,prior in front.items():
                    children=self.resolve(y,role)[0]
                    for obj,future in children.items():
                        for a in prior:
                            for b in future:
                                self.m.charge();s=self.join(a,b)
                                if s is not None:self.admit(following,obj,s)
                front=following
                if not front:break
            for obj,states in front.items():
                for state in states:self.admit(conditional,obj,state)
        # Child use accepts actual observed OR conditional path. Root
        # conditional table is retained separately, independent of plain merge.
        for obj,states in conditional.items():
            for state in states:self.admit(plain,obj,state)
        value=plain,conditional;self.memo[key]=value;self.active.remove(key)
        return value


def _compute(index,local,source,mode,pairwise):
    m=index.m;projected=mode in ("projected","projected_scalar");scalar=mode in ("scalar","projected_scalar")
    if mode=="auto":
        projected=not pairwise;mode="projected" if projected else "general"
    if projected and pairwise:raise _Invalid("independent_projection_pairwise_ineligible")
    fit_projection=0
    if projected:
        for mask in index.fit_masks.values():m.charge(index.words);fit_projection|=mask
        m.charge(index.words);fit_projection|=index.blocked
    headgroups={c.head_group for c in source.candidates};m.charge(len(source.candidates))
    shared=None;stats=[0,0]
    def run(g=None):
        nonlocal shared
        if not scalar and shared is not None:return shared
        block=index.blocked
        if scalar and g is not None:m.charge(index.words);block|=index.bits[g]
        projection=None
        if projected:
            projection=fit_projection
            gs=(g,) if scalar and g is not None else () if scalar else headgroups
            for x in gs:m.charge(index.words);projection|=index.bits[x]
        eng=_Table(index,block,pairwise,projection)
        table=eng.resolve(local.query.subject,local.query.predicate)[1]
        stats[0]+=eng.relations;stats[1]+=eng.states
        if not scalar:shared=table
        return table
    def plans(obj,g,path,new):
        bit=0 if g is None else index.bits[g];alternatives={}
        for l,f,r,v in path.get(obj,()):
            m.charge(2*index.words)
            if (l|f)&bit:continue
            old=alternatives.get(r)
            if old is not None:
                alternatives[r]=old and (v or index.catalog_revalidation);continue
            dominated=False;remove=[]
            for other in alternatives:
                if _le(other,r,m):dominated=True;break
                if _le(r,other,m):remove.append(other)
            if dominated:continue
            for x in remove:m.charge();del alternatives[x]
            alternatives[r]=v or index.catalog_revalidation
        if not alternatives:return "no_current_compatible_conditional_plan",None,{}
        if not new and () in alternatives:raise _Invalid("independent_negative_has_zero_repair")
        out={};minimum=None
        for items,v in alternatives.items():
            m.charge(len(items));count=sum(n for _,n in items)+int(new)
            if count>index.b.max_new_observations:raise _Limit("independent_evidence_observation_limit")
            out[tuple((index.claims[k],n) for k,n in items)]=v
            minimum=count if minimum is None else min(minimum,count)
        return "repair_alternatives",minimum,out
    expected={};groups={};supported=set()
    for c in source.candidates:
        m.charge();groups.setdefault(c.head_group,[]).append(c)
        if c.status=="independent_conditional":supported.add(c.object)
    for g,cs in groups.items():
        path=None
        for c in cs:
            if c.status=="independent_conditional":v=("already_independent",0,{})
            elif c.status=="excluded_head_group":v=("caller_excluded",None,{})
            else:
                if path is None:path=run(g)
                v=plans(c.object,g,path,False)
            expected[c.object,"existing_head_group",g]=v
    path=None
    for v in local.values:
        m.charge()
        if v.object in supported:result="value_already_independent",0,{}
        else:
            if path is None:path=run()
            result=plans(v.object,None,path,True)
        expected[v.object,"new_head_observation",None]=result
    return expected,mode,stats


def verify_evidence_frontier(local,laws,source,routes,exclusions,pairwise,budget,max_work_units,mode="auto"):
    m=_Meter(max_work_units);actual_mode=mode;checked=alternatives=0;stats=[0,0]
    def stop(ok,reason):
        return EvidenceFrontierVerification(ok,reason,actual_mode,m.work,checked,alternatives,*stats)
    try:
        # New index from exact already-qualified slots, never producer index.
        index=_RepairIndex(local,laws,exclusions,budget,m)
        expected,actual_mode,stats=_compute(index,local,source,mode,pairwise)
        if len(expected)!=len(routes):raise _Invalid("independent_evidence_route_inventory")
        for route in routes:
            m.charge();key=route.object,route.mode,route.head_group
            value=expected.pop(key,None)
            if value is None or value[:2]!=(route.status,route.minimum_external_observations):
                raise _Invalid("independent_evidence_route_status")
            actual={}
            for p in route.alternatives:
                m.charge(len(p.requirements))
                repair=tuple((r.proposition,r.observation_count) for r in p.requirements
                             if r.kind=="independently_reobserve_premise")
                if repair in actual:raise _Invalid("duplicate_plan_alternative")
                actual[repair]=p.requires_fit_revalidation
            if actual!=value[2]:raise _Invalid("independent_minimal_repair_frontier_mismatch")
            checked+=1;alternatives+=len(actual)
        if expected:raise _Invalid("incomplete_independent_evidence_routes")
        return stop(True,"independent_exact_minimal_repair_frontier")
    except _Limit as e:return stop(False,str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        return stop(False,str(e))
