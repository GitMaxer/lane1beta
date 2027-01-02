"""Read-only nested evidence obligation frontier on exact current HKB.

An obligation never supplies an invented fact or source group. A repair asks
an external authority to independently verify another observation of an
ALREADY observed proposition (premise/guard). A fresh head request is only for
a known conditional endpoint from a currently complete declared Law DAG.
Missing/unknown links are NOT traversed or assigned an object; a complete
unknown query may output current typed missing-slot questions only.

Proof state (actual leaf groups L, union selected fit groups F, repair
multiset R, selected fit scope revalidation flag V). All joins preserve global
L∩F=∅, explicit caller/head exclusions, and optional pairwise actual leaf groups.
Ordinary repair sets reuse a fresh source for the same proposition; strict
pairwise mode counts each occurrence. Hypothetical groups must be externally
verified, mutually distinct across requested independent observations, distinct
from all known local actual/fit/caller groups. No future group name is assigned.
"""
from dataclasses import dataclass,replace

from .law_catalog import CatalogBudget,MAX_WORK,verify_selection_scan
from .nested_reasoning import NestedBudget,nested_reason,verify_nested_witnesses
from .extraction import ExtractionBudget,EdgeRef
from .nested_source_independence import IndependenceBudget,_text
from .nested_source_fused import qualify_nested_sources_once
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
from .law_catalog import LawCatalog


@dataclass(frozen=True)
class ObligationBudget:
    max_groups:int=256
    max_claims:int=512
    max_states_per_bucket:int=512
    max_states:int=32768
    max_relations:int=4096
    max_nodes:int=16384
    max_routes:int=512
    max_plans:int=1024
    max_new_observations:int=64
    max_questions:int=256
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):
            raise ValueError("nonnegative evidence obligation caps required")
        if (self.max_groups>1024 or self.max_claims>4096 or self.max_states_per_bucket>4096
            or self.max_states>65536 or self.max_relations>8192 or self.max_nodes>65536
            or self.max_routes>2048 or self.max_plans>4096 or self.max_new_observations>256
            or self.max_questions>4096):raise ValueError("evidence obligation hard cap")


@dataclass(frozen=True,order=True)
class Proposition:
    subject:str
    predicate:str
    object:str


@dataclass(frozen=True)
class EvidenceRequirement:
    kind:str # independently_reobserve_premise | independently_reobserve_head | verify_conditional_head_observation
    proposition:Proposition
    observation_count:int
    current_edge_ids:tuple[str,...]
    epistemic_status:str
    uses:tuple[str,...]=()  # premise / observed guard / head request
    execution_permitted:bool=False
    write_permitted:bool=False


@dataclass(frozen=True)
class EvidenceProofNode:
    id:int
    kind:str # observed | repair | conditional
    proposition:Proposition
    current_edge_id:str|None=None
    law_key:str|None=None
    children:tuple[int,...]=()
    guard_node:int|None=None


@dataclass(frozen=True)
class EvidencePlan:
    root_node:int
    requirements:tuple[EvidenceRequirement,...] # AND
    external_observation_count:int
    actual_leaf_groups:tuple[str,...]
    selected_fit_groups:tuple[str,...]
    requires_fit_revalidation:bool
    fresh_groups_distinct_from:tuple[str,...]
    fresh_groups_mutually_distinct:bool=True
    sufficient_only_after_external_verification:bool=True
    execution_permitted:bool=False
    write_permitted:bool=False


@dataclass(frozen=True)
class EvidenceRoute:
    object:str
    mode:str # existing_head_group | new_head_observation
    head_group:str|None
    head_edge_id:str|None
    status:str # repair_alternatives | already_independent | caller_excluded | no_current_compatible_conditional_plan | value_already_independent
    minimum_external_observations:int|None
    alternatives:tuple[EvidencePlan,...] # OR, all inclusion-minimal repair multisets


@dataclass(frozen=True)
class MissingSlotQuestion:
    subject:str
    predicate:str
    domain:str
    target_type:str
    owner:str
    generation:str
    context:str
    scope_version:str
    object:None=None
    epistemic_status:str="unknown_missing_slot"
    execution_permitted:bool=False
    write_permitted:bool=False


@dataclass(frozen=True)
class NestedEvidenceObligations:
    status:str
    reason:str
    source:object
    routes:tuple[EvidenceRoute,...]
    nodes:tuple[EvidenceProofNode,...]
    questions:tuple[MissingSlotQuestion,...]
    caller_exclusions:tuple[str,...]
    pairwise_distinct_leaves:bool
    mode:str
    source_work:int
    planning_work:int
    witness_work:int
    final_work:int
    relation_states:int
    frontier_states:int
    dominated_states:int
    complete_frontier:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False
    frontier_verification_work:int=0
    frontier_independently_verified:bool=False

    @property
    def work_units(self):return self.source_work+self.planning_work+self.witness_work+self.final_work+self.frontier_verification_work


class _Limit(Exception):pass
class _Invalid(Exception):pass


class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Limit("evidence_frontier_work_limit")
        self.work+=n
    def canonical(self,x,key=None):
        self.charge(len(x)*(1+len(x).bit_length()));return tuple(sorted(x,key=key))


@dataclass(frozen=True)
class _State:
    leaf:int
    fit:int
    repairs:tuple[tuple[int,int],...]
    revalidate:bool
    payload:object


def _repair_merge(a,b,pairwise,meter,bound):
    """Sorted sparse multiset union (ordinary sets) or occurrence sum."""
    i=j=0;out=[];total=0
    while i<len(a) or j<len(b):
        meter.charge()
        if j==len(b) or (i<len(a) and a[i][0]<b[j][0]):x=a[i];i+=1
        elif i==len(a) or b[j][0]<a[i][0]:x=b[j];j+=1
        else:
            x=(a[i][0],a[i][1]+b[j][1] if pairwise else max(a[i][1],b[j][1]));i+=1;j+=1
        out.append(x);total+=x[1]
        if total>bound:raise _Limit("evidence_plan_observation_limit")
    return tuple(out)


def _repair_le(a,b,m):
    """Componentwise multiset inclusion; deterministic exact sparse scan."""
    j=0
    for k,n in a:
        m.charge()
        while j<len(b) and b[j][0]<k:
            m.charge();j+=1
        if j==len(b) or b[j][0]!=k or b[j][1]<n:return False
    return True


class _RepairIndex:
    def __init__(self,local,laws,exclusions,b,m):
        self.local=local;self.b=b;self.m=m
        self.edges={};self.slots={};self.by_head={};self.laws={};groups=set();claims=set()
        for e in local.view.edges:
            m.charge()
            if type(e) is not EdgeRef or e.id in self.edges:raise _Invalid("invalid_current_edge")
            self.edges[e.id]=e;groups.add(e.source)
            if len(groups)>b.max_groups:raise _Limit("obligation_group_limit")
        self.by_claim={}
        for s in local.view.slots:
            m.charge();key=s.subject,s.predicate
            if key in self.slots or s.status not in ("observed","missing"):
                raise _Invalid("current_unfiltered_slot_not_closed")
            found={}
            for eid in s.edge_ids:
                m.charge();e=self.edges[eid];c=Proposition(e.subject,e.predicate,e.object)
                found.setdefault(c,[]).append(e);claims.add(c)
                if len(claims)>b.max_claims:raise _Limit("obligation_claim_limit")
            self.slots[key]={c:tuple(rows) for c,rows in found.items()}
            self.by_claim.update(self.slots[key])
        for law in laws:
            m.charge();self.by_head.setdefault(law.head,[]).append(law);self.laws[law.key]=law
            m.charge(len(law.sources));groups.update(law.sources)
            if len(groups)>b.max_groups:raise _Limit("obligation_group_limit")
        m.charge(len(exclusions));groups.update(exclusions)
        if len(groups)>b.max_groups:raise _Limit("obligation_group_limit")
        self.groups=m.canonical(groups);self.words=max(1,(len(self.groups)+63)//64)
        m.charge(len(self.groups)*self.words);self.bits={g:1<<i for i,g in enumerate(self.groups)}
        self.claims=m.canonical(claims);m.charge(len(self.claims));self.claim_index={c:i for i,c in enumerate(self.claims)}
        self.blocked=0
        for g in exclusions:m.charge(self.words);self.blocked|=self.bits[g]
        self.fit_masks={};self.revalidates={}
        for law in laws:
            fit=0
            for g in law.sources:m.charge(self.words);fit|=self.bits[g]
            self.fit_masks[law.key]=fit
            m.charge(len(law.fit_versions));self.revalidates[law.key]=any(s==local.context for s,_ in law.fit_versions)
        m.charge(len(self.revalidates));self.catalog_revalidation=any(self.revalidates.values())
    def observed(self,x,p):
        self.m.charge()
        if (x,p) not in self.slots:raise _Invalid("unfiltered_required_slot_absent")
        return self.slots[x,p]
    def group_names(self,mask):
        out=[]
        while mask:
            self.m.charge(3*self.words);bit=mask&-mask;out.append(self.groups[bit.bit_length()-1]);mask^=bit
        return tuple(out)


class _Arena:
    def __init__(self,b,m):self.b=b;self.m=m;self.nodes=[];self.keys={}
    def add(self,kind,claim,edge=None,law=None,children=(),guard=None):
        key=kind,claim,edge,law,children,guard
        self.m.charge(1+len(children))
        if key in self.keys:return self.keys[key]
        if len(self.nodes)>=self.b.max_nodes:raise _Limit("obligation_proof_node_limit")
        i=len(self.nodes);self.nodes.append(EvidenceProofNode(i,kind,claim,edge,law,children,guard));self.keys[key]=i
        return i


class _Frontier:
    def __init__(self,index,arena,blocked,pairwise,projection=None):
        self.i=index;self.a=arena;self.b=index.b;self.m=index.m
        self.blocked=blocked;self.pairwise=pairwise;self.projection=projection
        self.memo={};self.active=set();self.leaf_memo={}
        self.relations=self.states=self.dominated=0
    def dominates(self,a,l,f,r,v):
        self.m.charge(2*self.i.words)
        return a.leaf&l==a.leaf and a.fit&f==a.fit and a.revalidate<=v and _repair_le(a.repairs,r,self.m)
    def admit(self,bucket,l,f,r,v,payload):
        remove=[]
        for k,old in enumerate(bucket):
            if self.dominates(old,l,f,r,v):self.dominated+=1;return
            self.m.charge(2*self.i.words)
            if l&old.leaf==l and f&old.fit==f and v<=old.revalidate and _repair_le(r,old.repairs,self.m):remove.append(k)
        if len(bucket)-len(remove)>=self.b.max_states_per_bucket or self.states>=self.b.max_states:
            raise _Limit("evidence_frontier_state_limit")
        self.m.charge(1+len(bucket))
        drop=set(remove)
        if drop:bucket[:]=[s for k,s in enumerate(bucket) if k not in drop];self.dominated+=len(drop)
        bucket.append(_State(l,f,r,v,payload()));self.states+=1
    def join(self,a,b):
        self.m.charge(3*self.i.words);l=a.leaf|b.leaf;f=a.fit|b.fit
        if l&f:return None
        if self.pairwise:
            self.m.charge(self.i.words)
            if a.leaf&b.leaf:return None
        r=_repair_merge(a.repairs,b.repairs,self.pairwise,self.m,self.b.max_new_observations)
        return l,f,r,a.revalidate or b.revalidate
    def leaves(self,c,rows):
        self.m.charge()
        if c in self.leaf_memo:return self.leaf_memo[c]
        out=[];seen=set()
        for e in rows:
            self.m.charge();bit=self.i.bits[e.source]
            self.m.charge(self.i.words)
            if bit&self.blocked or e.source in seen:continue
            seen.add(e.source)
            if self.projection is not None:
                self.m.charge(self.i.words);bit&=self.projection
            self.admit(out,bit,0,(),False,lambda e=e:self.a.add("observed",c,edge=e.id))
        # One externally requested fresh source for this ACTUAL proposition.
        # No symbolic source name enters HKB or source provenance.
        if self.b.max_new_observations<1:raise _Limit("evidence_plan_observation_limit")
        self.admit(out,0,0,((self.i.claim_index[c],1),),False,
                   lambda:self.a.add("repair",c,edge=rows[0].id))
        self.leaf_memo[c]=out;return out
    def resolve(self,x,p):
        self.m.charge();key=x,p
        if key in self.memo:return self.memo[key]
        if key in self.active:raise _Invalid("recursive_obligation_dependency")
        if self.relations>=self.b.max_relations:raise _Limit("obligation_relation_limit")
        self.active.add(key);self.relations+=1;out={}
        for c,rows in self.i.observed(x,p).items():
            for s in self.leaves(c,rows):
                self.admit(out.setdefault((c.object,"premise"),[]),s.leaf,s.fit,s.repairs,s.revalidate,lambda s=s:s.payload)
        for law in self.i.by_head.get(p,()):
            self.m.charge(self.i.words);fit=self.i.fit_masks[law.key];rv=self.i.revalidates[law.key]
            if fit&self.blocked:continue
            seed=_State(0,fit,(),rv,None);start=[]
            if law.guard is None:
                self.admit(start,0,fit,(),rv,lambda:((),None))
            else:
                guard=Proposition(x,*law.guard);rows=self.i.observed(x,law.guard[0]).get(guard)
                if rows is None:continue # no invented guard target
                for gs in self.leaves(guard,rows):
                    z=self.join(seed,gs)
                    if z is not None:self.admit(start,*z,lambda gs=gs:((),gs.payload))
            front={x:start} if start else {}
            for role in law.path:
                following={}
                for y,previous in front.items():
                    children=self.resolve(y,role)
                    for (obj,_),states in children.items():
                        for a in previous:
                            for b in states:
                                self.m.charge();z=self.join(a,b)
                                if z is None:continue
                                cs,g=a.payload
                                self.admit(following.setdefault(obj,[]),*z,
                                           lambda cs=cs,b=b,g=g:((*cs,b.payload),g))
                front=following
                if not front:break
            for obj,states in front.items():
                for s in states:
                    self.m.charge();children,g=s.payload
                    self.admit(out.setdefault((obj,"conditional"),[]),s.leaf,s.fit,s.repairs,s.revalidate,
                         lambda obj=obj,children=children,g=g:self.a.add("conditional",Proposition(x,p,obj),
                                                   law=law.key,children=children,guard=g))
        self.active.remove(key);self.memo[key]=out;return out


def _minimal_repair_states(states,m):
    """All inclusion-minimal repair multisets, one deterministic witness each.

    If the same multiset has multiple witnesses prefer one requiring no
    revalidation, then stable source/fit/payload ordering. Repair inclusion is
    the objective, not minimization of external group's naming constraints.
    """
    retained={}
    for s in states:
        m.charge()
        old=retained.get(s.repairs)
        if old is not None:
            if (s.revalidate,s.leaf,s.fit,s.payload)<(old.revalidate,old.leaf,old.fit,old.payload):
                retained[s.repairs]=s
            continue
        remove=[];dominated=False
        for r in retained:
            if _repair_le(r,s.repairs,m):dominated=True;break
            if _repair_le(s.repairs,r,m):remove.append(r)
        if dominated:continue
        for r in remove:m.charge();del retained[r]
        retained[s.repairs]=s
    return tuple(retained[r] for r in m.canonical(tuple(retained),key=lambda r:(sum(n for _,n in r),r)))


def _routes(index,source,mode,pairwise):
    m=index.m;a=_Arena(index.b,m);local=index.local;q=local.query
    stats=[0,0,0];routes=[];plan_count=0;shared=None
    projected=mode in ("projected_shared_frontier","projected_repeated_frontier")
    scalar=mode in ("repeated_frontier","projected_repeated_frontier")
    if projected and pairwise:raise _Invalid("projected_obligation_pairwise_ineligible")
    fit_projection=0
    if projected:
        for mask in index.fit_masks.values():
            m.charge(index.words);fit_projection|=mask
        m.charge(index.words);fit_projection|=index.blocked
    def search(block,head_group=None):
        projection=None
        if projected:
            projection=fit_projection
            if scalar:
                if head_group is not None:
                    m.charge(index.words);projection|=index.bits[head_group]
            else:
                for c in source.candidates:
                    m.charge(index.words);projection|=index.bits[c.head_group]
        engine=_Frontier(index,a,block,pairwise,projection);out=engine.resolve(q.subject,q.predicate)
        stats[0]+=engine.relations;stats[1]+=engine.states;stats[2]+=engine.dominated
        return out
    # All actual observations and actual conditional output values already
    # established by the strict current source diagnostic.
    actual_values={v.object for v in local.values}
    m.charge(len(local.values)+len(source.candidates));supported={
        c.object for c in source.candidates if c.status=="independent_conditional"}
    grouped={}
    for c in source.candidates:
        grouped.setdefault(c.head_group,[]).append(c)
    def paths(g=None):
        nonlocal shared
        if not scalar:
            if shared is None:shared=search(index.blocked)
            return shared
        block=index.blocked
        if g is not None:m.charge(index.words);block|=index.bits[g]
        return search(block,g)
    def repair_uses(root):
        pending=[(root,"premise")];seen=set();uses={}
        while pending:
            k,use=pending.pop();m.charge()
            if (k,use) in seen:continue
            seen.add((k,use));n=a.nodes[k]
            if n.kind=="repair":uses.setdefault(n.proposition,set()).add(use)
            elif n.kind=="conditional":
                m.charge(len(n.children));pending.extend((c,"premise") for c in n.children)
                if n.guard_node is not None:m.charge();pending.append((n.guard_node,"guard"))
        return {c:m.canonical(v) for c,v in uses.items()}
    def actual_leaf_groups(root):
        if not projected:raise _Invalid("unexpected_unprojected_reconstruction")
        found=set();visited=set();pending=[root]
        while pending:
            k=pending.pop();m.charge()
            if k in visited:continue
            visited.add(k);n=a.nodes[k]
            if n.kind=="observed":
                m.charge();found.add(index.edges[n.current_edge_id].source)
            elif n.kind=="conditional":
                m.charge(len(n.children));pending.extend(n.children)
                if n.guard_node is not None:m.charge();pending.append(n.guard_node)
        return m.canonical(found)
    def build(obj,g,eid,path,new_head):
        nonlocal plan_count
        selected=[]
        bit=0 if g is None else index.bits[g]
        for s in path.get((obj,"conditional"),()):
            m.charge(2*index.words)
            if not (s.leaf|s.fit)&bit:selected.append(s)
        states=_minimal_repair_states(selected,m)
        if not states:
            return EvidenceRoute(obj,"new_head_observation" if new_head else "existing_head_group",g,eid,
                       "no_current_compatible_conditional_plan",None,())
        alternatives=[]
        for s in states:
            if plan_count>=index.b.max_plans:raise _Limit("evidence_alternative_plan_limit")
            if not new_head and not s.repairs:raise _Invalid("source_negative_has_zero_repair_plan")
            req=[];count=0;uses=repair_uses(s.payload)
            for claim_idx,n in s.repairs:
                m.charge();c=index.claims[claim_idx];rows=index.by_claim[c];m.charge(len(rows))
                req.append(EvidenceRequirement("independently_reobserve_premise",c,n,
                            tuple(e.id for e in rows),"actual_observed_proposition",uses[c]));count+=n
            if new_head:
                c=Proposition(q.subject,q.predicate,obj);rows=index.by_claim.get(c,());m.charge(len(rows)+1)
                req.append(EvidenceRequirement("independently_reobserve_head" if rows else "verify_conditional_head_observation",
                       c,1,tuple(e.id for e in rows),"actual_observed_proposition" if rows else "conditional_target_not_observation",("head",)))
                count+=1
            if count>index.b.max_new_observations:raise _Limit("evidence_plan_observation_limit")
            m.charge(len(index.groups))
            alternatives.append(EvidencePlan(s.payload,tuple(req),count,actual_leaf_groups(s.payload) if projected else index.group_names(s.leaf),
                 index.group_names(s.fit),s.revalidate or index.catalog_revalidation,index.groups))
            plan_count+=1
        return EvidenceRoute(obj,"new_head_observation" if new_head else "existing_head_group",g,eid,
                       "repair_alternatives",min(p.external_observation_count for p in alternatives),tuple(alternatives))
    for g,cases in grouped.items():
        path=None
        for c in cases:
            m.charge()
            if c.status=="independent_conditional":
                route=EvidenceRoute(c.object,"existing_head_group",g,c.head_edge_id,"already_independent",0,())
            elif c.status=="excluded_head_group":
                route=EvidenceRoute(c.object,"existing_head_group",g,c.head_edge_id,"caller_excluded",None,())
            else:
                if path is None:path=paths(g)
                route=build(c.object,g,c.head_edge_id,path,False)
            routes.append(route)
            if len(routes)>index.b.max_routes:raise _Limit("evidence_route_limit")
    new_paths=None
    for obj in m.canonical(actual_values):
        if obj in supported:
            routes.append(EvidenceRoute(obj,"new_head_observation",None,None,"value_already_independent",0,()))
        else:
            if new_paths is None:new_paths=paths()
            routes.append(build(obj,None,None,new_paths,True))
        if len(routes)>index.b.max_routes:raise _Limit("evidence_route_limit")
    routes=m.canonical(routes,key=lambda r:(r.object,r.mode,r.head_group or ""))
    # Return only actual witness-reachable proof nodes.
    pending=[p.root_node for r in routes for p in r.alternatives];m.charge(len(pending));used=set()
    while pending:
        k=pending.pop();m.charge()
        if k in used:continue
        used.add(k);node=a.nodes[k];m.charge(len(node.children));pending.extend(node.children)
        if node.guard_node is not None:m.charge();pending.append(node.guard_node)
    return routes,tuple(a.nodes[k] for k in m.canonical(used)),stats


def _verify_plans(local,laws,source,routes,nodes,exclusions,pairwise,b,m):
    """Independent grounded actual-shape plan witness replay (not a write)."""
    es={};slot_rows={};claim_rows={};declared={};groups=set(exclusions)
    for e in local.view.edges:
        m.charge();es[e.id]=e;groups.add(e.source)
    for slot in local.view.slots:
        m.charge()
        if slot.status not in ("observed","missing"):raise _Invalid("unfiltered_slot_not_closed")
        ids=set()
        for eid in slot.edge_ids:
            m.charge();e=es[eid];c=Proposition(e.subject,e.predicate,e.object)
            if (e.subject,e.predicate)!=(slot.subject,slot.predicate):raise _Invalid("slot_edge_mismatch")
            ids.add(eid);claim_rows.setdefault(c,[]).append(eid)
        slot_rows[slot.subject,slot.predicate]=(slot.status,ids)
    catalog_rv=False
    for law in laws:
        m.charge(1+len(law.sources)+len(law.fit_versions));declared[law.key]=law;groups.update(law.sources)
        catalog_rv|=any(s==local.context for s,_ in law.fit_versions)
    fresh=m.canonical(groups)
    seen={};summary={};previous=-1
    def add_counts(a,z):
        m.charge(len(z))
        for c,n in z.items():a[c]=a.get(c,0)+n if pairwise else max(a.get(c,0),n)
    for n in nodes:
        m.charge()
        if type(n) is not EvidenceProofNode or type(n.id) is not int or n.id<=previous:
            raise _Invalid("noncanonical_plan_node")
        previous=n.id;c=n.proposition
        if n.kind in ("observed","repair"):
            if n.law_key is not None or n.children or n.guard_node is not None:raise _Invalid("malformed_plan_leaf")
            e=es.get(n.current_edge_id);slot=slot_rows.get((c.subject,c.predicate))
            if (e is None or slot is None or slot[0]!="observed" or n.current_edge_id not in slot[1]
                    or (e.subject,e.predicate,e.object)!=(c.subject,c.predicate,c.object)):
                raise _Invalid("repair_not_actual_observed_proposition")
            leaf={e.source} if n.kind=="observed" else set()
            fit=set();rep={c:1} if n.kind=="repair" else {};rv=False
        elif n.kind=="conditional":
            law=declared.get(n.law_key)
            if law is None or n.current_edge_id is not None or law.head!=c.predicate or len(n.children)!=len(law.path):
                raise _Invalid("invalid_plan_law")
            m.charge(len(law.sources)+len(law.fit_versions));fit=set(law.sources);leaf=set();rep={}
            rv=any(s==local.context for s,_ in law.fit_versions);subject=c.subject
            inputs=[]
            if law.guard:
                g=seen.get(n.guard_node)
                if g is None or g.kind not in ("observed","repair") or g.proposition!=Proposition(subject,*law.guard):
                    raise _Invalid("plan_guard_not_actual_shape")
                inputs.append(n.guard_node)
            elif n.guard_node is not None:raise _Invalid("unexpected_plan_guard")
            for p,k in zip(law.path,n.children):
                m.charge();child=seen.get(k)
                if child is None or (child.proposition.subject,child.proposition.predicate)!=(subject,p):
                    raise _Invalid("invalid_directed_plan_child")
                subject=child.proposition.object;inputs.append(k)
            if subject!=c.object:raise _Invalid("plan_endpoint_mismatch")
            for k in inputs:
                a,f,r,v=summary[k];m.charge(len(a)+len(f))
                if pairwise and leaf&a:raise _Invalid("repeated_actual_leaf_group")
                leaf.update(a);fit.update(f);add_counts(rep,r);rv|=v
        else:raise _Invalid("unknown_plan_node_kind")
        m.charge(len(leaf)+len(fit))
        if leaf&fit or leaf.intersection(exclusions) or fit.intersection(exclusions):
            raise _Invalid("plan_actual_source_fit_overlap")
        seen[n.id]=n;summary[n.id]=(leaf,fit,rep,rv)
    expected={(c.object,"existing_head_group",c.head_group):c for c in source.candidates}
    supported={c.object for c in source.candidates if c.status=="independent_conditional"}
    for v in local.values:expected[v.object,"new_head_observation",None]=None
    if len(expected)!=len(routes):raise _Invalid("incomplete_evidence_route_inventory")
    used=set();q=local.query
    for route in routes:
        m.charge();key=route.object,route.mode,route.head_group
        if key not in expected:raise _Invalid("unexpected_evidence_route")
        current=expected.pop(key)
        new=route.mode=="new_head_observation"
        if new:
            if route.head_edge_id is not None or route.head_group is not None:raise _Invalid("new_head_route_has_current_group")
            if route.object in supported:
                if route.status!="value_already_independent" or route.alternatives or route.minimum_external_observations!=0:
                    raise _Invalid("already_supported_value_mismatch")
                continue
        else:
            if current is None or current.head_edge_id!=route.head_edge_id:
                raise _Invalid("existing_head_receipt_mismatch")
            if current.status=="independent_conditional":
                if route.status!="already_independent" or route.alternatives or route.minimum_external_observations!=0:
                    raise _Invalid("already_independent_mismatch")
                continue
            if current.status=="excluded_head_group":
                if route.status!="caller_excluded" or route.alternatives or route.minimum_external_observations is not None:
                    raise _Invalid("caller_excluded_route_mismatch")
                continue
        if route.status=="no_current_compatible_conditional_plan":
            if route.alternatives or route.minimum_external_observations is not None:raise _Invalid("impossible_route_has_plan")
            continue
        if route.status!="repair_alternatives" or not route.alternatives:
            raise _Invalid("missing_repair_alternatives")
        repairsets=[];minimum=None
        for plan in route.alternatives:
            m.charge();root=seen.get(plan.root_node)
            if root is None or root.kind!="conditional" or root.proposition!=Proposition(q.subject,q.predicate,route.object):
                raise _Invalid("invalid_conditional_plan_root")
            a,f,r,rv=summary[root.id]
            if not new and route.head_group in a|f:raise _Invalid("existing_head_source_overlap")
            m.charge(len(a)+len(f)+len(r)+len(fresh))
            if (plan.actual_leaf_groups!=m.canonical(a) or plan.selected_fit_groups!=m.canonical(f)
                    or plan.requires_fit_revalidation is not (rv or catalog_rv) or plan.fresh_groups_distinct_from!=fresh
                    or not plan.fresh_groups_mutually_distinct or not plan.sufficient_only_after_external_verification
                    or plan.execution_permitted or plan.write_permitted):
                raise _Invalid("plan_source_constraints_mismatch")
            uses={};pending=[(root.id,"premise")];visited=set()
            while pending:
                k,use=pending.pop();m.charge()
                if (k,use) in visited:continue
                visited.add((k,use));node=seen[k]
                if node.kind=="repair":uses.setdefault(node.proposition,set()).add(use)
                elif node.kind=="conditional":
                    m.charge(len(node.children));pending.extend((c,"premise") for c in node.children)
                    if node.guard_node is not None:m.charge();pending.append((node.guard_node,"guard"))
            req=[]
            for c in m.canonical(r):
                ids=tuple(claim_rows[c]);m.charge(len(ids))
                req.append(EvidenceRequirement("independently_reobserve_premise",c,r[c],ids,"actual_observed_proposition",m.canonical(uses[c])))
            if new:
                c=Proposition(q.subject,q.predicate,route.object);ids=tuple(claim_rows.get(c,()))
                m.charge(len(ids));req.append(EvidenceRequirement("independently_reobserve_head" if ids else "verify_conditional_head_observation",
                    c,1,ids,"actual_observed_proposition" if ids else "conditional_target_not_observation",("head",)))
            count=sum(x.observation_count for x in req);m.charge(len(req))
            if tuple(req)!=plan.requirements or count!=plan.external_observation_count or count==0:
                raise _Invalid("plan_actual_obligation_inventory_mismatch")
            if count>b.max_new_observations:raise _Limit("plan_observation_count_limit")
            for old in repairsets:
                m.charge(len(old)+len(r))
                if all(r.get(c,0)>=n for c,n in old.items()) or all(old.get(c,0)>=n for c,n in r.items()):
                    raise _Invalid("nonminimal_plan_alternative")
            repairsets.append(r);minimum=count if minimum is None else min(minimum,count)
            pending=[root.id]
            while pending:
                k=pending.pop();m.charge()
                if k in used:continue
                used.add(k);n=seen[k];m.charge(len(n.children));pending.extend(n.children)
                if n.guard_node is not None:m.charge();pending.append(n.guard_node)
        if minimum!=route.minimum_external_observations:raise _Invalid("minimum_observation_count_mismatch")
    if expected or len(used)!=len(nodes):raise _Invalid("incomplete_route_or_unreferenced_plan_node")


def _pin_ok(binding,catalog,world,pin,query,selected,local):
    return (type(binding) is HKBReadBinding and _binding_current(binding)
        and binding.source_sha256==PINNED_CORE_SHA256 and type(catalog) is LawCatalog
        and catalog._world is world and catalog.pin==pin and catalog._binding.read_fn is binding.read_fn
        and type(world) is binding.map_type and world.version==pin.generation
        and world.scope_versions.get(pin.context,"")==pin.scope_version and selected.pin==pin and selected.complete
        and (local.owner,local.generation,local.context,local.scope_version,local.query)==
            (pin.owner,pin.generation,pin.context,pin.scope_version,query)
        and local.law_digest==selected.law_digest and local.selection_digest==selected.selection_digest)


def plan_nested_evidence(world,query,*,binding,catalog,pin,laws,total_work_units,
        catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
        verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,
                max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048),
        independence_budget=IndependenceBudget(),obligation_budget=ObligationBudget(),
        caller_exclusions=(),pairwise_distinct_leaves=False,mode="shared_frontier",shared_prefix=True,
        verify_frontier=False,frontier_verification_mode="auto"):
    """Exact finite minimal AND/OR evidence requests under current declarations."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if mode not in ("shared_frontier","repeated_frontier","projected_shared_frontier","projected_repeated_frontier"):
        raise ValueError("explicit evidence frontier mode required")
    if type(verify_frontier) is not bool or frontier_verification_mode not in ("auto","general","projected","scalar","projected_scalar"):
        raise ValueError("explicit independent frontier verification mode required")
    if mode.startswith("projected"):verify_frontier=True
    if (type(pairwise_distinct_leaves) is not bool or type(caller_exclusions) is not tuple
            or len(caller_exclusions)>obligation_budget.max_groups
            or not all(_text(g) for g in caller_exclusions) or len(set(caller_exclusions))!=len(caller_exclusions)):
        raise ValueError("bounded explicit distinct caller exclusions required")
    source=qualify_nested_sources_once(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units,catalog_budget=catalog_budget,nested_budget=nested_budget,
              verification_budget=verification_budget,independence_budget=independence_budget,
              caller_exclusions=caller_exclusions,pairwise_distinct_leaves=pairwise_distinct_leaves,
              shared_prefix=shared_prefix)
    sw=source.work_units;pw=vw=fw=iw=0;stats=[0,0,0];m=None;v=None;verified_frontier=False
    def finish(status,reason,routes=(),nodes=(),questions=(),complete=False):
        result=NestedEvidenceObligations(status,reason,source,routes,nodes,questions,caller_exclusions,
                        pairwise_distinct_leaves,mode,sw,pw,vw,fw,*stats,complete,
                        frontier_verification_work=iw,frontier_independently_verified=verified_frontier)
        if result.work_units>total_work_units:raise AssertionError("evidence obligation total cap exceeded")
        return result
    try:
        # A complete unknown query is not a source-support result, but we can
        # independently qualify its actual typed missing slots without targets.
        base=source.base
        local=base.read.nested if base is not None and base.read is not None else None
        if local is None:
            selection=base.read.selection if base is not None and base.read is not None else None
            reason=selection.reason if selection is not None else source.reason
            status="stale" if reason in ("stale_reachable_law","foreign_catalog_snapshot","stale_or_invalid_catalog_pin") else "unqualified"
            return finish(status,"source_base:"+source.reason)
        if local.conflicts:return finish("conflict","unfiltered_actual_conflict")
        selected=base.read.selection
        fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                         for d in selected.declarations)+len(selected.dependency_roles) if selected.complete else 0
        final_fee=10+fee
        if local.status=="unknown" and local.complete and selected.complete and not local.unresolved:
            if final_fee>total_work_units-sw:return finish("deferred","final_pin_reserve")
            remaining=total_work_units-sw-final_fee
            check=verify_selection_scan(binding,world,laws,pin,selected,expected_predicate=query.predicate,
                         budget=replace(catalog_budget,max_work_units=min(catalog_budget.max_work_units,remaining)))
            pw+=check.work_units;remaining-=check.work_units
            if not check.ok:return finish("deferred","unknown_selection:"+check.reason)
            if fee>remaining:return finish("deferred","unknown_materialization_limit")
            pw+=fee;remaining-=fee;admitted=selected.materialize(binding)
            witness=verify_nested_witnesses(world,local,admitted,owner=pin.owner,
                 verification_budget=replace(verification_budget,max_work_units=min(verification_budget.max_work_units,remaining)))
            vw+=witness.work;remaining-=witness.work
            if not witness.ok:return finish("deferred","unknown_witness:"+witness.reason)
            replay=nested_reason(world,query,admitted,owner=pin.owner,context=pin.context,
                     expected_generation=pin.generation,expected_scope_version=pin.scope_version,
                     expected_law_digest=selected.law_digest,selection_digest=selected.selection_digest,
                     budget=replace(nested_budget,max_work_units=min(nested_budget.max_work_units,remaining)),shared_prefix=shared_prefix)
            vw+=replay.work;remaining-=replay.work
            if replay!=local or replay.certificate!=local.certificate:return finish("deferred","unknown_replay_mismatch")
            m=_Meter(remaining);questions=[]
            for slot in local.view.slots:
                m.charge()
                if slot.status!="missing":continue
                if len(questions)>=obligation_budget.max_questions:raise _Limit("missing_question_output_limit")
                m.charge(2);role=world.schema[slot.predicate]
                if (world.entities.get(slot.subject)!=role.domain or
                    world.lookup(pin.context,slot.subject,slot.predicate)!=()):
                    raise _Invalid("current_missing_question_slot_mismatch")
                questions.append(MissingSlotQuestion(slot.subject,slot.predicate,role.domain,role.target,
                             pin.owner,pin.generation,pin.context,pin.scope_version))
            questions=m.canonical(questions,key=lambda x:(x.subject,x.predicate));pw+=m.work;m=None
            fw=final_fee
            if not _pin_ok(binding,catalog,world,pin,query,selected,local):return finish("refused","final_current_pin_mismatch")
            return finish("unknown_questions_only","complete_current_unknown_no_value_hypotheses",questions=questions,complete=True)
        if source.diagnostic is None or not source.final_current_pin_verified:
            stale=bool(local.stale_laws) or local.reason in ("stale_owner_generation_scope","stale_declared_law","snapshot_changed")
            return finish("stale" if stale else "unqualified" if local.status=="refused" else "deferred",
                          "source_diagnostic:"+source.reason)
        if final_fee>total_work_units-sw:return finish("deferred","final_pin_reserve")
        remaining=total_work_units-sw-final_fee
        m=_Meter(remaining);m.charge(fee);admitted=selected.materialize(binding)
        index=_RepairIndex(local,admitted,caller_exclusions,obligation_budget,m)
        routes,nodes,stats=_routes(index,source.diagnostic,mode,pairwise_distinct_leaves)
        pw=m.work;m=None
        v=_Meter(remaining-pw)
        _verify_plans(local,admitted,source.diagnostic,routes,nodes,caller_exclusions,
                      pairwise_distinct_leaves,obligation_budget,v)
        vw=v.work;v=None
        if verify_frontier:
            from .nested_evidence_frontier_verify import verify_evidence_frontier
            check=verify_evidence_frontier(local,admitted,source.diagnostic,routes,caller_exclusions,
                        pairwise_distinct_leaves,obligation_budget,remaining-pw-vw,mode=frontier_verification_mode)
            iw=check.work_units
            if not check.ok:return finish("deferred","independent_frontier:"+check.reason)
            verified_frontier=True
        fw=final_fee
        if not _pin_ok(binding,catalog,world,pin,query,selected,local):return finish("refused","final_current_pin_mismatch")
        return finish("obligation_frontier_complete","exact_conditional_external_evidence_plans",routes,nodes,complete=True)
    except _Limit as e:
        if m is not None:pw+=m.work
        if v is not None:vw+=v.work
        return finish("deferred",str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        if m is not None:pw+=m.work
        if v is not None:vw+=v.work
        return finish("refused",str(e))
