"""Ephemeral current-view revision compatibility: no external cache authority.

Only an internally constructed, verified query-local previous graph can seed
reuse. Each subsequent view is independently complete and current. Pair rules
read exactly the authenticated relation fields and role schema. Generation
pins remain current; equality of relation fields alone licenses reuse of old
classification (not old fact authority). No semantic or native proof.
"""
from dataclasses import dataclass,replace
from typing import Any
try:
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .constructor_selector import build_selected_from_masks
    from .operators import MAX_VERTICES
except ImportError:
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from constructor_selector import build_selected_from_masks
    from operators import MAX_VERTICES

MAX_STEPS=16
ENTRY=8

@dataclass(frozen=True)
class RevisionInput:
    world: Any
    view: Any
    verification_budget: Any
    total_budget: int

@dataclass(frozen=True)
class RevisionResult:
    status: str
    reason: str
    owner: str
    generation: str
    scope: str
    scope_version: str
    graph: Any
    verification: Any
    representation_work: int
    constructor_work: int
    budget: int
    reused_pairs: int=0
    checked_pairs: int=0
    unchanged_vertices: int=0
    run_count: int=0
    route: str="none"

    @property
    def verification_work(self):return self.verification.work_units if self.verification is not None else 0
    @property
    def work(self):return self.verification_work+self.representation_work+self.constructor_work
    @property
    def ok(self):return self.status=="built" and self.graph is not None and self.verification is not None and self.verification.ok

@dataclass(frozen=True)
class _Tag:
    id: str
    subject: str
    predicate: str
    object: str
    context: str
    source: str
    polarity: int
    status: str
    functional: bool
    domain: str
    target: str


def _pair_kind(a,b):
    if a.subject==b.subject and a.predicate==b.predicate:
        if a.object==b.object:return 1
        if a.functional:return 2
    if a.source==b.source:
        if ((a.object==b.subject and a.target==b.domain) or
            (b.object==a.subject and b.target==a.domain) or a.subject==b.subject):return 1
    return 0


def _materialize(world,view,m):
    # Strict canonical flattening of the already verified ordered actual slots.
    # Extraction's traversal order is retained in view; masks canonical by ID.
    m.pay(2+2*len(view.edges)+2*len(view.slots))
    m.need(tuple(e.id for e in view.edges)==tuple(x for s in view.slots for x in s.edge_ids),
           "view_edge_order")
    n=len(view.edges);m.pay(3+n*(3+max(1,n.bit_length())))
    edges=sorted(view.edges,key=lambda e:e.id)
    tags=[];roles={}
    for e in edges:
        m.pay(10)
        role=roles.get(e.predicate)
        if role is None:
            m.pay(4);role=world.schema.get(e.predicate)
            m.need(role is not None,"missing_schema_role")
            roles[e.predicate]=role
        m.need(e.version==view.generation and e.scope_version==view.scope_version and
               e.context==view.context and e.status=="observation" and e.polarity==1 and
               e.functional==role.functional,"current_edge_pin")
        tags.append(_Tag(e.id,e.subject,e.predicate,e.object,e.context,e.source,e.polarity,
                         e.status,e.functional,role.domain,role.target))
    m.pay(1+n);return tuple(tags)


def _construct_masks(tags,m,prior):
    n=len(tags);m.pay(2+2*n);rows=[0]*n;forbidden=[0]*n
    reused=checked=0;unchanged=[];runs=[];dirty=[]
    if prior is not None:
        old_tags,old_graph=prior
        m.pay(2+3*len(old_tags));old={t.id:(i,t) for i,t in enumerate(old_tags)}
        # Equality excludes only already-verified snapshot hashes. Every field
        # affecting classifier is compared. Sorted IDs imply monotone indices.
        for j,t in enumerate(tags):
            m.pay(6);found=old.get(t.id)
            if found is not None and found[1]==t:
                i=found[0];unchanged.append((i,j))
                if runs and i==runs[-1][0]+runs[-1][2] and j==runs[-1][1]+runs[-1][2]:
                    a,b,k=runs[-1];runs[-1]=(a,b,k+1)
                else:runs.append((i,j,1))
            else:dirty.append(j)
        m.pay(2+len(dirty));dirty_set=set(dirty)
        run_masks=[]
        for a,b,k in runs:
            m.pay(3,3);run_masks.append((a,b,(1<<k)-1))
        for i,j in unchanged:
            m.pay(4);positive=old_graph.rows[i];hard=old_graph.forbidden[i]
            for a,b,mask in run_masks:
                m.pay(1,8)
                rows[j]|=((positive>>a)&mask)<<b
                forbidden[j]|=((hard>>a)&mask)<<b
        m.pay(3);u=len(unchanged);reused=u*(u-1)//2
        for i in dirty:
            for j in range(n):
                m.pay(2)
                if j==i or (j<i and j in dirty_set):continue
                m.pay(1);kind=_pair_kind(tags[i],tags[j]);checked+=1
                if kind:
                    m.pay(1,4);target=forbidden if kind==2 else rows
                    target[i]|=1<<j;target[j]|=1<<i
    else:
        for i in range(n):
            for j in range(i+1,n):
                m.pay(1);kind=_pair_kind(tags[i],tags[j]);checked+=1
                if kind:
                    m.pay(1,4);target=forbidden if kind==2 else rows
                    target[i]|=1<<j;target[j]|=1<<i
    m.pay(5+3*n)
    if reused+checked!=n*(n-1)//2:raise AssertionError("frontier count")
    return tuple(t.id for t in tags),tuple(rows),tuple(forbidden),reused,checked,len(unchanged),len(runs)


def build_revision_chain(steps:tuple,*,owner:str,reuse:bool=True)->tuple[RevisionResult,...]:
    """Only this call can create its own previous graph; external receipts cannot seed it."""
    from .extraction import verify_current_view
    return _build_revision_chain(steps,owner,reuse,verify_current_view)


def _build_revision_chain(steps,owner,reuse,verify_current_view):
    # Private pinned-package test seam only. Public call cannot replace verifier.
    if type(steps) is not tuple or not 1<=len(steps)<=MAX_STEPS or type(reuse) is not bool:
        raise ValueError("bounded revision tuple")
    if type(owner) is not str or not owner:raise ValueError("owner")
    out=[];prior=None;anchor=None
    for step in steps:
        if type(step) is not RevisionInput or type(step.total_budget) is not int or step.total_budget<0:
            raise ValueError("revision input")
        world,view,vb,cap=step.world,step.view,step.verification_budget,step.total_budget
        verification=None;m=None;build_work=0
        generation=getattr(view,"generation","");scope=getattr(view,"context","");sv=getattr(view,"scope_version","")
        def finish(status,reason,graph=None,reused=0,checked=0,u=0,runs=0,route="none",entry=ENTRY):
            return RevisionResult(status,reason,owner,generation,scope,sv,graph,verification,
                                  entry+(m.work if m is not None else 0),build_work,cap,reused,checked,u,runs,route)
        if cap<ENTRY:
            out.append(finish("budget_exhausted","entry_budget",entry=0));prior=None;continue
        verification=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,cap-ENTRY)),owner=owner)
        if not verification.ok or not view.complete or len(view.edges)>MAX_VERTICES:
            out.append(finish("refused","current_view:"+verification.reason));prior=None;continue
        # Max old/new mask width used by transfer, even after removals.
        n=max(len(view.edges),len(prior[0]) if prior is not None and reuse else 0)
        m=_Meter(cap-ENTRY-verification.work_units,n)
        try:
            _pin(world,owner,generation,scope,sv,m)
            m.pay(6+len(view.roles)+len(view.seeds))
            sig=(view.context,view.roles,view.seeds,view.depth,view.domain_dispatch)
            m.need(anchor is None or sig==anchor,"revision_query_intent_or_order")
            tags=_materialize(world,view,m)
            active_prior=prior if reuse else None
            ids,rows,hard,reused,checked,u,runs=_construct_masks(tags,m,active_prior)
            build=build_selected_from_masks(ids,rows,hard,budget=m.budget-m.work)
            build_work=build.work
            if not build.ok:
                out.append(finish(build.status,"constructor:"+build.reason));prior=None;continue
            # Immutable actual owner snapshot re-pin after all assembly/validation.
            if m.work+build_work+8>m.budget:
                out.append(finish("budget_exhausted","final_pin_budget"));prior=None;continue
            _pin(world,owner,generation,scope,sv,m)
            out.append(finish("built","current_revision_masks",build.graph,reused,checked,u,runs,
                              "incremental" if active_prior is not None else "full"))
            anchor=sig;prior=(tags,build.graph) if reuse else None
        except _Budget:
            out.append(finish("budget_exhausted","revision_preflight_or_frontier"));prior=None
        except _Refuse as e:
            out.append(finish("refused",str(e)));prior=None
    return tuple(out)
