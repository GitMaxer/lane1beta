"""Detached explicit same-call maximum + k3 interval, one paid current graph.

No caller graph, previous certificate, token or qualification boolean. Both
objectives must be explicitly requested. Independent proofs remain structural,
relaxed lower only hypothesis. No HKB/state/native write or auto selection.
"""
from dataclasses import dataclass,replace
from .extraction import (GraphRequest,GraphView,ExtractionBudget,extract_view,
                        verify_current_view,matches_direct_view_request,StaleSnapshot)
from .hkb_direct import HKBReadBinding,_binding_current
from .view_representation_selector import _from_verified_edges,ENTRY_FEE
from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
from .monochromatic_triangle import solve_mono_direct
from .root_certificate import root_certificate_max_clique
from .budget_audit import audit_root_certificate
from .cardinality_topology import _P,_topology,_audit
from .direct_relaxed_interval import direct_lower,direct_upper,_output_cost,DirectInterval
from .disjoint_hard_cover import _disjoint_upper
from .operators import MAX_VERTICES

OBJECTIVES=('maximum_compatibility','kplex_interval_k3')
MAX_METHODS=('monochromatic','root_certificate','cardinality_direct','monochromatic_topology','monochromatic_root_topology_audit')
INTERVAL_METHODS=('direct_cover','disjoint_cover')
ENTRY=16
FINAL=12

@dataclass(frozen=True)
class GraphBatchTask:
    request:GraphRequest
    objectives:tuple[str,...]
    maximum_share:int
    maximum_method:str
    interval_method:str
    fallback:bool=False
    def __post_init__(self):
        q=self.request
        if (type(q)is not GraphRequest or type(self.objectives)is not tuple or self.objectives!=OBJECTIVES or
                type(self.maximum_share)is not int or not 1<=self.maximum_share<=99 or
                type(self.maximum_method)is not str or self.maximum_method not in MAX_METHODS or
                type(self.interval_method)is not str or self.interval_method not in INTERVAL_METHODS or
                type(self.fallback)is not bool or self.fallback and self.maximum_method!='monochromatic' or
                type(q.expected_scope_version)is not str or not q.expected_scope_version.strip() or
                not q.subjects or q.cue or q.depth!=1 or len(q.subjects)>MAX_VERTICES or len(q.roles)>16):
            raise ValueError('explicit pinned typed same-call max + k3 interval task required')

@dataclass(frozen=True)
class MaximumObjective:
    status:str
    work:int
    witness:tuple[str,...]=()
    count:int|None=None
    independently_optimal:bool=False
    evidence:object|None=None
    audit:object|None=None
    epistemic_kind:str='compatibility_witness'
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

@dataclass(frozen=True)
class GraphBatchRead:
    status:str
    reason:str
    task:GraphBatchTask
    maximum:MaximumObjective|None
    interval:DirectInterval|None
    maximum_status:str
    interval_status:str
    budget:int
    entry_work:int=0
    extraction_work:int=0
    request_work:int=0
    verification_work:int=0
    graph_work:int=0
    maximum_work:int=0
    interval_work:int=0
    final_work:int=0
    graph_builds:int=0
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False
    @property
    def work(self):return self.entry_work+self.extraction_work+self.request_work+self.verification_work+self.graph_work+self.maximum_work+self.interval_work+self.final_work
    @property
    def complete(self):return self.status=='complete_both'


def _binding(binding,world):
    return type(binding)is HKBReadBinding and _binding_current(binding) and type(world)is binding.map_type


def _pin_current(binding,world,q):
    return _binding(binding,world) and world.version==q.generation and world.scope_versions.get(q.context)==q.expected_scope_version


def _types(binding):
    core=binding.read_fn.__globals__;f=core.get('Fact');r=core.get('Role')
    if type(f)is not type or type(r)is not type:raise ValueError('exact HKB component types required')
    return dict(expected_fact_type=f,expected_role_type=r)


def maximum_on_verified_graph(graph,budget,*,method='monochromatic',fallback=False):
    """Detached structural helper: caller's INTERNAL graph already verified.

    This API does not claim HKB owner/view admission. Never pass an externally
    asserted prebuilt graph into a public HKB dispatch. Batch owns that step.
    """
    if type(budget)is not int or budget<0 or type(fallback)is not bool or method not in ('monochromatic','root_certificate') or fallback and method!='monochromatic':raise ValueError('explicit graph maximum method')
    used=0
    if method=='monochromatic':
        d=solve_mono_direct(graph,budget,objective='maximum');used=d.work
        if d.complete and d.independently_complete:
            return MaximumObjective('verified',used,d.witness,d.maximum,True,d)
        if d.status!='not_qualified' or not fallback:return MaximumObjective(d.status,used)
    cap=budget-used;r=root_certificate_max_clique(graph,cap);a=audit_root_certificate(graph,r,solver_budget=cap,audit_budget=cap-r.search.work)
    used+=r.search.work+a.work
    if a.ok and a.independently_certified and r.search.complete:
        return MaximumObjective('verified',used,r.search.witness,len(r.search.witness),True,r,a)
    return MaximumObjective('algorithm_only' if a.ok and r.search.complete else 'unqualified_root',used)


def _max_topology_current(world,view,owner,budget):
    # Private same-call reuse, no verifier injection or external receipt. Same
    # source/proposition topology preparation and independent actual audit as
    # standalone direct cardinality, without repeating already verified slot closure.
    m=_Meter(budget,len(view.edges));entries=[];role_cache={};used=0
    try:
        m.pay(8);_pin(world,owner,view.generation,view.context,view.scope_version,m)
        for e in view.edges:
            m.pay(6);role=role_cache.get(e.predicate)
            if role is None:m.pay(4);role=world.schema.get(e.predicate);role_cache[e.predicate]=role
            m.need(role is not None and role.functional==e.functional and e.context==view.context and e.version==view.generation and e.scope_version==view.scope_version and e.polarity==1 and e.status=='observation','current_edge_pin')
            entries.append(_P(e.id,e.source,(e.subject,e.predicate,e.object),e.functional,role.domain,role.target))
        used=m.work;m=_Meter(budget-used,len(entries));ws,count,_=_topology(entries,m,False)
        used+=m.work;m=_Meter(budget-used,len(entries));a=_audit(world,view,owner,ws,count,m,True,True)
        return MaximumObjective('verified',used+m.work,ws,count,True,None,a)
    except (_Budget,_Refuse)as ex:return MaximumObjective('unqualified_topology:'+str(ex),used+m.work)


def _max_mono_topology_current(world,view,graph,owner,budget):
    """Explicit alternative fallback, only inside this verified view+graph call.

    No fresh graph build, verifier receipt spoofing, automatic root substitution
    or topology after a truncated certificate. Charge both exact attempts.
    """
    d=solve_mono_direct(graph,budget,objective='maximum')
    if d.complete and d.independently_complete:
        return MaximumObjective('verified',d.work,d.witness,d.maximum,True,d)
    if d.status!='not_qualified':return MaximumObjective(d.status,d.work)
    t=_max_topology_current(world,view,owner,budget-d.work)
    if t.independently_optimal:return replace(t,work=t.work+d.work,evidence=d)
    return MaximumObjective('topology_fallback:'+t.status,t.work+d.work)

def _max_mono_root_topology_audit_current(world,view,graph,owner,budget):
    """Keep exact certified root winners, audit only verified unresolved bound.

    This is an explicit distinct batch method. Topology independent audit uses
    actual current row/source inventory on the same verified view. It must
    establish exact upper equal to the existing audited witness cardinality.
    No producer topology solve, new graph, or external receipt accepted.
    """
    d=solve_mono_direct(graph,budget,objective='maximum')
    if d.complete and d.independently_complete:return MaximumObjective('verified',d.work,d.witness,d.maximum,True,d)
    if d.status!='not_qualified':return MaximumObjective(d.status,d.work)
    cap=budget-d.work;r=root_certificate_max_clique(graph,cap)
    a=audit_root_certificate(graph,r,solver_budget=cap,audit_budget=cap-r.search.work)
    used=d.work+r.search.work+a.work
    if a.ok and a.independently_certified and r.search.complete:
        return MaximumObjective('verified',used,r.search.witness,len(r.search.witness),True,r,a)
    if not(a.ok and r.search.complete):return MaximumObjective('unqualified_root',used)
    m=_Meter(budget-used,len(view.edges))
    try:
        independent=_audit(world,view,owner,r.search.witness,len(r.search.witness),m,True,False)
        if independent.exact_upper!=len(r.search.witness):
            return MaximumObjective('inconsistent_exact_topology_upper',used+m.work)
        return MaximumObjective('verified',used+m.work,r.search.witness,len(r.search.witness),True,(d,r),(a,independent))
    except (_Budget,_Refuse)as ex:return MaximumObjective('unqualified_topology_audit:'+str(ex),used+m.work)

def _interval_current(graph,view,budget,method):
    w=max(1,(graph.size+63)//64);minlower=_output_cost(0,0,w);minupper=5+w if method=='direct_cover'else 9+2*w
    if budget<minlower+minupper:return DirectInterval('budget_exhausted','interval_escrow',None,None,0,budget)
    lower=direct_lower(graph,max(minlower,min(budget//2,budget-minupper)),k=3)
    if not lower.ok:return DirectInterval('refused','lower_audit',lower,None,0,budget)
    available=budget-lower.total
    upper=direct_upper(graph,available,k=3) if method=='direct_cover'else _disjoint_upper(graph,view,available,3,None,None,'functional_disjoint')
    if not upper.ok or len(lower.witness)>upper.upper:return DirectInterval('refused','upper_audit',lower,upper,0,budget)
    return DirectInterval('verified','current_structural_k3_interval',lower,upper,0,budget)


def _prepare(binding,world,q,eb,budget,*,build):
    """Internal preparation shared by batch and exact separate control.

    Returns ephemeral current view/graph only to synchronous caller inside this
    module; no public capability or externally accepted graph. Costs explicit.
    """
    costs=dict(entry_work=0,extraction_work=0,request_work=0,verification_work=0,graph_work=0,graph_builds=0);v=g=None
    def rem():return budget-sum(costs[k]for k in costs if k!='graph_builds')-FINAL
    if budget<ENTRY+FINAL:return 'entry_budget',v,g,costs
    costs['entry_work']=ENTRY
    if not _pin_current(binding,world,q):return 'stale_or_unbound_hkb',v,g,costs
    try:types=_types(binding)
    except ValueError:return 'unavailable_actual_types',v,g,costs
    grant=min(eb.max_work_units,rem())
    try:v=extract_view(world,q,replace(eb,max_work_units=grant),owner=q.owner,**types)
    except (ValueError,TypeError,AttributeError,StaleSnapshot)as ex:
        # No partial ledger exposed on exceptional exit; charge its entire
        # bounded grant conservatively rather than treat unknown work free.
        costs['extraction_work']=grant;return 'extraction:'+str(ex),None,None,costs
    costs['extraction_work']=v.cost.work_units
    if not v.complete:return 'incomplete_current_view',v,g,costs
    if type(v)is not GraphView or type(v.roles)is not tuple or type(v.seeds)is not tuple or len(v.roles)>16 or len(v.seeds)>MAX_VERTICES or len(v.edges)>MAX_VERTICES:return 'malformed_view_shape',v,g,costs
    fee=32+len(q.roles)+len(q.subjects)+len(v.roles)+len(v.seeds)
    if rem()<fee:return 'request_binding_budget',v,g,costs
    costs['request_work']=fee
    if not matches_direct_view_request(v,q,q.expected_scope_version):return 'foreign_requested_view',v,g,costs
    if rem()<0:return 'verification_budget',v,g,costs
    grant=min(eb.max_work_units,rem())
    try:check=verify_current_view(world,v,replace(eb,max_work_units=grant),owner=q.owner,**types)
    except (ValueError,TypeError,AttributeError,StaleSnapshot)as ex:
        costs['verification_work']=grant;return 'verification:'+str(ex),v,g,costs
    costs['verification_work']=check.work_units
    if not check.ok:return 'current_view:'+check.reason,v,g,costs
    if build:
        if rem()<ENTRY_FEE:return 'graph_entry_budget',v,g,costs
        grant=rem()
        try:rep,_=_from_verified_edges(world,v,q.owner,grant)
        except (ValueError,TypeError,AttributeError,StaleSnapshot)as ex:
            costs['graph_work']=grant;return 'graph:'+str(ex),v,g,costs
        costs['graph_work']=rep.work
        if not rep.ok:return 'graph:'+rep.reason,v,g,costs
        g=rep.graph;costs['graph_builds']=1
    return 'verified',v,g,costs


def _check_inputs(binding,world,task,eb,budget):
    if type(task)is not GraphBatchTask or type(eb)is not ExtractionBudget or type(budget)is not int or budget<0:
        raise ValueError('explicit batch task, bounded extraction and work required')
    # Detached experiment permits larger direct seed count, but local graph
    # shapes are bounded independently of caller's larger HKB map.
    if eb.max_edges>MAX_VERTICES or eb.max_rows>MAX_VERTICES or eb.max_seeds>MAX_VERTICES or eb.max_roles>16 or eb.max_nodes>2*MAX_VERTICES+16:
        raise ValueError('bounded local graph shape required')


def read_graph_batch(binding,world,task,*,extraction_budget,total_budget):
    _check_inputs(binding,world,task,extraction_budget,total_budget)
    q=task.request;s,v,g,costs=_prepare(binding,world,q,extraction_budget,total_budget,build=True)
    def finish(status,reason,maxr=None,interval=None,ms='unattempted',ins='unattempted',mw=0,iw=0,fw=0):
        r=GraphBatchRead(status,reason,task,maxr,interval,ms,ins,total_budget,maximum_work=mw,interval_work=iw,final_work=fw,**costs)
        if r.work>total_budget:raise AssertionError('paired graph budget')
        return r
    if s!='verified':return finish('unqualified',s)
    cap=total_budget-sum(costs[k]for k in costs if k!='graph_builds')-FINAL
    maxcap=cap*task.maximum_share//100
    if task.maximum_method=='cardinality_direct':maximum=_max_topology_current(world,v,q.owner,maxcap)
    elif task.maximum_method=='monochromatic_topology':maximum=_max_mono_topology_current(world,v,g,q.owner,maxcap)
    elif task.maximum_method=='monochromatic_root_topology_audit':maximum=_max_mono_root_topology_audit_current(world,v,g,q.owner,maxcap)
    else:maximum=maximum_on_verified_graph(g,maxcap,method=task.maximum_method,fallback=task.fallback)
    interval=_interval_current(g,v,cap-maximum.work,task.interval_method)
    if not _pin_current(binding,world,q):return finish('unqualified','final_current_pin_mismatch',ms=maximum.status,ins=interval.status,mw=maximum.work,iw=interval.work,fw=FINAL)
    m=maximum if maximum.independently_optimal else None;i=interval if interval.ok else None
    status='complete_both' if m is not None and i is not None else 'partial_verified' if m is not None or i is not None else 'unqualified'
    return finish(status,'explicit_distinct_structural_objectives',m,i,maximum.status,interval.status,maximum.work,interval.work,FINAL)


def read_separate_control(binding,world,task,*,extraction_budget,total_budget):
    """Exact separate full-current requests comparator, no shared graph/view."""
    _check_inputs(binding,world,task,extraction_budget,total_budget);q=task.request
    cap=total_budget*task.maximum_share//100;s,v,_,a=_prepare(binding,world,q,extraction_budget,cap,build=False);ma=0;fa=0;maxr=None;ms=s
    def sumc(d):return sum(d[k]for k in d if k!='graph_builds')
    if s=='verified':
        x=_max_topology_current(world,v,q.owner,cap-sumc(a)-FINAL);ma=x.work;fa=FINAL;ms=x.status
        if x.independently_optimal and _pin_current(binding,world,q):maxr=x
    remaining=total_budget-sumc(a)-ma-fa;s,v,g,b=_prepare(binding,world,q,extraction_budget,remaining,build=True);iw=fb=0;intr=None;ins=s
    if s=='verified':
        y=_interval_current(g,v,remaining-sumc(b)-FINAL,task.interval_method);iw=y.work;fb=FINAL;ins=y.status
        if y.ok and _pin_current(binding,world,q):intr=y
    costs={k:a[k]+b[k]for k in a}
    if not _pin_current(binding,world,q):maxr=intr=None
    status='complete_both'if maxr is not None and intr is not None else 'partial_verified'if maxr is not None or intr is not None else'unqualified'
    r=GraphBatchRead(status,'separate_full_current_control',task,maxr,intr,ms,ins,total_budget,maximum_work=ma,interval_work=iw,final_work=fa+fb,**costs)
    if r.work>total_budget:raise AssertionError('separate graph budget')
    return r


def read_topology_first_control(binding,world,task,*,extraction_budget,total_budget):
    """Strong same-call static control: graph-free exact max before graph build.

    Shared verified view retained only in this call. On graph build refusal,
    already independently optimal max can still be returned under final pin.
    Caller objective is the same; explicit order chosen for this control only.
    """
    _check_inputs(binding,world,task,extraction_budget,total_budget);q=task.request
    s,v,_,costs=_prepare(binding,world,q,extraction_budget,total_budget,build=False)
    def sumc():return sum(x for k,x in costs.items()if k!='graph_builds')
    if s!='verified':return GraphBatchRead('unqualified',s,task,None,None,'unattempted','unattempted',total_budget,**costs)
    cap=total_budget-sumc()-FINAL;ma=_max_topology_current(world,v,q.owner,cap*task.maximum_share//100)
    rem=cap-ma.work;intr=None;iw=0;ins='graph_entry_budget'
    if rem>=ENTRY_FEE:
        try:rep,_=_from_verified_edges(world,v,q.owner,rem);costs['graph_work']=rep.work
        except (ValueError,TypeError,AttributeError,StaleSnapshot):rep=None;costs['graph_work']=rem
        if rep is not None and rep.ok:
            costs['graph_builds']=1
            interval=_interval_current(rep.graph,v,rem-rep.work,task.interval_method);iw=interval.work;ins=interval.status
            if interval.ok:intr=interval
        else:ins='graph_unqualified'if rep is None else rep.reason
    maxr=ma if ma.independently_optimal else None
    if not _pin_current(binding,world,q):maxr=intr=None
    status='complete_both'if maxr is not None and intr is not None else'partial_verified'if maxr is not None or intr is not None else'unqualified'
    r=GraphBatchRead(status,'same_call_topology_first_static',task,maxr,intr,ma.status,ins,total_budget,maximum_work=ma.work,interval_work=iw,final_work=FINAL,**costs)
    if r.work>total_budget:raise AssertionError('topology first graph budget')
    return r
