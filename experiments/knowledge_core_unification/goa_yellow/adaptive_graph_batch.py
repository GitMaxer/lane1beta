"""Experimental, explicit same-call graph-batch route choice.

Current graph admission remains inside V3. Features affect choice only, never
truth/certification. No default, native or persisted learner.
"""
from dataclasses import dataclass
from .qualified_graph_batch import (GraphBatchTask,GraphBatchRead, _check_inputs,_prepare,
    _pin_current,_max_topology_current,_max_mono_root_topology_audit_current,_interval_current,FINAL)
M='monochromatic_root_topology_audit'
T='cardinality_direct'

@dataclass(frozen=True)
class GraphRouteFeatures:
    n:int
    edges:int
    hard:int
    positive_permille:int
    hard_permille:int
    maxdegree_permille:int
    functional_permille:int
    role_concentration_permille:int
    source_concentration_permille:int
    subject_concentration_permille:int
    mono_lower:int
    mono_upper:int
    mono_upper_permille:int
    mono_lower_permille:int
    work:int

def mono_success_bounds(n,E,w):
    """Bounds for full successful mono maximum, not for triangle failure/fallback.
    c components in [1,n] for n>0; every mono edge in [0,E].
    Sum exactly the source's scalar/bit charges, with conservative scan bound.
    """
    base=2+w+n*(4+7*w)+4+4*w+n*(2+5*w)
    lo_components=int(n>0)*(2+5*w)
    hi_components=n*(2+5*w)
    if E:
        # scan 1..n rows, found edge, emit pair
        lo_out=(1+w)+(1+3*w)+1+(3+6*w)+3
        hi_out=n*(1+w)+(1+3*w)+1+(3+6*w)+3
    elif n:
        lo_out=hi_out=n*(1+w)+1+(2+w)+2
    else:lo_out=hi_out=1+1+1
    return base+lo_components+lo_out,base+hi_components+E*(3+5*w)+hi_out

def extract_features(graph,view,maxcap):
    n=graph.size;w=max(1,(n+63)//64)
    # Exact upfront reservation: fixed scalar shape/ratio/route calculations;
    # every row 2 bit counts + scalar accumulation/max; every EdgeRef counted
    # once in three independent local incidence tables and functional tally.
    fee=24+n*(4+2*w)+len(view.edges)*8
    if maxcap<fee:return None,0
    edge2=hard2=degree=0
    for positive,forbidden in zip(graph.rows,graph.forbidden):
        d=positive.bit_count();edge2+=d;hard2+=forbidden.bit_count();degree=max(degree,d)
    E=edge2//2;H=hard2//2
    roles={};sources={};subjects={};functional=0
    for e in view.edges:
        roles[e.predicate]=roles.get(e.predicate,0)+1;sources[e.source]=sources.get(e.source,0)+1
        subjects[e.subject]=subjects.get(e.subject,0)+1;functional+=int(e.functional)
    # account max scans as part of reservation: unique incidence tables <=3n,
    # total 8 edge scalar units include 3 table updates, 3 max inspections,
    # functional tally and iteration; standard work units not CPU instructions.
    def ratio(a,b):return 1000*a//max(1,b)
    lo,hi=mono_success_bounds(n,E,w)
    f=GraphRouteFeatures(n,E,H,ratio(edge2,n*(n-1)),ratio(hard2,n*(n-1)),ratio(degree,n-1),
        ratio(functional,n),ratio(max(roles.values(),default=0),n),ratio(max(sources.values(),default=0),n),
        ratio(max(subjects.values(),default=0),n),lo,hi,ratio(hi,maxcap-fee),ratio(lo,maxcap-fee),fee)
    return f,fee

FEATURES=('positive_permille','hard_permille','maxdegree_permille','functional_permille',
          'role_concentration_permille','source_concentration_permille','subject_concentration_permille',
          'mono_upper_permille','mono_lower_permille')
@dataclass(frozen=True)
class ExplicitRule:
    feature:str
    threshold:int
    direction:str
    def __post_init__(self):
        if self.feature not in FEATURES or type(self.threshold)is not int or self.threshold<0 or self.direction not in ('ge','lt'):
            raise ValueError('literal bounded route rule')
    def route(self,f):
        if self.direction=='ge': return T if getattr(f,self.feature)>=self.threshold else M
        return T if getattr(f,self.feature)<self.threshold else M
@dataclass(frozen=True)
class AdaptiveBatch:
    batch:GraphBatchRead
    chosen:str
    reason:str
    features:GraphRouteFeatures|None
    feature_work:int

def run_feature_arm(binding,world,task,*,extraction_budget,total_budget,rule=None,forced=None):
    """Detached explicit rule or paid fixed arm for evaluation.
    No unqualified caller graph/token accepted; all authority still V3.
    """
    if type(task)is not GraphBatchTask or task.maximum_method!=M or task.fallback:
        raise ValueError('explicit V3 dual objective base task')
    if (type(rule)is not ExplicitRule and rule is not None) or forced not in (None,M,T) or (rule is not None and forced is not None):
        raise ValueError('one explicit rule or fixed feature-charged comparator')
    _check_inputs(binding,world,task,extraction_budget,total_budget)
    q=task.request;s,v,g,costs=_prepare(binding,world,q,extraction_budget,total_budget,build=True)
    def finish(status,reason,maxr=None,interval=None,ms='unattempted',ins='unattempted',mw=0,iw=0,fw=0):
        r=GraphBatchRead(status,reason,task,maxr,interval,ms,ins,total_budget,maximum_work=mw,interval_work=iw,final_work=fw,**costs)
        if r.work>total_budget:raise AssertionError('paired graph budget')
        return r
    if s!='verified':return AdaptiveBatch(finish('unqualified',s),M,'preparation_refused',None,0)
    cap=total_budget-sum(costs[k]for k in costs if k!='graph_builds')-FINAL
    maxcap=cap*task.maximum_share//100
    f,fee=extract_features(g,v,maxcap)
    if f is None:chosen=M;why='feature_budget_abstain'
    else:chosen=forced or(rule.route(f)if rule else M);why='explicit_rule'if rule else'paid_static'
    maxbudget=maxcap-fee
    maximum=(_max_topology_current(world,v,q.owner,maxbudget)if chosen==T else _max_mono_root_topology_audit_current(world,v,g,q.owner,maxbudget))
    iwcap=cap-maximum.work-fee
    interval=_interval_current(g,v,iwcap,task.interval_method)
    if not _pin_current(binding,world,q):
        r=finish('unqualified','final_current_pin_mismatch',ms=maximum.status,ins=interval.status,mw=maximum.work+fee,iw=interval.work,fw=FINAL)
    else:
        m=maximum if maximum.independently_optimal else None;i=interval if interval.ok else None
        status='complete_both' if m is not None and i is not None else 'partial_verified' if m is not None or i is not None else 'unqualified'
        r=finish(status,'explicit_distinct_structural_objectives',m,i,maximum.status,interval.status,maximum.work+fee,interval.work,FINAL)
    return AdaptiveBatch(r,chosen,why,f,fee)
