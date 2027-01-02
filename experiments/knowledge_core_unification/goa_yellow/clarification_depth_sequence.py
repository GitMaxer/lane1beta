"""Bounded same-call immutable verified clarification menu reuse.

External candidate batch and authorized menu are independently verified once
within this call. Each depth is separately produced and independently
replayed against actual current HKB slots/tree; no external receipt, cross-
revision state, answer, identity, native action or HKB write.
"""
from dataclasses import dataclass,replace
try:
    from .navigation_clarification import (AuthorizedQuestion,ClarificationBudget,_Meter,_Limit,_Invalid,_menu_views,_Model,_verify_conditional_tree)
    from .navigation_screen import read_screened_navigation,_identity
    from .navigation_read import NavigationIntent
    from .extraction import NavigationBatch
    from .law_catalog import MAX_WORK
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.navigation_clarification import (AuthorizedQuestion,ClarificationBudget,_Meter,_Limit,_Invalid,_menu_views,_Model,_verify_conditional_tree)
    from experiments.knowledge_core_unification.goa_yellow.navigation_screen import read_screened_navigation,_identity
    from experiments.knowledge_core_unification.goa_yellow.navigation_read import NavigationIntent
    from experiments.knowledge_core_unification.goa_yellow.extraction import NavigationBatch
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import MAX_WORK

@dataclass(frozen=True)
class DepthOffer:
    depth:int
    method:str
    budget:int
    def __post_init__(self):
        if type(self.depth) is not int or not 1<=self.depth<=6 or self.method not in ('exact','bounded_exact','greedy','role_order') or type(self.budget) is not int or not 0<=self.budget<=MAX_WORK:raise ValueError('explicit bounded depth stage required')

@dataclass(frozen=True)
class DepthStage:
    depth:int
    method:str
    status:str
    reason:str
    tree:object|None
    conditional_worst_remaining:int|None
    qualified:bool
    optimal_conditional_minimax:bool
    work:int
    navigation_work:int
    menu_work:int
    search_work:int
    independent_replay_work:int
    identity_work:int
    reused_navigation:bool
    reused_menu:bool
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class ClarificationDepthSequence:
    status:str
    reason:str
    navigation:object|None
    partitions:tuple
    stages:tuple[DepthStage,...]
    best_stage:int|None
    budget:int
    work_units:int
    final_current_pin_verified:bool
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False


def clarify_depth_sequence(binding,world,intent,navigation,*,menu,offers,total_work_units,limits=ClarificationBudget(),navigation_method='exact'):
    """One call; explicit nondecreasing depth offers with pooled hard cap.

    Actual independently verified candidate navigation may be reused if menu
    preparation defers. Only fully built immutable independently verified
    menu partitions retained. Every qualified stage receives fresh independent
    actual slot/tree verification; no transport of a cached verdict. Failure
    leaves preceding qualified stage intact unless authority/current pin fails.
    """
    if type(intent) is not NavigationIntent or type(navigation) is not NavigationBatch or type(menu) is not tuple or type(limits) is not ClarificationBudget or len(menu)>limits.max_questions or type(offers) is not tuple or not 1<=len(offers)<=6 or any(type(x) is not DepthOffer or x.depth>limits.max_depth for x in offers) or any(a.depth>b.depth for a,b in zip(offers,offers[1:])) or any(type(x) is not AuthorizedQuestion for x in menu) or len(set(menu))!=len(menu):raise ValueError('bounded authorized menu and nondecreasing depth offers required')
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('explicit pooled work cap')
    q=intent.request;scope=world.scope_versions.get(q.context,'');scope_pins=tuple((x.context,x.scope_version) for x in menu)
    nav=None;partitions=None;candidates=();work=0;stages=[];best=None
    def current():return _identity(binding,world,q,navigation,scope) and all(world.scope_versions.get(ctx,'')==pin for ctx,pin in scope_pins)
    def finish(status,why,ok):
        nonlocal nav,partitions,best
        if not ok:
            nav=None;partitions=None;best=None
            # Stale/invalid authority cannot publish earlier tree or candidate
            # values even if it qualified before a current pin failure.
            out=tuple(replace(x,tree=None,qualified=False,optimal_conditional_minimax=False,conditional_worst_remaining=None) for x in stages)
        else:out=tuple(stages)
        if work>total_work_units:raise AssertionError('pooled clarification cap exceeded')
        return ClarificationDepthSequence(status,why,nav,partitions if best is not None else (),out,best,total_work_units,work,ok and best is not None)
    if not current():return finish('refused','foreign_or_stale_current_menu',False)
    fee=4+len(menu)
    for offer in offers:
        grant=min(offer.budget,total_work_units-work)
        if grant<fee:stages.append(DepthStage(offer.depth,offer.method,'deferred','final_current_pin_reserve',None,None,False,False,0,0,0,0,0,0,nav is not None,partitions is not None));continue
        m=_Meter(grant-fee);nw=mw=sw=vw=0;tree=None;worst=None;ok=False;status='deferred';why='work_budget'
        reused_nav=nav is not None;reused_menu=partitions is not None
        try:
            if not current():raise _Invalid('stage_current_pin_mismatch')
            if nav is None:
                fresh=read_screened_navigation(binding,world,intent,navigation,budget=m.rem,method=navigation_method);nw=fresh.work_units;m.pay(nw)
                if not fresh.verified_candidate_set or not fresh.read.selected_batch_complete:
                    if fresh.read.status.startswith('refused'):raise _Invalid('current_candidate_refused:'+fresh.read.reason)
                    raise _Limit('complete_independent_candidate_batch_required')
                nav=fresh;candidates=tuple(a.subject for a in nav.read.alternatives)
                if len(candidates)<=1:raise _Invalid('multiple_current_candidates_required')
            if partitions is None:
                before=m.work
                try:pp,pins=_menu_views(world,q,menu,candidates,limits,m)
                finally:mw=m.work-before
                if any(world.scope_versions.get(ctx,'')!=pin for ctx,pin in pins):raise _Invalid('menu_current_pin_mismatch')
                # Frozen dataclasses/tuples from actual independently checked
                # local views. No model choices or tree output stored here.
                partitions=pp
            before=m.work
            try:
                model=_Model(partitions,candidates,replace(limits,max_depth=offer.depth),m)
                worst=model.decide(offer.method);tree=model.tree(model.full,model.menu,offer.depth)
            finally:sw=m.work-before
            before=m.work
            try:replay=_verify_conditional_tree(world,menu,partitions,tree,candidates,offer.depth,m)
            finally:vw=m.work-before
            if replay!=worst:raise _Invalid('clarification_tree_worst_mismatch')
            ok=True;status='clarification_complete' if tree.question_index is not None else 'no_informative_question';why='conditional_observed_response_only_no_identity'
        except _Limit as e:why=str(e);tree=None;worst=None
        except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:status='refused';why=str(e);tree=None;worst=None;ok=False
        # All actual preparation/search/replay costs + reserved current-pin
        # check counted, including failed attempts. No API accepts result as
        # future reusable authorization; only same invocation local tuple.
        used=m.work+fee;work+=used
        if not current():status='refused';why='final_current_pin_mismatch';tree=None;worst=None;ok=False
        r=DepthStage(offer.depth,offer.method,status,why,tree,worst,ok,ok and offer.method in ('exact','bounded_exact'),used,nw,mw,sw,vw,fee,reused_nav,reused_menu)
        assert used<=grant and used==nw+mw+sw+vw+fee
        stages.append(r)
        if status=='refused':return finish('refused',why,False)
        if ok and (best is None or (worst,-offer.depth)<(stages[best].conditional_worst_remaining,-stages[best].depth)):best=len(stages)-1
    if not current():return finish('refused','final_current_pin_mismatch',False)
    return finish('qualified_sequence' if best is not None else 'unqualified_sequence','same_current_menu_depth_escalation',True)
