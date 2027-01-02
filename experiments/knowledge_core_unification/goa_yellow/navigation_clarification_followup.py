"""One-use, read-only followup to a conditional clarification question.

No external response authenticates identity. A current observed value may
conditionally retain candidates, including unresolved wildcard subjects.
Re-screen all geometry and rederive every authorized current slot; reuse
only prior query-local conditional tree structure, never old HKB refs or facts.
"""
from dataclasses import dataclass,replace
from types import MappingProxyType
from .navigation_screen import read_screened_navigation,_identity
from .navigation_clarification import (
    AuthorizedQuestion,ClarificationBudget,ClarificationNode,QuestionPartition,
    ObservedAnswerPartition,clarify_navigation,_menu_views,_verify_conditional_tree,
    _Model,_Meter,_Limit,_Invalid)
from .navigation_read import NavigationIntent
from .extraction import _name
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class ClarificationResponse:
    question:AuthorizedQuestion
    generation:str
    value:str
    observation_ids:tuple[str,...]=()
    def __post_init__(self):
        if (type(self.question)is not AuthorizedQuestion or not _name(self.generation) or len(self.generation)>128
            or not _name(self.value) or len(self.value)>1024 or type(self.observation_ids)is not tuple
            or len(self.observation_ids)>256 or any(not _name(x) or len(x)>1024 for x in self.observation_ids)
            or len(set(self.observation_ids))!=len(self.observation_ids)):
            raise ValueError('explicit bounded current response question/value/generation/receipt IDs required')

@dataclass(frozen=True)
class FollowupResult:
    status:str
    reason:str
    response_status:str
    navigation:object
    current_partitions:tuple[QuestionPartition,...]
    tree:ClarificationNode|None
    initial_candidates:tuple[str,...]
    conditional_candidates:tuple[str,...]
    conditional_worst_remaining:int
    response_currently_observed:bool
    response_receipts_verified:bool
    reused_structure:bool
    optimal_conditional_minimax:bool
    final_current_pin_verified:bool
    work_units:int
    menu_work:int
    response_work:int
    search_work:int
    independent_replay_work:int
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    verified_response_partition:QuestionPartition|None=None

def _query_sig(intent):
    q=intent.request
    return (q.owner,q.context,q.roles,q.depth,q.cue,q.active_zones,q.min_score,q.domain_dispatch,
            intent.source_group,intent.object,intent.max_candidates,intent.max_seeds)

def _menu_sig(menu):
    return tuple((q.context,q.role,q.source_group) for q in menu)

def _head_sig(world,nav,m=None):
    out=[]
    for a in nav.read.alternatives:
        if m:m.pay(1+len(a.observations)+len(a.selected_source_ids)+len(a.values))
        out.append((a.subject,world.entities.get(a.subject),a.zone,a.score,a.status,a.reason,a.values,a.selected_source_ids,
                    tuple((e.id,e.subject,e.predicate,e.object,e.context,e.source,e.scope_version) for e in a.observations)))
    return tuple(out)

_ISSUE_KEY=object()

def _clone_tree(t):
    return ClarificationNode(t.candidates,t.question_index,tuple((v,_clone_tree(c)) for v,c in t.observed_children),t.abstain_candidates)

class ClarificationSession:
    """Trusted same-process query-local one-use continuation, no Map retained."""
    __slots__=('_binding','_token','_query','_menu','_scope','_head','_semantic','_tree','_limits','_used','_asked','_retained')
    def __init__(self,binding,token,intent,menu,limits,prior,scope,world,retain_structure,*,_key):
        if _key is not _ISSUE_KEY:raise ValueError('session issued internally only')
        self._binding=binding;self._token=token;self._query=_query_sig(intent);self._menu=tuple(replace(q) for q in menu);self._scope=scope
        self._head=_head_sig(world,prior.navigation);self._asked=prior.tree.question_index;self._retained=retain_structure
        self._semantic=tuple(MappingProxyType({o.subject:(o.status,o.values) for o in p.observations}) for p in prior.partitions) if retain_structure else ()
        self._tree=_clone_tree(prior.tree) if retain_structure else None;self._limits=replace(limits);self._used=False
    def __reduce__(self):raise TypeError('nonserializable query-local clarification session')

@dataclass(frozen=True)
class ClarificationSessionIssue:
    result:object
    session:ClarificationSession|None
    issue_work:int

def issue_clarification_session(binding,world,intent,navigation,*,menu,token,total_work_units,limits=ClarificationBudget(),method='bounded_exact',retain_structure=True):
    if token is None or type(retain_structure)is not bool or method not in ('exact','bounded_exact'):raise ValueError('unique query token and exact initial planner required')
    prior=clarify_navigation(binding,world,intent,navigation,menu=menu,total_work_units=total_work_units,limits=limits,method=method)
    if not prior.final_current_pin_verified or not prior.tree_independently_verified or prior.tree is None or prior.tree.question_index is None:
        return ClarificationSessionIssue(prior,None,prior.work_units)
    # Exact query-local structural receipt; charge traversal before retaining.
    m=_Meter(total_work_units-prior.work_units)
    try:
        m.pay(4+64+len(intent.request.roles)+len(intent.request.active_zones)+len(menu))
        for a in prior.navigation.read.alternatives:m.pay(1+len(a.observations)+len(a.selected_source_ids)+len(a.values))
        if retain_structure:
            for p in prior.partitions:
                m.pay(len(p.observations))
                for o in p.observations:m.pay(len(o.values))
            m.pay(2*prior.output_nodes)
        session=ClarificationSession(binding,token,intent,menu,limits,prior,world.scope_versions.get(intent.request.context,''),world,retain_structure,_key=_ISSUE_KEY)
        return ClarificationSessionIssue(prior,session,prior.work_units+m.work)
    except _Limit:return ClarificationSessionIssue(prior,None,prior.work_units+m.work)

def _restrict(partitions,candidates,m):
    m.pay(len(candidates));keep=set(candidates);out=[]
    for p in partitions:
        m.pay(len(p.observations));obs=tuple(o for o in p.observations if o.subject in keep)
        if tuple(o.subject for o in obs)!=candidates:raise _Invalid('conditional_partition_candidate_order')
        wildcard={o.subject for o in obs if o.status!='observed'};answers={}
        for o in obs:
            m.pay()
            if o.status=='observed':
                for v in o.values:m.pay();answers.setdefault(v,set()).add(o.subject)
        m.pay(len(answers)*(1+len(answers).bit_length())+len(candidates))
        branches=[]
        for v,subjects in sorted(answers.items()):
            m.pay(2*len(candidates));branches.append(ObservedAnswerPartition(v,
                tuple(s for s in candidates if s in subjects),tuple(s for s in candidates if s in subjects or s in wildcard)))
        out.append(QuestionPartition(p.question,obs,tuple(branches),tuple(s for s in candidates if s in wildcard),candidates))
    return tuple(out)

def _response_current(p,response,m):
    m.pay(len(p.observed_branches));matching=next((x for x in p.observed_branches if x.value==response.value),None)
    if matching is None:return None,False,'response_not_currently_observed'
    ids=set()
    for obs in p.observations:
        m.pay(1+len(obs.values))
        if obs.status!='observed' or response.value not in obs.values:continue
        m.pay(len(obs.current_edges))
        for e in obs.current_edges:
            if (e.object==response.value and e.version==response.generation and e.scope_version==response.question.scope_version
                and e.context==response.question.context and e.predicate==response.question.role
                and (response.question.source_group is None or e.source==response.question.source_group)):
                ids.add(e.id)
    m.pay(len(response.observation_ids))
    if response.observation_ids and not set(response.observation_ids)<=ids:return None,False,'response_receipt_not_current'
    if not ids:return None,False,'response_not_currently_observed'
    return matching.conditional_candidates,bool(response.observation_ids),'response_current_hkb_conditional_only'

def _assert_unused(tree,excluded,limits,m):
    # Independent exclusion and output-bound replay; prior root cannot recur.
    count=0
    def check(t):
        nonlocal count
        m.pay();count+=1
        if count>limits.max_tree_nodes:raise _Limit('followup_tree_node_limit')
        if t.question_index in excluded:raise _Invalid('answered_question_reused')
        for _,child in t.observed_children:check(child)
    check(tree)

def followup_clarification(session,binding,world,intent,navigation,*,menu,response,token,total_work_units,method='reuse',limits=None):
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK or method not in ('reuse','fresh'):
        raise ValueError('bounded explicit followup method/work required')
    if type(session)is not ClarificationSession or type(intent)is not NavigationIntent or type(response)is not ClarificationResponse:
        raise ValueError('local issued session, current navigation intent and response required')
    if limits is None:limits=session._limits
    if type(limits)is not ClarificationBudget or type(menu)is not tuple or len(menu)>limits.max_questions or any(type(q)is not AuthorizedQuestion for q in menu) or len(set(menu))!=len(menu):
        raise ValueError('explicit distinct authorized current question menu required')
    m=_Meter(total_work_units);nav=None;initial=conditioned=();parts=();response_status='response_not_verified';observed=receipts=reused=False
    pw=aw=sw=rw=0;reserve=False;consumed=False;response_partition=None
    def finish(status,reason,tree=None,worst=0,ok=False):
        assert m.work<=total_work_units
        result=FollowupResult(status,reason,response_status,nav,parts if ok else (),tree,initial,conditioned if ok else (),
            worst,observed and ok,receipts and ok,reused and ok,ok,ok,m.work,pw,aw,sw,rw,
            verified_response_partition=response_partition if observed and ok else None)
        if consumed:
            # One-use structural state discarded, no stale HKB-derived
            # signatures cached for another question/query.
            session._tree=None;session._semantic=();session._head=();session._menu=();session._query=()
        return result
    # Python same-process trusted session/token; no serializable or reusable
    # authority, no old Map. Owner mismatch cannot trigger fresh foreign read.
    try:m.pay(4)
    except _Limit:return finish('deferred','session_check_budget')
    if session._used or token is not session._token or binding is not session._binding or intent.request.owner!=session._query[0]:
        return finish('refused','foreign_or_consumed_session')
    session._used=True;consumed=True
    nav=read_screened_navigation(binding,world,intent,navigation,budget=m.rem,method='exact');m.pay(nav.work_units)
    if not nav.verified_candidate_set or not nav.read.selected_batch_complete:
        return finish('unqualified','complete_current_independent_geometry_required')
    initial=tuple(a.subject for a in nav.read.alternatives);conditioned=initial
    q=intent.request;scope=world.scope_versions.get(q.context,'')
    try:
        final_fee=4+len(menu)
        if final_fee>m.rem:raise _Limit('followup_final_pin_reserve')
        m.cap-=final_fee;reserve=True
        before=m.work
        try:parts,scope_pins=_menu_views(world,q,menu,initial,limits,m)
        finally:pw=m.work-before
        before=m.work;answered=None;remaining_depth=limits.max_depth
        try:
            # Explicit query semantics, current navigation scope and exact
            # qualified scores/head provenance; only global generation may
            # change without invalidating the old question.
            m.pay(4+64+len(q.roles)+len(q.active_zones)+2*len(menu))
            same_query=(_query_sig(intent)==session._query and _menu_sig(menu)==_menu_sig(session._menu)
                        and scope==session._scope and _head_sig(world,nav,m)==session._head)
            asked=session._asked;prior_question=session._menu[asked]
            if not same_query:response_status='query_or_candidate_membership_changed'
            elif asked>=len(menu) or response.question!=prior_question or menu[asked]!=prior_question:
                response_status='asked_question_scope_or_source_changed'
            elif response.generation!=world.version:
                response_status='stale_response_generation'
            else:
                # Replay the asked partition over the FULL current candidate
                # set before conditioning. A forged omitted wildcard or
                # matching candidate cannot hide behind later subset replay.
                root_leaf=ClarificationNode(initial,None,(),initial)
                _verify_conditional_tree(world,(menu[asked],),(parts[asked],),root_leaf,initial,0,m)
                branch,receipts,why=_response_current(parts[asked],response,m);response_status=why
                if branch is not None:
                    conditioned=branch;observed=True;response_partition=parts[asked];answered=asked;remaining_depth=max(0,limits.max_depth-1)
            if observed:
                parts=_restrict(parts,conditioned,m)
                # Compare exact restricted semantic signatures for every unused
                # question, not old source IDs/versions. Current actual rows,
                # source filters and scope pins are independently revalidated.
                tree=None
                if method=='reuse' and session._retained and limits.max_depth==session._limits.max_depth:
                    same_semantics=True
                    for j,p in enumerate(parts):
                        if j==answered:continue
                        old=session._semantic[j]
                        for item in p.observations:
                            prior_status=old.get(item.subject)
                            m.pay(1+len(item.values)+(len(prior_status[1]) if prior_status else 0))
                            if prior_status!=(item.status,item.values):same_semantics=False;break
                        if not same_semantics:break
                    # Locate only exact internally issued old branch, not
                    # arbitrary caller-supplied tree; fresh control pays none
                    # of this structural reuse-specific work.
                    m.pay(len(session._tree.observed_children));suffix=next((t for v,t in session._tree.observed_children if v==response.value),None)
                    if same_semantics and suffix is not None and suffix.candidates==conditioned:
                        reused=True;tree=suffix
            else:tree=None
        finally:aw=m.work-before
        before=m.work
        try:
            b=replace(limits,max_depth=remaining_depth)
            if not reused:
                model=_Model(parts,conditioned,b,m)
                if answered is not None:model.menu&=~(1<<answered)
                worst=model.decide('bounded_exact');tree=model.tree(model.full,model.menu,b.max_depth)
            else:worst=None
        finally:sw=m.work-before
        before=m.work
        try:
            _assert_unused(tree,{answered} if answered is not None else set(),b,m)
            actual_worst=_verify_conditional_tree(world,menu,parts,tree,conditioned,b.max_depth,m)
            if worst is not None and actual_worst!=worst:raise _Invalid('followup_tree_worst_mismatch')
            worst=actual_worst
        finally:rw=m.work-before
        m.cap+=final_fee;m.pay(final_fee);reserve=False
        if not _identity(binding,world,q,navigation,scope) or any(world.scope_versions.get(ctx,'')!=pin for ctx,pin in scope_pins):
            return finish('refused','followup_final_current_pin_mismatch')
        status='conditional_structure_reused' if reused else 'conditional_replanned' if observed else 'full_current_replanned'
        return finish(status,'current_conditional_alternatives_never_identity',tree,worst,True)
    except _Limit as e:
        if reserve:m.cap+=final_fee;m.pay(final_fee)
        return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        if reserve:m.cap+=final_fee;m.pay(final_fee)
        return finish('refused',str(e))
