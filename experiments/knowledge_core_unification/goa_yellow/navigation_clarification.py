"""Bounded typed questions over a complete independently certified 64D batch.

No answer or identity is inferred, no external action. A hypothetical observed
answer may narrow candidate alternatives. Missing/conflict/source absence
are wildcard unresolved, not negative evidence; unobserved/unanswered
response retains the full current conditional candidate state.
"""
from dataclasses import dataclass
from functools import lru_cache
from .navigation_screen import read_screened_navigation,_identity
from .extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view,matches_direct_view_request,EdgeRef,_name,_edge
from .navigation_read import NavigationIntent
from .law_catalog import MAX_WORK

class _Limit(Exception):pass
class _Invalid(Exception):pass
class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def pay(self,n=1):
        if self.work+n>self.cap:raise _Limit('clarification_work_limit')
        self.work+=n
    @property
    def rem(self):return self.cap-self.work

@dataclass(frozen=True)
class AuthorizedQuestion:
    context:str
    scope_version:str
    role:str
    source_group:str|None=None
    def __post_init__(self):
        if not _name(self.context) or len(self.context)>1024 or type(self.scope_version)is not str or len(self.scope_version)>128 or not _name(self.role) or len(self.role)>1024 or self.source_group is not None and (not _name(self.source_group) or len(self.source_group)>1024):
            raise ValueError('explicit current typed question scope/role/source required')

@dataclass(frozen=True)
class ClarificationBudget:
    max_questions:int=16
    max_depth:int=3
    max_states:int=65536
    max_tree_nodes:int=4096
    max_rows:int=512
    max_nodes:int=512
    def __post_init__(self):
        if any(type(x)is not int or x<0 for x in vars(self).values()) or self.max_questions>32 or self.max_depth>6 or self.max_states>262144 or self.max_tree_nodes>32768 or self.max_rows>4096 or self.max_nodes>4096:
            raise ValueError('bounded clarification limits required')

@dataclass(frozen=True)
class QuestionObservation:
    subject:str
    status:str
    values:tuple[str,...]
    current_edges:tuple[EdgeRef,...]

@dataclass(frozen=True)
class ObservedAnswerPartition:
    value:str
    observed_subjects:tuple[str,...]
    conditional_candidates:tuple[str,...]

@dataclass(frozen=True)
class QuestionPartition:
    question:AuthorizedQuestion
    observations:tuple[QuestionObservation,...]
    observed_branches:tuple[ObservedAnswerPartition,...]
    unresolved_subjects:tuple[str,...]
    unanswered_candidates:tuple[str,...]

@dataclass(frozen=True)
class ClarificationNode:
    candidates:tuple[str,...]
    question_index:int|None
    observed_children:tuple[tuple[str,'ClarificationNode'],...]=()
    # Any unobserved or unanswered response retains the whole current state.
    abstain_candidates:tuple[str,...]=()
    identity_verified:bool=False

@dataclass(frozen=True)
class ClarificationResult:
    status:str
    reason:str
    navigation:object
    partitions:tuple[QuestionPartition,...]
    tree:ClarificationNode|None
    conditional_worst_remaining:int
    initial_candidates:int
    method:str
    optimal_conditional_minimax:bool
    work_units:int
    menu_work:int
    tree_work:int
    states:int
    output_nodes:int
    final_current_pin_verified:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    tree_independently_verified:bool=False
    search_work:int=0
    independent_replay_work:int=0

def _menu_views(world,q,menu,candidates,b,m):
    groups={};scope_pins={}
    for question in menu:
        m.pay()
        if world.scope_versions.get(question.context,'')!=question.scope_version:
            raise _Invalid('stale_question_scope')
        if question.context in scope_pins and scope_pins[question.context]!=question.scope_version:raise _Invalid('mixed_question_scope_pin')
        scope_pins[question.context]=question.scope_version
        groups.setdefault(question.context,{}).setdefault(question.role,None)
    slots={};edges={};remaining_rows=b.max_rows
    for context,roles in groups.items():
        m.pay(len(roles)+1)
        req=GraphRequest(q.owner,q.generation,context,tuple(roles),subjects=candidates,expected_scope_version=scope_pins[context])
        def shape(cap):
            return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=len(candidates),max_roles=len(roles),
                max_role_checks=cap,max_lookups=cap,max_rows=min(remaining_rows,cap),max_edges=min(remaining_rows,cap),max_nodes=b.max_nodes)
        view=extract_view(world,req,shape(m.rem),owner=q.owner);m.pay(view.cost.work_units)
        m.pay(1+len(req.roles)+len(req.subjects))
        if not matches_direct_view_request(view,req,scope_pins[context]):raise _Invalid('question_requested_view_mismatch')
        if not view.complete:raise _Limit('question_slots_incomplete:'+view.reason)
        v=verify_current_view(world,view,shape(m.rem),owner=q.owner);m.pay(v.work_units)
        if not v.ok:raise _Invalid('question_slots_not_verified:'+v.reason)
        if tuple(h.subject for h in view.seeds)!=candidates:raise _Invalid('question_seed_coverage')
        m.pay(len(view.edges)+len(view.slots))
        edges[context]={e.id:e for e in view.edges}
        slots[context]={(s.subject,s.predicate):s for s in view.slots}
        remaining_rows-=len(view.edges)
    partitions=[];index={x:i for i,x in enumerate(candidates)};m.pay(len(candidates))
    for question in menu:
        observations=[];buckets={};wild=0
        for subject in candidates:
            m.pay();slot=slots[question.context].get((subject,question.role))
            m.pay(2*len(slot.edge_ids) if slot else 0)
            obs=tuple(edges[question.context][i] for i in slot.edge_ids) if slot else ()
            matching=tuple(e for e in obs if question.source_group is None or e.source==question.source_group)
            if slot is None:status='role_domain_mismatch'
            elif slot.status=='conflict':status='conflict'
            elif slot.status=='missing':status='missing'
            elif slot.status!='observed':raise _Invalid('invalid_current_question_slot_status')
            elif not matching:status='source_absent'
            else:status='observed'
            values=()
            if status=='observed':
                m.pay(len(matching)*(1+len(matching).bit_length()));values=tuple(sorted({e.object for e in matching}))
                for value in values:m.pay();buckets[value]=buckets.get(value,0)|(1<<index[subject])
            else:wild|=1<<index[subject]
            observations.append(QuestionObservation(subject,status,values,obs))
        def names(mask):
            m.pay(len(candidates));return tuple(s for j,s in enumerate(candidates) if mask>>j&1)
        m.pay(len(buckets)*(1+len(buckets).bit_length()))
        branches=tuple(ObservedAnswerPartition(v,names(mask),names(mask|wild)) for v,mask in sorted(buckets.items()))
        partitions.append(QuestionPartition(question,tuple(observations),branches,names(wild),candidates))
    return tuple(partitions),tuple(scope_pins.items())

class _Model:
    def __init__(self,partitions,candidates,b,m):
        self.p=partitions;self.ids=candidates;self.b=b;self.m=m;self.states=0;self.nodes=0
        idx={s:i for i,s in enumerate(candidates)};m.pay(len(candidates))
        self.wild=[];self.branches=[]
        for p in partitions:
            w=0
            for s in p.unresolved_subjects:m.pay();w|=1<<idx[s]
            branches=[]
            for branch in p.observed_branches:
                observed=0
                for s in branch.observed_subjects:m.pay();observed|=1<<idx[s]
                branches.append((branch.value,observed))
            self.wild.append(w);self.branches.append(tuple(branches))
        self.full=(1<<len(candidates))-1;self.menu=(1<<len(partitions))-1;self.choice={}
    def possible(self,mask,i):
        out=[]
        for value,observed in self.branches[i]:
            self.m.pay()
            if observed&mask:out.append((value,mask&(observed|self.wild[i])))
        return tuple(out)
    def candidates(self,mask):
        self.m.pay(len(self.ids));return tuple(s for i,s in enumerate(self.ids) if mask>>i&1)
    def questions(self,allowed):
        for i in range(len(self.p)):
            self.m.pay()
            if allowed>>i&1:yield i
    def score_now(self,branches,i):
        self.m.pay(len(branches));sizes=tuple(b.bit_count() for _,b in branches)
        return max(sizes),sum(s*s for s in sizes),i
    def decide(self,method):
        @lru_cache(None)
        def solve(mask,allowed,depth):
            self.m.pay();self.states+=1
            if self.states>self.b.max_states:raise _Limit('clarification_state_limit')
            n=mask.bit_count()
            if n<=1 or not allowed or depth==0:return n
            key=(mask,allowed,depth);options=[]
            for i in self.questions(allowed):
                branches=self.possible(mask,i)
                if not branches or all(x==mask for _,x in branches):continue
                now=self.score_now(branches,i)
                if method=='exact':
                    # A branch equal to current state can still be considered
                    # for deeper questions. No question may silently eliminate
                    # unresolved/ambiguous alternatives.
                    after=max(solve(v,allowed^(1<<i),depth-1) for _,v in branches)
                    self.m.pay(len(branches))
                    options.append((after,now,i,branches))
                elif method=='bounded_exact':
                    options.append((now,i,branches))
                elif now[0]<n:
                    options.append((now,i,branches))
                    if method=='role_order':break
            if not options:return n
            if method=='exact':
                self.m.pay(len(options));after,now,i,branches=min(options,key=lambda x:(x[0],x[1]))
                if after>=n:return n
            elif method=='bounded_exact':
                # Same minimax objective and canonical immediate tie priority.
                # Incumbent upper bound: a single child >= incumbent proves
                # this later question cannot improve; skip its other branches.
                self.m.pay(len(options)*(1+len(options).bit_length()))
                ordered=sorted(options,key=lambda x:x[0]);after=n;chosen=None
                for priority,j,bs in ordered:
                    if depth==1:
                        if priority[0]<after:after=priority[0];chosen=(j,bs)
                        break
                    value=0
                    self.m.pay(len(bs)*(1+len(bs).bit_length()))
                    for _,v in sorted(bs,key=lambda x:-x[1].bit_count()):
                        value=max(value,solve(v,allowed^(1<<j),depth-1));self.m.pay()
                        if value>=after:break
                    if value<after:after=value;chosen=(j,bs)
                    if after==1:break # exact positive-state lower bound
                if chosen is None:return n
                i,branches=chosen
            else:
                self.m.pay(len(options));now,i,branches=min(options,key=lambda x:x[0]) if method=='greedy' else options[0]
                after=max(solve(v,allowed^(1<<i),depth-1) for _,v in branches);self.m.pay(len(branches))
                if after>=n:return n
            self.choice[key]=(i,branches)
            return after
        return solve(self.full,self.menu,self.b.max_depth)
    def tree(self,mask,allowed,depth):
        self.m.pay();self.nodes+=1
        if self.nodes>self.b.max_tree_nodes:raise _Limit('clarification_tree_limit')
        ids=self.candidates(mask);pick=self.choice.get((mask,allowed,depth))
        if pick is None:return ClarificationNode(ids,None,(),ids)
        i,branches=pick;self.m.pay(len(branches))
        children=tuple((value,self.tree(v,allowed^(1<<i),depth-1)) for value,v in branches)
        return ClarificationNode(ids,i,children,ids)

def _verify_conditional_tree(world,menu,partitions,tree,candidates,depth,m):
    """Separate set-based partition + tree replay from actual current slots.
    No producer masks/choices/digests, no inference of global identity or
    optimality from a tree. Every actual observed answer branch must appear.
    Exact bounded slot re-read, cached only by this invocation's authorized
    context/role/subject; source-specific questions reuse the same closure.
    """
    m.pay(len(partitions))
    if tuple(p.question for p in partitions)!=menu:raise _Invalid('clarification_unauthorized_partition_menu')
    replay_slots={};inventory=[]
    for p in partitions:
        question=p.question;m.pay(1+len(candidates))
        if (p.unanswered_candidates!=candidates or tuple(x.subject for x in p.observations)!=candidates):
            raise _Invalid('clarification_partition_candidates_mismatch')
        role=world.schema.get(question.role)
        if role is None:raise _Invalid('clarification_partition_unknown_role')
        answers={};wild=set();current={}
        for obs in p.observations:
            m.pay();slotkey=(question.context,question.role,obs.subject)
            if slotkey not in replay_slots:
                if world.entities.get(obs.subject)!=role.domain:
                    actual=();status='role_domain_mismatch'
                else:
                    m.pay();rows=world.lookup(question.context,obs.subject,question.role)
                    if type(rows)is not tuple or len(rows)!=len(obs.current_edges):raise _Invalid('clarification_partition_slot_cardinality')
                    m.pay(len(rows))
                    actual=tuple(_edge(world,row,obs.subject,question.role,question.context,question.scope_version,role) for row in rows)
                    m.pay(len(actual));objects={e.object for e in actual}
                    status='missing' if not actual else 'conflict' if role.functional and len(objects)>1 else 'observed'
                replay_slots[slotkey]=(actual,status)
            else:actual,status=replay_slots[slotkey]
            m.pay(2*len(actual))
            if actual!=obs.current_edges:raise _Invalid('clarification_partition_edge_mismatch')
            values=()
            if status=='observed':
                matching={e.object for e in actual if question.source_group is None or e.source==question.source_group}
                m.pay(len(matching)*(1+len(matching).bit_length()));values=tuple(sorted(matching))
                if not values:status='source_absent'
            if (status,values)!=(obs.status,obs.values):raise _Invalid('clarification_partition_status_or_value_mismatch')
            current[obs.subject]=values if status=='observed' else None
            if status!='observed':wild.add(obs.subject)
            else:
                for value in values:m.pay();answers.setdefault(value,set()).add(obs.subject)
        m.pay(len(candidates)+len(answers)*(1+len(answers).bit_length()))
        if p.unresolved_subjects!=tuple(s for s in candidates if s in wild):raise _Invalid('clarification_partition_wildcard_mismatch')
        expected=[]
        for value,observed in sorted(answers.items()):
            m.pay(2*len(candidates))
            expected.append(ObservedAnswerPartition(value,tuple(s for s in candidates if s in observed),tuple(s for s in candidates if s in observed or s in wild)))
        if tuple(expected)!=p.observed_branches:raise _Invalid('clarification_partition_answer_mismatch')
        inventory.append(current)
    def visit(node,subjects,allowed,d):
        m.pay(1+len(subjects))
        if (type(node)is not ClarificationNode or node.candidates!=subjects
                or node.abstain_candidates!=subjects or node.identity_verified):
            raise _Invalid('clarification_tree_candidate_or_abstain_mismatch')
        if node.question_index is None:
            if node.observed_children:raise _Invalid('clarification_leaf_children')
            return len(subjects)
        j=node.question_index
        if type(j)is not int or j not in allowed or d==0:raise _Invalid('clarification_tree_unauthorized_question')
        m.pay(len(subjects));wild=set();answers={}
        for subject in subjects:
            m.pay();values=inventory[j][subject]
            if values is None:wild.add(subject);continue
            for value in values:m.pay();answers.setdefault(value,set()).add(subject)
        m.pay(len(answers)*(1+len(answers).bit_length())+len(node.observed_children))
        expected=tuple(sorted(answers))
        if not expected or tuple(v for v,_ in node.observed_children)!=expected:
            raise _Invalid('clarification_tree_answer_omission')
        worst=0
        for value,child in node.observed_children:
            m.pay(len(subjects)+len(allowed));members=answers[value]|wild
            next_subjects=tuple(s for s in subjects if s in members)
            worst=max(worst,visit(child,next_subjects,allowed-{j},d-1))
        return worst
    m.pay(len(partitions))
    return visit(tree,candidates,set(range(len(partitions))),depth)

def clarify_navigation(binding,world,intent,navigation,*,menu,total_work_units,method='exact',limits=ClarificationBudget(),navigation_method='exact'):
    if type(intent)is not NavigationIntent or type(menu)is not tuple or len(menu)>limits.max_questions or method not in ('exact','bounded_exact','greedy','role_order'):
        raise ValueError('bounded explicit clarification menu/method required')
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded work cap required')
    if any(type(q)is not AuthorizedQuestion for q in menu) or len(set(menu))!=len(menu):raise ValueError('distinct authorized questions required')
    nav=read_screened_navigation(binding,world,intent,navigation,budget=total_work_units,method=navigation_method)
    m=_Meter(total_work_units-nav.work_units);model=None;pw=sw=rw=0;partitions=();n=0;reserved=False;scope_pins=()
    def finish(status,reason,tree=None,worst=0,ok=False):
        actual=nav.work_units+m.work
        assert actual<=total_work_units
        return ClarificationResult(status,reason,nav,partitions if ok else (),tree,worst,n,method,
            ok and method in ('exact','bounded_exact'),actual,pw,m.work-pw,model.states if model else 0,model.nodes if model else 0,ok,tree_independently_verified=ok,search_work=sw,independent_replay_work=rw)
    # No external receipt, no partial candidate list or merely high score.
    if not nav.verified_candidate_set or not nav.read.selected_batch_complete:
        return finish('unqualified','complete_independent_candidate_batch_required')
    candidates=tuple(a.subject for a in nav.read.alternatives);n=len(candidates)
    if n<=1:return finish('not_applicable','multiple_current_candidates_required')
    q=intent.request;scope=world.scope_versions.get(q.context,'')
    try:
        # Reserve one final exact owner and every authorized context pin.
        fee=4+len(menu)
        if fee>m.rem:raise _Limit('clarification_final_pin_reserve')
        m.cap-=fee;reserved=True
        try:partitions,scope_pins=_menu_views(world,q,menu,candidates,limits,m)
        finally:pw=m.work
        try:
            model=_Model(partitions,candidates,limits,m);worst=model.decide(method);tree=model.tree(model.full,model.menu,limits.max_depth)
        finally:sw=m.work-pw
        try:replay_worst=_verify_conditional_tree(world,menu,partitions,tree,candidates,limits.max_depth,m)
        finally:rw=m.work-pw-sw
        if replay_worst!=worst:raise _Invalid('clarification_tree_worst_mismatch')
        m.cap+=fee;m.pay(fee);reserved=False
        if not _identity(binding,world,q,navigation,scope) or any(world.scope_versions.get(ctx,'')!=pin for ctx,pin in scope_pins):
            return finish('refused','final_current_pin_mismatch')
        return finish('clarification_complete' if tree.question_index is not None else 'no_informative_question',
                      'conditional_observed_response_only_no_identity',tree,worst,True)
    except _Limit as e:
        if reserved:m.cap+=fee;m.pay(fee)
        return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        if reserved:m.cap+=fee;m.pay(fee)
        return finish('refused',str(e))
