"""Recurrent ordered competing HKB paths, positive-only evidence.

Current candidate is closed independently twice (source-set reachability and
raw path enumeration). Prior results are scheduling hints, never prior proof
authority. Missing evidence is unknown, not negation; observed incompatible
functional values/guards are explicit negative or conflict diagnostics.
No facts are created, no external query/contact, no source trust scores.
"""
from dataclasses import dataclass,replace
from collections import defaultdict
from .proofs import Query,Receipt,MAX_WORK
from .extraction import _edge
from .law_catalog import CatalogBudget,verify_selection_scan

@dataclass(frozen=True)
class RefinementBudget:
    max_work_units:int=100000
    max_candidates:int=32
    max_path:int=8
    max_slots:int=512
    max_rows:int=4096
    max_states:int=32768
    max_obligations:int=4096
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):raise ValueError('invalid caps')
        if self.max_work_units>MAX_WORK or self.max_candidates>32 or self.max_path>8 or self.max_slots>4096 or self.max_rows>16384 or self.max_states>262144 or self.max_obligations>16384:raise ValueError('hard cap')

@dataclass(frozen=True,order=True)
class Need:
    subject:str
    predicate:str
    object:str|None
    kind:str
    logical_values:tuple[str,...]
    receipts:tuple[Receipt,...]
    source_exclusions:tuple[str,...]=()
    # Candidate result pin binds all needs to current snapshot, not an
    # authority to write or externally resolve them.

@dataclass(frozen=True)
class HypothesisWitness:
    object:str
    status:str
    body:tuple[Receipt,...] # guard first (if any), then declared path
    head:Receipt|None

@dataclass(frozen=True)
class Candidate:
    law:str
    status:str
    values:tuple[tuple[str,str],...]
    evidence:tuple[Need,...]
    complete:bool
    law_digest:tuple
    work:int
    verification_work:int
    probe:Need|None=None
    witnesses:tuple[HypothesisWitness,...]=()

@dataclass(frozen=True)
class Refinement:
    pin:object
    query:Query
    order:tuple[str,...]
    candidates:tuple[Candidate,...]
    pending:tuple[str,...]
    status:str
    values:tuple[str,...]
    complete:bool
    work:int
    catalog_work:int
    ordering_work:int
    verification_work:int
    method:str
    truth_probability:bool=False
    hkb_write_permitted:bool=False
    execution_permitted:bool=False

class _Limit(Exception):pass
class _Refuse(Exception):pass
_STOPS=('stale_law','map_conflict','path_conflict','collision','dependent_mismatch','deferred')
_PRIORITY={'supported':2,'dependent_match':1,'inferred':0}
_NEED_RANK={'unknown_guard':0,'unknown_path_slot':1,'missing_head_observation':2,'independence_obligation':3,'observed_inactive_guard':4,'functional_guard_conflict':5,'functional_path_conflict':5,'functional_head_conflict':5,'observed_head_collision':5,'dependent_observed_mismatch':5,'observed_guard':6,'observed_path_slot':7,'supported_head':8}
def _decl(l):return l.key,l.head,l.path,l.guard,l.sources,l.fit_versions

class _Read:
    def __init__(self,world,pin,query,budget):
        self.w,self.pin,self.q,self.b=world,pin,query,budget;self.work=0;self.rows=0;self.states=0;self.slots={}
    def pay(self,n=1):
        if self.work+n>self.b.max_work_units:raise _Limit('work_limit')
        self.work+=n
    def state(self):
        self.pay()
        if self.states>=self.b.max_states:raise _Limit('state_limit')
        self.states+=1
    def slot(self,a,p):
        self.pay();key=a,p
        if key in self.slots:return self.slots[key]
        if len(self.slots)>=self.b.max_slots:raise _Limit('slot_limit')
        self.pay(2);role=self.w.schema[p]
        if self.w.entities.get(a)!=role.domain:raise _Refuse('slot_type')
        raw=self.w.lookup(self.pin.context,a,p)
        if type(raw) is not tuple:raise _Refuse('lookup_shape')
        if len(raw)>self.b.max_rows-self.rows:raise _Limit('row_limit')
        self.pay(len(raw));rows=[];prior=None
        for f in raw:
            e=_edge(self.w,f,a,p,self.pin.context,self.pin.scope_version,role)
            if prior is not None and e.id<=prior:raise _Refuse('row_order')
            prior=e.id;rows.append((e.object,Receipt(e.id,e.source,e.version,e.scope_version)))
        self.rows+=len(rows);out=tuple(rows);self.slots[key]=out;return out
    def values(self,rows):
        self.pay(len(rows));return tuple(sorted({v for v,_ in rows}))
    def need(self,needs,a,p,obj,kind,rows=(),exclude=()):
        vals=self.values(rows);self.pay(1+len(rows)+len(exclude))
        if len(needs)>=self.b.max_obligations:raise _Limit('obligation_limit')
        n=Need(a,p,obj,kind,vals,tuple(r for _,r in rows),tuple(sorted(set(exclude))))
        needs.add(n)

def _candidate(e,law,*,raw=False):
    """Two independent traversals use actual current slots; raw retains every
    ordered row-path rather than the compact endpoint/source-set equivalence.
    Both compute the exact HKB inspect/read status lattice."""
    q=e.q;a=q.subject;needs=set();start=e.work
    e.pay(2+len(law.path)+len(law.sources)+len(law.fit_versions));e.w.check(law,a)
    if len(law.path)>e.b.max_path:raise _Limit('path_limit')
    def done(status,values=(),witnesses=()):
        e.pay(len(needs)*(1+len(needs).bit_length())+len(values))
        # Need ordering must support optional objects without None/str comparison.
        ns=tuple(sorted(needs,key=lambda n:(n.subject,n.predicate,n.object or '',n.kind,n.logical_values,n.source_exclusions)))
        e.pay(len(ns));probe=min(ns,key=lambda n:_NEED_RANK.get(n.kind,99),default=None)
        e.pay(sum(1+len(w.body)+int(w.head is not None) for w in witnesses));return Candidate(law.key,status,tuple(values),ns,True,_decl(law),e.work-start,0,probe,tuple(witnesses))
    if any(e.w.scope_versions.get(k)!=v for k,v in law.fit_versions):
        e.need(needs,a,law.head,None,'stale_law_revalidation');return done('stale_law')
    # Frontier state includes source groups. This equivalence preserves HKB
    # inspect's independent source predicate; one canonical path per state
    # sufficient for endpoint/source semantics. Raw verifier retains paths.
    states=[(a,())] if raw else {(a,frozenset()):()}
    if law.guard:
        p,v=law.guard;rs=e.slot(a,p);vs=e.values(rs)
        if not rs:e.need(needs,a,p,v,'unknown_guard');return done('unknown')
        if len(vs)>1:e.need(needs,a,p,v,'functional_guard_conflict',rs);return done('map_conflict')
        if vs!=(v,):e.need(needs,a,p,v,'observed_inactive_guard',rs);return done('unknown')
        e.need(needs,a,p,v,'observed_guard',rs)
        if raw:
            states=[]
            for _,r in rs:e.state();states.append((a,(r,)))
        else:
            states={}
            for _,r in rs:e.state();states.setdefault((a,frozenset((r.source,))),(r,))
    for p in law.path:
        nxt=[] if raw else {}
        for node,group in states:
            e.state();rs=e.slot(node,p);vs=e.values(rs)
            if not rs:e.need(needs,node,p,None,'unknown_path_slot')
            if e.w.schema[p].functional and len(vs)>1:
                e.need(needs,node,p,None,'functional_path_conflict',rs);return done('map_conflict')
            if rs:e.need(needs,node,p,None,'observed_path_slot',rs)
            for target,r in rs:
                e.state()
                if raw:nxt.append((target,(*group,r)))
                else:nxt.setdefault((target,group|{r.source}),(*states[node,group],r))
        states=nxt
        if not states:return done('unknown')
    head=e.slot(a,law.head);headvals=e.values(head);functional=e.w.schema[law.head].functional
    if functional and len(headvals)>1:e.need(needs,a,law.head,None,'functional_head_conflict',head);return done('map_conflict')
    e.pay(len(states));ends=tuple(sorted({v for v,_ in states}))
    if functional and len(ends)>1:
        for v in ends:e.need(needs,a,law.head,v,'competing_grounded_path',head)
        return done('path_conflict')
    status={};witnesses={};stops=set();training=set(law.sources)
    for obj,group in states:
        e.state()
        sources={r.source for r in group} if raw else group
        e.pay(len(sources)+len(training)+len(head))
        matching=head if functional else tuple((v,r) for v,r in head if v==obj)
        head_receipt=None
        if not matching:
            s='inferred';e.need(needs,a,law.head,obj,'missing_head_observation')
        else:
            # Distinct current source group independent of all body and fitted
            # training groups, exactly as HKB inspect. No invented witness.
            excluded=sources|training;independent=not sources&training and any(r.source not in excluded for _,r in matching)
            agrees=matching[0][0]==obj
            if independent and agrees:s='supported';head_receipt=next(r for _,r in matching if r.source not in excluded);e.need(needs,a,law.head,obj,'supported_head',matching)
            elif independent:s='collision';e.need(needs,a,law.head,obj,'observed_head_collision',matching)
            elif agrees:s='dependent_match';head_receipt=matching[0][1];e.need(needs,a,law.head,obj,'independence_obligation',matching,excluded)
            else:s='dependent_mismatch';e.need(needs,a,law.head,obj,'dependent_observed_mismatch',matching,excluded)
        if s in _STOPS:stops.add(s)
        elif _PRIORITY[s]>_PRIORITY.get(status.get(obj),-1):
            status[obj]=s;body=group if raw else states[obj,group];e.pay(len(body));witnesses[obj]=HypothesisWitness(obj,s,body,head_receipt)
    if stops:
        return done(next(s for s in _STOPS if s in stops))
    vals=tuple(sorted(status.items()))
    return done('supported' if vals and all(s=='supported' for _,s in vals) else 'dependent_match' if vals and all(s!='inferred' for _,s in vals) else 'inferred',vals,tuple(witnesses[v] for v,_ in vals))

def _verify_witnesses(e,law,c):
    if len(c.witnesses)!=len(c.values):raise _Refuse('witness_count')
    for witness,(target,state) in zip(c.witnesses,c.values):
        e.pay(2+len(witness.body))
        if (witness.object,witness.status)!=(target,state) or len(witness.body)!=len(law.path)+int(law.guard is not None):raise _Refuse('witness_shape')
        a=e.q.subject;groups=set();rs=witness.body
        def step(subject,p,receipt):
            rows=e.slot(subject,p);e.pay(len(rows));matches=[obj for obj,r in rows if r==receipt]
            if len(matches)!=1:raise _Refuse('current_witness_receipt_mismatch')
            return matches[0]
        if law.guard:
            if step(a,law.guard[0],rs[0])!=law.guard[1]:raise _Refuse('witness_guard')
            groups.add(rs[0].source);rs=rs[1:]
        for p,r in zip(law.path,rs):
            a=step(a,p,r);groups.add(r.source)
        if a!=target:raise _Refuse('witness_endpoint')
        head=e.slot(e.q.subject,law.head);e.pay(len(head)+len(groups)+len(law.sources))
        matching=head if e.w.schema[law.head].functional else tuple((v,r) for v,r in head if v==target)
        if state=='inferred':
            if witness.head is not None or matching:raise _Refuse('inferred_not_current')
            continue
        if witness.head is None or step(e.q.subject,law.head,witness.head)!=target:raise _Refuse('witness_head')
        blocked=groups|set(law.sources)
        independent=not groups&set(law.sources) and any(r.source not in blocked for _,r in matching)
        if state=='supported' and (not independent or witness.head.source in blocked):raise _Refuse('witness_independence')
        if state=='dependent_match' and independent:raise _Refuse('witness_dependent_not_current')

def refine(binding,world,all_laws,pin,selection,query,*,budget=RefinementBudget(),catalog_budget=CatalogBudget(),method='restart',prior=None):
    """Matched-cap exact current candidate verification with optional prior hints.

    Complete individual candidates may be reported while aggregate is
    explicitly incomplete; a partially examined candidate is never exposed.
    A full menu is required for exact competing-law HKB read aggregation.
    """
    if method not in ('restart','greedy','static_cost','prior_cost','prior_impact','prior_impact_light'):raise ValueError('invalid method')
    cat=orderwork=verifywork=0;done=[];order=[];pending=();status='incomplete';vals=()
    e=_Read(world,pin,query,budget)
    def finish(complete=False):
        return Refinement(pin,query,tuple(order),tuple(done),tuple(pending),status,vals if complete else (),complete,e.work,cat,orderwork,verifywork,method)
    try:
        if type(query) is not Query or query.object is not None:return finish()
        cv=verify_selection_scan(binding,world,all_laws,pin,selection,expected_predicate=query.predicate,budget=replace(catalog_budget,max_work_units=min(budget.max_work_units,catalog_budget.max_work_units)))
        cat=cv.work_units;e.pay(cat)
        if not cv.ok:status='refused_catalog';return finish()
        # Explicit HKB competing direct laws only. Nested/intensional closure
        # not used here; body predicates are actual observed slots.
        e.pay(1+len(selection.declarations)+sum(len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selection.declarations))
        laws=tuple(l for l in selection.materialize(binding) if l.head==query.predicate)
        e.pay(len(laws))
        if not laws or len(laws)>budget.max_candidates:status='refused_menu';return finish()
        for l in laws:e.pay(1+len(l.path)+len(l.sources)+len(l.fit_versions));world.check(l,query.subject)
        pending=tuple(l.key for l in laws)
        ow=e.work;ranked=[]
        old={}
        if method.startswith('prior_') and type(prior) is Refinement and prior.pin.owner==pin.owner and prior.pin.context==pin.context and prior.query==query:
            # Prior fields are untrusted hints only; bound their inspection.
            e.pay(min(len(prior.candidates),budget.max_candidates))
            old={x.law:x for x in prior.candidates[:budget.max_candidates] if type(x) is Candidate and x.complete}
        for law in laws:
            e.pay();changed=False;branch=0;guard_rank=1;old_status=2
            if method in ('greedy','prior_impact'):
                if law.guard:
                    rs=e.slot(query.subject,law.guard[0]);v=e.values(rs)
                    guard_rank=0 if v!=(law.guard[1],) else 1
                rs=e.slot(query.subject,law.path[0]);branch=len(rs)
                # Strong current greedy prioritizes cheap explicit statuses
                # (inactive/missing guard or first slot), then short raw paths.
                if not rs:guard_rank=0
            if method.startswith('prior_') and law.key in old:
                x=old[law.key]
                if x.law_digest==_decl(law):
                    # Only one targeted current critical slot probe per
                    # candidate; prior signatures are scheduling hints.
                    crit=None
                    if method=='prior_impact_light':
                        e.pay();crit=x.probe if type(x.probe) is Need else None
                    elif method=='prior_impact':
                        for n in x.evidence[:budget.max_obligations]:
                            e.pay()
                            if type(n) is Need and n.kind in _NEED_RANK and (crit is None or _NEED_RANK[n.kind]<_NEED_RANK[crit.kind]):crit=n
                    if crit is not None:
                        # Crit may be malicious; type/domain verify via current slot.
                        if crit.predicate in world.schema and world.entities.get(crit.subject)==world.schema[crit.predicate].domain:
                            cr=e.slot(crit.subject,crit.predicate);observed=e.values(cr)
                            e.pay(len(cr)+len(crit.receipts))
                            changed=observed!=crit.logical_values or tuple((r.id,r.source) for _,r in cr)!=tuple((r.id,r.source) for r in crit.receipts)
                    old_status=0 if x.status in ('unknown','inferred','dependent_match') else 1
            if method=='restart':key=(law.key,)
            elif method=='greedy':key=(guard_rank,branch,len(law.path),law.key)
            elif method=='static_cost':key=(len(law.path),law.guard is None,law.key)
            elif method=='prior_cost':key=(old_status,old.get(law.key).work if law.key in old else 1000,len(law.path),law.key)
            elif method=='prior_impact_light':key=(not changed,old_status,old.get(law.key).work if law.key in old else 1000,len(law.path),law.key)
            else:key=(not changed,guard_rank,old_status,branch,len(law.path),law.key)
            ranked.append((key,law))
        e.pay(len(ranked)*(1+len(ranked).bit_length()));ranked.sort(key=lambda t:t[0]);order=[l.key for _,l in ranked];pending=tuple(order);orderwork=e.work-ow
        for _,law in ranked:
            before=e.work
            try:
                c=_candidate(e,law)
                # Independent raw traversal and actual slot checks charged
                # against remaining pooled cap. No producer slot/memo reuse.
                vengine=_Read(world,pin,query,replace(budget,max_work_units=budget.max_work_units-e.work))
                try:
                    v=_candidate(vengine,law,raw=True);_verify_witnesses(vengine,law,c)
                finally:e.pay(vengine.work);verifywork+=vengine.work
                # Conflict can stop at different current first clash in raw
                # vs compact traversal; both must agree exact status/values.
                if (c.status,c.values)!=(v.status,v.values):raise _Refuse('independent_status_mismatch')
                # For complete nonconflict candidates the union of evidence
                # obligations must match exactly, not only overall outcome.
                if c.status not in ('map_conflict','path_conflict') and c.evidence!=v.evidence:raise _Refuse('independent_obligation_mismatch')
                # For conflict return only independently observed conflict
                # obligations common to both traversals; no positive claim.
                if c.status in ('map_conflict','path_conflict'):
                    inter=set(c.evidence)&set(v.evidence);e.pay(len(c.evidence)+len(v.evidence))
                    evidence=tuple(n for n in c.evidence if n in inter)
                    e.pay(len(evidence));c=replace(c,evidence=evidence,probe=min(evidence,key=lambda n:_NEED_RANK.get(n.kind,99),default=None))
                done.append(replace(c,work=e.work-before,verification_work=vengine.work));pending=tuple(x for x in order if x not in {d.law for d in done})
            except _Limit:break
        if pending:return finish()
        stops={c.status for c in done}&set(_STOPS)
        if stops:status=next(s for s in _STOPS if s in stops);return finish(True)
        out={}
        for c in done:
            for obj,s in c.values:
                e.pay();out[obj]=max(s,out.get(obj,s),key=lambda a:_PRIORITY[a])
        if world.schema[query.predicate].functional and len(out)>1:status='law_conflict';return finish(True)
        vals=tuple(sorted(out));e.pay(len(vals));status='unknown' if not vals else 'supported' if all(out[v]=='supported' for v in vals) else 'dependent_match' if all(out[v]!='inferred' for v in vals) else 'inferred'
        return finish(True)
    except _Limit:return finish()
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError):status='refused';return finish()
