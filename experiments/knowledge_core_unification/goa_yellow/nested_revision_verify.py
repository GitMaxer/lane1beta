"""Incremental semantic closure verification of a *fresh* nested proof.

Always independently validate actual current witnesses/source rows and the
complete authorized current law catalog. Only query-local semantic endpoint
sets may be reused, from a private independently qualified acyclic dependency
DAG. No old receipt or source independence claim is reused. Every old demanded
slot (including missing) is compared to current verified actual slots;
changed/omitted slots invalidate dependent states before reuse. No persisted
knowledge, no external delta assumptions, no HKB/native/write authority.
"""
from dataclasses import dataclass,replace
from weakref import WeakKeyDictionary
from collections import defaultdict,deque
from .proofs import MAX_WORK
from .extraction import ExtractionBudget
from .law_catalog import CatalogBudget,verify_selection_scan
from .nested_reasoning import NestedBudget,NestedResult,verify_nested_witnesses
from .nested_closure_verifier import verify_nested_closure

_TOKEN=object();_HANDLES=WeakKeyDictionary()
class ClosureHandle:
    __slots__=('__weakref__',)
    def __init__(self,token=None):
        if token is not _TOKEN:raise TypeError('use current verifier issuance')
    def __setattr__(self,k,v):raise AttributeError('opaque')
    def __reduce__(self):raise TypeError('nonserializable closure handle')

@dataclass(frozen=True)
class _State:
    values:tuple[str,...]
    slots:tuple[tuple[str,str],...]
    children:tuple[tuple[str,str],...]

@dataclass(frozen=True)
class _Record:
    binding:object
    owner:str
    context:str
    generation:str
    query:tuple[str,str]
    law_digest:str
    signatures:object
    states:object
    slot_parents:object
    child_parents:object
    shape:tuple[int,...]

@dataclass(frozen=True)
class RevisionVerification:
    ok:bool
    reason:str
    values:tuple
    handle:ClosureHandle|None
    work:int
    catalog_work:int
    witness_work:int
    impact_work:int
    closure_work:int
    capture_work:int
    checked_slots:int
    changed_slots:int
    dirty_states:int
    reused_states:int
    recomputed_states:int
    complete:bool
    hkb_support:bool=False
    source_independence:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

class _Limit(Exception):pass
class _Refuse(Exception):pass

def verify_revision(binding,world,all_laws,pin,selection,result,*,total_work_units,
                    verification_budget=ExtractionBudget(),closure_budget=NestedBudget(),
                    catalog_budget=CatalogBudget(),prior=None,method='incremental',capture=True):
    """Cold independent verification or current incremental semantic closure.

    Caller supplies full raw authorized catalog and current selection receipt;
    selection is independently checked in both arms. Every current candidate
    proof is freshly constructed by caller and must pass full witness verifier.
    `method='full_trie'` / 'full_set' are strong existing independent controls.
    Capture is optional and charged; process-local handle never exposes cached
    structures. Current proof is not returned as new fact by this verifier.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or method not in ('incremental','full_trie','full_set') or type(capture) is not bool:raise ValueError('invalid caps/method')
    cat=wit=impact=closure=capwork=checked=changed=dirty_n=reused=recomputed=0;values=();handle=None
    def remaining():return total_work_units-cat-wit-impact-closure-capwork
    def finish(ok,reason):
        return RevisionVerification(ok,reason,values if ok else (),handle if ok else None,total_work_units-remaining(),cat,wit,impact,closure,capwork,checked,changed,dirty_n,reused,recomputed,ok)
    def pay(n=1,phase='closure'):
        nonlocal impact,closure,capwork
        if n>remaining() or (impact+closure+capwork+n)>closure_budget.max_work_units:raise _Limit('work_limit')
        if phase=='impact':impact+=n
        elif phase=='capture':capwork+=n
        else:closure+=n
    try:
        if type(result) is not NestedResult or result.query.object is not None or not result.complete or result.status not in ('fact','conditional_derived','unknown') or result.conflicts or result.unresolved or result.stale_laws or result.cycle_roles or result.execution_permitted or result.write_permitted:return finish(False,'invalid_or_incomplete_current_candidate')
        if (result.owner,result.context,result.generation,result.scope_version)!=(pin.owner,pin.context,pin.generation,pin.scope_version):return finish(False,'current_pin_mismatch')
        v=verify_selection_scan(binding,world,all_laws,pin,selection,expected_predicate=result.query.predicate,budget=replace(catalog_budget,max_work_units=min(remaining(),catalog_budget.max_work_units)))
        cat=v.work_units
        if not v.ok:return finish(False,'catalog:'+v.reason)
        pay(1+len(selection.declarations)+sum(len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selection.declarations),'impact')
        laws=selection.materialize(binding)
        if result.expected_law_digest!=selection.law_digest or result.selection_digest!=selection.selection_digest:return finish(False,'selection_binding_mismatch')
        if method!='incremental':
            if prior is not None:raise _Refuse('prior_not_used_by_full_control')
            v=verify_nested_closure(world,result,laws,owner=pin.owner,total_budget=remaining(),verification_budget=verification_budget,closure_budget=replace(closure_budget,max_work_units=min(remaining(),closure_budget.max_work_units-impact)),method='trie' if method=='full_trie' else 'set_reference')
            wit=0 if v.witness is None else v.witness.work;closure=v.closure_work;recomputed=v.relation_states;values=v.values
            return finish(v.ok,v.reason)
        v=verify_nested_witnesses(world,result,laws,owner=pin.owner,verification_budget=replace(verification_budget,max_work_units=min(remaining(),verification_budget.max_work_units)))
        wit=v.work
        if not v.ok:return finish(False,'witness:'+v.reason)
        root=(result.query.subject,result.query.predicate)
        pay(4)
        if len(result.view.seeds)!=1 or result.view.seeds[0].subject!=root[0] or result.view.seeds[0].zone is not None or result.view.seeds[0].score is not None:raise _Refuse('query_seed_mismatch')
        if len(result.view.slots)>closure_budget.max_slots or len(result.view.edges)>closure_budget.max_edges or len(laws)>closure_budget.max_laws:raise _Limit('shape_limit')
        old=None
        shape=tuple(v for k,v in vars(closure_budget).items() if k!='max_work_units')
        if prior is not None:
            pay(1,'impact')
            if type(prior) is not ClosureHandle or prior not in _HANDLES:raise _Refuse('invalid_prior_handle')
            r=_HANDLES[prior]
            if r.binding is not binding or (r.owner,r.context,r.query)!=(pin.owner,pin.context,root):raise _Refuse('foreign_prior_handle')
            # Related declarations changed: cold closure on exact new catalog.
            if r.law_digest==selection.law_digest and all(a>=b for a,b in zip(shape,r.shape)):old=r
        edges={};slots={};by=defaultdict(list);signatures={};memo={};dirty=set();active=set()
        for e in result.view.edges:pay();edges[e.id]=e.object
        for sl in result.view.slots:pay();slots[sl.subject,sl.predicate]=sl
        for law in laws:pay(1+len(law.path));by[law.head].append(law)
        def signature(key,phase='closure'):
            pay(1,phase)
            if key in signatures:return signatures[key]
            sl=slots.get(key)
            if sl is None or sl.status=='truncated':raise _Refuse('unreported_or_truncated_demand')
            if sl.status=='conflict':raise _Refuse('actual_functional_conflict')
            if sl.status not in ('observed','missing'):raise _Refuse('invalid_current_slot')
            group={}
            for eid in sl.edge_ids:
                pay(1,phase);group[edges[eid]]=None
                if len(group)>closure_budget.max_frontier:raise _Limit('frontier_limit')
            pay(len(group)*(1+len(group).bit_length()),phase)
            out=(sl.functional,tuple(sorted(group)));signatures[key]=out;return out
        if old is not None:
            agenda=deque()
            for k,old_sig in old.signatures.items():
                pay(1,'impact');checked+=1
                sl=slots.get(k)
                if sl is None or sl.status in ('truncated','conflict') or signature(k,'impact')!=old_sig:
                    changed+=1
                    for parent in old.slot_parents.get(k,()):
                        pay(1,'impact')
                        if parent not in dirty:dirty.add(parent);agenda.append(parent)
            while agenda:
                pay(1,'impact');k=agenda.popleft()
                for parent in old.child_parents.get(k,()):
                    pay(1,'impact')
                    if parent not in dirty:dirty.add(parent);agenda.append(parent)
            dirty_n=len(dirty)
        def resolve(key,depth=0):
            nonlocal reused,recomputed
            pay()
            if depth>closure_budget.max_law_depth:raise _Limit('depth_limit')
            if key in memo:return memo[key].values
            if reused+recomputed>=closure_budget.max_relation_states:raise _Limit('state_limit')
            if old is not None and key in old.states and key not in dirty:
                pay();reused+=1;memo[key]=old.states[key];return memo[key].values
            if key in active:raise _Refuse('unexpected_role_cycle')
            if reused+recomputed>=closure_budget.max_relation_states:raise _Limit('state_limit')
            recomputed+=1;active.add(key);s,p=key;pay(2);role=world.schema[p]
            if world.entities.get(s)!=role.domain:raise _Refuse('ill_typed_demand')
            deps={key};children=set();base=signature(key)[1];pay(len(base));out=dict.fromkeys(base);tree={}
            for law in by.get(p,()):
                pay(2+len(law.path)+(2 if law.guard else 0));world.check(law,s)
                if law.guard is not None:
                    k=(s,law.guard[0]);deps.add(k);g=signature(k)[1];pay(len(g))
                    if law.guard[1] not in g:continue
                t=tree
                for pred in law.path:pay(2);t=t.setdefault(pred,{})
                pay();t[None]=None
            agenda=[(tree,(s,))]
            while agenda:
                pay();t,front=agenda.pop()
                if None in t:
                    for obj in front:
                        pay();out[obj]=None
                        if len(out)>closure_budget.max_frontier:raise _Limit('frontier_limit')
                    if role.functional and len(out)>1:raise _Refuse('competing_conditional_values')
                for pred,branch in t.items():
                    pay()
                    if pred is None:continue
                    nxt={}
                    for obj in front:
                        pay();k=(obj,pred);children.add(k)
                        for val in resolve(k,depth+1):
                            pay();nxt[val]=None
                            if len(nxt)>closure_budget.max_frontier:raise _Limit('frontier_limit')
                    if nxt:pay(len(nxt)+1);agenda.append((branch,tuple(nxt)))
            active.remove(key);pay(len(out)+len(deps)+len(children));memo[key]=_State(tuple(out),tuple(deps),tuple(children));return memo[key].values
        out=resolve(root);base=signature(root)[1];pay(len(base)+2+len(out)*(2+len(out).bit_length())+len(result.values));base=set(base)
        expected=tuple((x,'observed' if x in base else 'conditional') for x in sorted(out))
        status='unknown' if not expected else 'fact' if all(s=='observed' for _,s in expected) else 'conditional_derived'
        if tuple((x.object,x.status) for x in result.values)!=expected or result.status!=status:raise _Refuse('incomplete_or_misclassified_endpoint_set')
        # A cache must contain only states actually required by this current
        # root. Reused sub-DAG children were not revisited individually.
        if capture and old is not None and not dirty:
            # All exact demanded *logical* signatures match, including empty.
            # The previous private closure graph remains immutable and contains
            # no receipts. Current witness/source/catalog verification was full.
            pay(1,'capture');handle=ClosureHandle(_TOKEN)
            _HANDLES[handle]=replace(old,generation=pin.generation)
        elif capture:
            kept={};sig={};spr=defaultdict(list);cpr=defaultdict(list);queue=[root]
            while queue:
                pay(1,'capture');k=queue.pop()
                if k in kept:continue
                if len(kept)>=closure_budget.max_relation_states:raise _Limit('capture_state_limit')
                t=memo.get(k)
                if t is None:
                    if old is None or k in dirty or k not in old.states:raise _Refuse('missing_reused_dependency')
                    t=old.states[k]
                kept[k]=t;pay(1+len(t.slots)+len(t.children),'capture')
                for sk in t.slots:
                    sig[sk]=signature(sk,'capture');spr[sk].append(k)
                for child in t.children:cpr[child].append(k);queue.append(child)
            pay(1+len(spr)+len(cpr),'capture')
            handle=ClosureHandle(_TOKEN);_HANDLES[handle]=_Record(binding,pin.owner,pin.context,pin.generation,root,selection.law_digest,sig,kept,{k:tuple(v) for k,v in spr.items()},{k:tuple(v) for k,v in cpr.items()},shape)
        if world.version!=pin.generation or world.scope_versions.get(pin.context)!=pin.scope_version:raise _Refuse('snapshot_changed')
        values=expected
        return finish(True,'independent_current_incremental_closure')
    except _Limit as e:return finish(False,str(e))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:return finish(False,str(e))
