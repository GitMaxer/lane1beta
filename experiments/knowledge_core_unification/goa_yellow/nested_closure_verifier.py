"""Independent semantic closure over verified current observed HKB slots.

The producer's proof nodes establish sound witnesses, not completeness. This
separate verifier checks reachable demands using sets, not producer proof
construction or memo/frontier receipts. It can certify the output set but
does not certify byte-identical replay or empirical law validity.
"""
from dataclasses import dataclass, replace
from .nested_reasoning import (NestedResult,NestedBudget,verify_nested_witnesses)
from .extraction import ExtractionBudget

@dataclass(frozen=True)
class SemanticClosureVerification:
    ok: bool
    reason: str
    witness: object|None
    closure_work: int
    values: tuple=()
    demanded_slots: int=0
    relation_states: int=0
    completeness_verified: bool=False
    exact_replay_verified: bool=False
    execution_permitted: bool=False

    @property
    def work(self):
        return (self.witness.work if self.witness is not None else 0)+self.closure_work


class _Refuse(Exception):pass
class _Limit(Exception):pass

def verify_nested_closure(world,result,laws,*,owner,total_budget,
                          verification_budget=ExtractionBudget(max_nodes=512,max_edges=1024,
                              max_roles=64,max_lookups=1024,max_rows=4096,
                              max_role_checks=4096,max_seeds=1,max_work_units=100000),
                          closure_budget=NestedBudget(max_work_units=100000,max_law_depth=16),method='set_reference'):
    """Sound supplied witnesses plus independent exact demanded endpoint set.

    Does not trust a caller-provided verifier bit. The same invocation verifies
    current HKB rows and the supplied DAG. A validated catalog (separate) must
    establish that laws is the full authorized relevant declaration set.
    No extra observation or fact storage is performed.
    """
    if type(total_budget) is not int or total_budget<0:raise ValueError('nonnegative total budget required')
    if method not in ('set_reference','trie'):raise ValueError('unknown closure method')
    if not isinstance(verification_budget,ExtractionBudget) or not isinstance(closure_budget,NestedBudget):
        raise ValueError('invalid verification/closure budget')
    work=0;witness=None;states=0;demands=set()
    def finish(ok,reason,values=()):
        x=SemanticClosureVerification(ok,reason,witness,work,values,len(demands),states,ok)
        if x.work>total_budget:raise AssertionError('semantic closure exceeded total cap')
        return x
    if not isinstance(result,NestedResult) or type(laws) is not tuple:
        return finish(False,'invalid_input')
    if (result.status not in ('fact','conditional_derived','unknown') or not result.complete or
        result.conflicts or result.unresolved or result.stale_laws or result.cycle_roles or
        result.execution_permitted or result.write_permitted):
        return finish(False,'not_complete_positive_or_unknown')
    witness=verify_nested_witnesses(world,result,laws,owner=owner,
        verification_budget=replace(verification_budget,max_work_units=min(total_budget,verification_budget.max_work_units)))
    if not witness.ok:return finish(False,'witness:'+witness.reason)
    cap=min(total_budget-witness.work,closure_budget.max_work_units)
    def pay(n=1):
        nonlocal work
        if work+n>cap:raise _Limit('semantic_closure_work_limit')
        work+=n
    try:
        # Positive semantic results require the exact explicit root seed;
        # no navigation and no inference from coordinate similarity.
        pay(4)
        if (len(result.view.seeds)!=1 or result.view.seeds[0].subject!=result.query.subject or
                result.view.seeds[0].zone is not None or result.view.seeds[0].score is not None or
                result.query.object is not None):
            raise _Refuse('query_seed_mismatch')
        if (len(result.view.slots)>closure_budget.max_slots or
                len(result.view.edges)>closure_budget.max_edges or len(laws)>closure_budget.max_laws):
            raise _Limit('semantic_closure_shape_limit')
        edges={};slots={};laws_by_head={}
        # No trust in producer view digest alone; exact current witness
        # validation above checked cardinality, all row references and types.
        for e in result.view.edges:
            pay();edges[e.id]=e.object
        for slot in result.view.slots:
            pay();slots[slot.subject,slot.predicate]=slot
        for law in laws:
            pay(1+len(law.path));laws_by_head.setdefault(law.head,[]).append(law)
        actual={};memo={};active=set()
        def observed(s,p):
            key=(s,p);pay()
            if key in actual:return actual[key]
            if key not in slots or slots[key].status=='truncated':
                raise _Refuse('unreported_or_truncated_demand')
            if len(demands)>=closure_budget.max_slots:raise _Limit('semantic_demand_limit')
            demands.add(key);sl=slots[key]
            if sl.status=='conflict':raise _Refuse('actual_functional_conflict')
            if sl.status not in ('observed','missing'):raise _Refuse('invalid_current_slot')
            values=set()
            for e in sl.edge_ids:
                pay();values.add(edges[e])
                if len(values)>closure_budget.max_frontier:raise _Limit('semantic_frontier_limit')
            actual[key]=frozenset(values)
            return actual[key]
        def ordered(values):
            pay(len(values)*(1+len(values).bit_length()));return sorted(values)
        def resolve(s,p,depth=0):
            nonlocal states
            key=(s,p);pay()
            if depth>closure_budget.max_law_depth:raise _Limit('semantic_depth_limit')
            if key in memo:return memo[key]
            if key in active:raise _Refuse('unexpected_role_cycle')
            if states>=closure_budget.max_relation_states:
                raise _Limit('semantic_state_limit')
            states+=1;active.add(key)
            pay(2)
            role=world.schema[p]
            if world.entities.get(s)!=role.domain:raise _Refuse('ill_typed_demand')
            base=observed(s,p)
            pay(len(base));values=set(base)
            for law in laws_by_head.get(p,()):
                pay(2+len(law.path)+(2 if law.guard else 0))
                world.check(law,s)
                if law.guard is not None:
                    # Only actual observed guards, never recursive derived values.
                    if law.guard[1] not in observed(s,law.guard[0]):continue
                frontier={s}
                for rel in law.path:
                    nxt=set()
                    for obj in ordered(frontier):
                        pay()
                        targets=resolve(obj,rel,depth+1)
                        for t in ordered(targets):
                            pay();nxt.add(t)
                            if len(nxt)>closure_budget.max_frontier:
                                raise _Limit('semantic_frontier_limit')
                    frontier=nxt
                    if not frontier:break
                for target in ordered(frontier):
                    pay();values.add(target)
                    if len(values)>closure_budget.max_frontier:
                        raise _Limit('semantic_frontier_limit')
                if role.functional and len(values)>1:raise _Refuse('competing_conditional_values')
            active.remove(key);memo[key]=frozenset(values)
            return memo[key]
        def get_slot(s,p):
            nonlocal states
            key=(s,p);pay()
            if key in actual:return actual[key]
            if key not in slots or slots[key].status=='truncated':
                raise _Refuse('unreported_or_truncated_demand')
            if len(demands)>=closure_budget.max_slots:raise _Limit('semantic_demand_limit')
            demands.add(key);sl=slots[key]
            if sl.status=='conflict':raise _Refuse('actual_functional_conflict')
            if sl.status not in ('observed','missing'):raise _Refuse('invalid_current_slot')
            v={}
            for e in sl.edge_ids:
                pay();v[edges[e]]=None
                if len(v)>closure_budget.max_frontier:raise _Limit('semantic_frontier_limit')
            pay(len(v));actual[key]=tuple(v)
            return actual[key]
        def resolve_trie(s,p,depth=0):
            nonlocal states
            key=(s,p);pay()
            if depth>closure_budget.max_law_depth:raise _Limit('semantic_depth_limit')
            if key in memo:return memo[key]
            if key in active:raise _Refuse('unexpected_role_cycle')
            if states>=closure_budget.max_relation_states:raise _Limit('semantic_state_limit')
            states+=1;active.add(key);pay(2)
            role=world.schema[p]
            if world.entities.get(s)!=role.domain:raise _Refuse('ill_typed_demand')
            base=get_slot(s,p);pay(len(base));values=dict.fromkeys(base)
            tree={}
            for law in laws_by_head.get(p,()):
                pay(2+len(law.path)+(2 if law.guard else 0))
                world.check(law,s)
                if law.guard is not None:
                    guard_values=get_slot(s,law.guard[0]);pay(len(guard_values))
                    if law.guard[1] not in guard_values:continue
                node=tree
                for rel in law.path:
                    pay(2);node=node.setdefault(rel,{})
                pay();node[None]=None
            # This is an independently built active-path trie, not any
            # producer memo state. Each terminal is a complete declared path;
            # terminal prefixes coexist with deeper paths.
            todo=[(tree,(s,))]
            while todo:
                pay();node,frontier=todo.pop()
                if None in node:
                    for obj in frontier:
                        pay();values[obj]=None
                        if len(values)>closure_budget.max_frontier:raise _Limit('semantic_frontier_limit')
                    if role.functional and len(values)>1:raise _Refuse('competing_conditional_values')
                for rel,child in node.items():
                    pay()
                    if rel is None:continue
                    nxt={}
                    for obj in frontier:
                        pay()
                        for target in resolve_trie(obj,rel,depth+1):
                            pay();nxt[target]=None
                            if len(nxt)>closure_budget.max_frontier:raise _Limit('semantic_frontier_limit')
                    if nxt:
                        pay(len(nxt)+1);todo.append((child,tuple(nxt)))
            active.remove(key);pay(len(values));memo[key]=tuple(values)
            return memo[key]
        values=(resolve_trie if method=='trie' else resolve)(result.query.subject,result.query.predicate)
        root_actual=actual[result.query.subject,result.query.predicate]
        if method=='trie':
            pay(len(root_actual));root_actual=frozenset(root_actual)
        pay(2+len(values)*(2+len(values).bit_length())+len(result.values))
        expected=tuple((v,'observed' if v in root_actual else 'conditional') for v in sorted(values))
        supplied=tuple((v.object,v.status) for v in result.values)
        status='unknown' if not expected else 'fact' if all(s=='observed' for _,s in expected) else 'conditional_derived'
        if supplied!=expected or status!=result.status:
            raise _Refuse('incomplete_or_misclassified_endpoint_set')
        if world.version!=result.generation or world.scope_versions.get(result.context)!=result.scope_version:
            raise _Refuse('snapshot_changed')
        return finish(True,'independent_current_semantic_closure',expected)
    except _Limit as e:return finish(False,str(e))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:
        return finish(False,str(e))
