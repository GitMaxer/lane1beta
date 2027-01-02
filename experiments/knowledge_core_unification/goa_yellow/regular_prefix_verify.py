"""Independent set-frontier verifier for current shared product-prefix closure.

The existing verifier's rank, current receipt, type/guard, output and pin
checks are retained. The final closure alone shares independently computed
set frontiers; no producer cache or path witnesses supply completeness.
"""
from .regular_recursive import (_Regular,RegularVerification,RegularResult,ProductLink,
 ProductState,RegularValue,ObservedHop,_Ineligible)
from .recursive_reasoning import _Stop,_Refuse,RecursiveBudget
from .law_catalog import CatalogBudget
from .slot_signatures import capture_slots as _capture_slots
def verify_prefix_regular(binding,world,laws,result,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),capture_slots=False,max_prefix_entries=4096,query_wide=False,min_shared_prefix=1):
    """Independent rooted product-state soundness + all-transition closure.

    Reconstructs every enabled endpoint set from current HKB slots, without
    building the producer's witness paths or repeated IDB value propagation.
    """
    if type(min_shared_prefix) is not int or not 1<=min_shared_prefix<=4 or type(query_wide) is not bool or type(capture_slots) is not bool or type(max_prefix_entries) is not int or not 0<=max_prefix_entries<=65536:raise ValueError('invalid prefix verifier caps')
    e=_Regular(binding,world,pin,query,laws,budget,catalog_budget)
    try:
        if type(result) is not RegularResult or result.pin!=pin or result.query!=query or not result.complete or result.execution_permitted or result.write_permitted or result.status not in ('fact','conditional_derived','unknown'):raise _Refuse('invalid_result')
        if len(result.tree)+len(result.values)>budget.max_values:raise _Stop('value_limit')
        e.preflight()
        if result.productions!=e.productions:raise _Refuse('production_mismatch')
        byid={p.key:p for p in e.productions};root=ProductState(query.subject,query.predicate);links={}
        def guard_witness(a,p,claimed):
            active,actual=e.guard(a,p)
            if not active or actual!=claimed:raise _Refuse('guard_witness_mismatch')
        def path_witness(a,p,hops):
            if type(hops) is not tuple or len(hops)!=len(p.prefix):raise _Refuse('path_length')
            current=a
            for role,h in zip(p.prefix,hops):
                if type(h) is not ObservedHop:raise _Refuse('hop_type')
                e.state(1+len(h.receipts))
                if h.subject!=current or h.predicate!=role or not h.receipts or e.read(current,role).get(h.object)!=h.receipts:raise _Refuse('hop_receipt_mismatch')
                current=h.object
            return current
        for l in result.tree:
            if type(l) is not ProductLink or type(l.state) is not ProductState:raise _Refuse('link_type')
            e.state()
            if l.state in links or type(l.depth) is not int or not 0<=l.depth<=budget.max_rank:raise _Refuse('duplicate_or_invalid_depth')
            if l.parent is None:
                if l.state!=root or l.depth or l.production is not None or l.hops or l.guard is not None:raise _Refuse('root_shape')
            else:
                parent=links.get(l.parent);p=byid.get(l.production)
                if parent is None or l.depth!=parent.depth+1 or p is None or p.head!=l.parent.predicate or p.tail!=l.state.predicate:raise _Refuse('invalid_product_parent')
                guard_witness(l.parent.subject,p,l.guard)
                if path_witness(l.parent.subject,p,l.hops)!=l.state.subject:raise _Refuse('product_endpoint_mismatch')
            links[l.state]=l
        if root not in links:raise _Refuse('missing_root')
        # Independent final state-set closure (not BFS or producer paths).
        endpoints=set();direct=e.read(root.subject,root.predicate)
        # Independent verifier uses set-only closure and separately compiled
        # prefix reference counts, never producer frontier, witness or cache.
        from collections import Counter
        shared={};counts_by_domain={}
        for h,ps in e.by.items():
            counts=counts_by_domain.setdefault(world.schema[h].domain,Counter()) if query_wide else Counter()
            for p in ps:
                e.charge(1+len(p.prefix))
                for i in range(1,len(p.prefix)+1):counts[p.prefix[:i]]+=1
            if not query_wide:
                e.charge(len(counts));shared[h]={k for k,n in counts.items() if n>1 and len(k)>=min_shared_prefix}
        if query_wide:
            by_domain={}
            for d,counts in counts_by_domain.items():
                e.charge(len(counts));by_domain[d]={k for k,n in counts.items() if n>1 and len(k)>=min_shared_prefix}
            for h in e.by:
                e.charge();shared[h]=by_domain[world.schema[h].domain]
        eligible={}
        if min_shared_prefix>1:
            for h,ps in e.by.items():
                yes=set()
                for p in ps:
                    e.charge(1+len(p.prefix))
                    if any(p.prefix[:i] in shared[h] for i in range(min_shared_prefix,len(p.prefix)+1)):yes.add(p.prefix)
                eligible[h]=yes
        memo={};retained=0
        for x in links:
            e.state();ob=e.read(x.subject,x.predicate);e.charge(len(ob));shared_here=shared[x.predicate]
            if not query_wide:memo={};retained=0
            for v in ob:
                if v not in endpoints and len(endpoints)>=budget.max_values:raise _Stop('output_limit')
                endpoints.add(v)
            for p in e.by[x.predicate]:
                active,_=e.guard(x.subject,p)
                if not active:continue
                front={x.subject}
                # Independently walk the production prefix trie. Cached
                # frontiers contain *only* endpoint sets of current raw slots.
                # All enabled production closures must still be checked.
                relevant=shared_here if min_shared_prefix==1 or p.prefix in eligible[x.predicate] else ()
                for i,pred in enumerate(p.prefix,1):
                    prefix=p.prefix[:i]
                    key=(x.subject,prefix) if query_wide else prefix
                    if relevant:
                        e.charge()
                        if key in memo:
                            front=memo[key]
                            if not front:break
                            continue
                    nxt=set();e.charge(len(front)*(1+len(front).bit_length()))
                    for u in sorted(front):
                        vs=e.read(u,pred);e.state(len(vs))
                        for v in vs:
                            if v not in nxt and len(nxt)>=budget.max_values:raise _Stop('frontier_limit')
                            nxt.add(v)
                    front=nxt
                    if prefix in relevant:
                        e.charge(1+len(front))
                        if retained+1+len(front)<=max_prefix_entries:
                            memo[key]=front;retained+=1+len(front)
                    if not front:break
                e.state(len(front))
                if p.tail is None:
                    for v in front:
                        if v not in endpoints and len(endpoints)>=budget.max_values:raise _Stop('output_limit')
                        endpoints.add(v)
                else:
                    for v in front:
                        if ProductState(v,p.tail) not in links:raise _Refuse('missing_enabled_product_state')
        seen=set();previous=None
        for v in result.values:
            if type(v) is not RegularValue:raise _Refuse('value_type')
            e.state(1+len(v.observed_receipts))
            if v.terminal not in links or v.object in seen or (previous is not None and v.object<=previous) or type(v.rank) is not int or not 0<=v.rank<=budget.max_rank:raise _Refuse('invalid_output')
            seen.add(v.object);previous=v.object;link=links[v.terminal];status='observed' if v.object in direct else 'conditional_law'
            if v.status!=status:raise _Refuse('observed_status_mismatch')
            if v.production is None:
                if v.hops or v.guard is not None or not v.observed_receipts or e.read(v.terminal.subject,v.terminal.predicate).get(v.object)!=v.observed_receipts or v.rank!=link.depth:raise _Refuse('observed_terminal_witness')
            else:
                p=byid.get(v.production)
                if p is None or p.head!=v.terminal.predicate or p.tail is not None or v.observed_receipts or v.rank!=link.depth+1:raise _Refuse('terminal_production_witness')
                guard_witness(v.terminal.subject,p,v.guard)
                if path_witness(v.terminal.subject,p,v.hops)!=v.object:raise _Refuse('terminal_endpoint_mismatch')
            if status=='observed' and (v.terminal!=root or v.production is not None):raise _Refuse('root_observation_not_preserved')
        e.charge(len(endpoints)+len(e.missing)*(1+len(e.missing).bit_length()))
        if seen!=endpoints:raise _Refuse('output_not_exact')
        if tuple(sorted(e.missing))!=result.missing_guards:raise _Refuse('missing_guard_mismatch')
        expected='unknown' if not seen else 'fact' if seen<=direct.keys() else 'conditional_derived'
        if expected!=result.status:raise _Refuse('status_mismatch')
        before_capture=e.engine.work;signatures=_capture_slots(e.slots,e.charge) if capture_slots else None
        return RegularVerification(True,'ranked_rooted_product_and_current_prefix_set_closure',e.engine.work,signatures,e.engine.work-before_capture)
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError) as ex:return RegularVerification(False,str(ex),e.engine.work)
