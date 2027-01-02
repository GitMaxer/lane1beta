"""Opt-in graph-free exact maximum cardinality for bounded local HKB views.

Uses the same explicitly pinned compatibility classifier as cardinality_topology.
No pair graph, subject-width bitsets, or global Map enumeration. Not a new
truth authority; duplicate observation rows count as rows, not independent
support. A capped search/audit publishes no partial witness.
"""
from dataclasses import replace
try:
    from .cardinality_topology import (CardinalityResult,CardinalityStats,CardinalityAudit,ENTRY,_summaries_hash,_audit)
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .proposition_diversity import _P,CONTRACT
except ImportError:
    from cardinality_topology import (CardinalityResult,CardinalityStats,CardinalityAudit,ENTRY,_summaries_hash,_audit)
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from proposition_diversity import _P,CONTRACT

MAX_LOCAL_ROWS=4096
MODE='large_cardinality_sparse'


def _sparse(entries,m):
    props,singles,bundles,groups,multi=_summaries_hash(entries,m)
    best=0;key=None;parts=();pairs=triangles=0
    def consider(k,ps):
        nonlocal best,key,parts
        m.pay(3+len(ps));count=sum(map(len,ps))
        if count>best or (count==best and count>0 and (key is None or k<key)):
            best,key,parts=count,k,ps
    for p,ls in props.items():m.pay(1);consider((0,p),(ls,))
    for (src,a),ls in singles.items():m.pay(1);consider((1,src,a),(ls,))
    outgoing={};incoming={};arcs=[]
    for (src,a,b),ls in bundles.items():
        m.pay(3);target=singles.get((src,b))
        if target is not None:
            pairs+=1;consider((2,src,a,b),(ls,target));arcs.append((src,a,b))
            m.pay(4);outgoing.setdefault((src,a),set()).add(b);incoming.setdefault((src,b),set()).add(a)
    # Each directed triangle has exactly one least-subject starting arc.
    # Iterate the shorter adjacency set; no all-pairs or wide matrices.
    for src,a,b in arcs:
        m.pay(4)
        if a>=b:continue
        left=outgoing.get((src,b),());right=incoming.get((src,a),())
        if len(left)>len(right):left,right=right,left
        for c in left:
            m.pay(2)
            if c>a and c in right:
                triangles+=1;consider((3,src,a,b,c),(bundles[src,a,b],bundles[src,b,c],bundles[src,c,a]))
    m.pay(4+best*(3+max(1,best.bit_length())))
    witness=tuple(sorted(x for ls in parts for x in ls))
    stats=CardinalityStats(len(entries),groups,len(entries)-groups,len(props),multi,len(singles),len(bundles),pairs,triangles,
            ('global_proposition','single_subject','directed_pair','directed_triangle')[key[0]] if key is not None else 'empty')
    return witness,best,stats


def large_cardinality_witness(world,view,verification_budget,*,owner:str,total_budget:int,max_local_rows:int,compatibility_contract=CONTRACT):
    from .extraction import verify_current_view
    return _run(world,view,verification_budget,owner,total_budget,max_local_rows,compatibility_contract,verify_current_view)


def _run(world,view,vb,owner,total_budget,max_local_rows,contract,verify):
    if contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    if type(total_budget) is not int or total_budget<0 or type(max_local_rows) is not int or not 0<=max_local_rows<=MAX_LOCAL_ROWS:
        raise ValueError('explicit bounded local row cap')
    v=prep=solve=audit=None;entry=0
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason,witness=(),count=None,upper=None):
        return CardinalityResult(owner,gen,scope,sv,MODE,status,reason,witness,count,upper,v,audit,
            entry+(prep.work if prep else 0),solve.work if solve else 0,total_budget)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    entry=ENTRY
    edges=getattr(view,'edges',None)
    if type(edges) is not tuple or len(edges)>max_local_rows:return finish('refused','explicit_local_row_cap')
    v=verify(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-entry)),owner=owner)
    if not v.ok or not view.complete:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-entry-v.work_units
    # No bitset pay() calls in either sparse traversal, sorted audit or record
    # preparation; the inherited meter's word-width clamp is never used.
    prep=_Meter(remaining,0);entries=[];role_cache={}
    try:
        _pin(world,owner,gen,scope,sv,prep)
        for e in view.edges:
            prep.pay(6);role=role_cache.get(e.predicate)
            if role is None:prep.pay(4);role=world.schema.get(e.predicate);role_cache[e.predicate]=role
            prep.need(role is not None and role.functional==e.functional and e.context==scope and e.version==gen and e.scope_version==sv and e.polarity==1 and e.status=='observation','current_edge_pin')
            entries.append(_P(e.id,e.source,(e.subject,e.predicate,e.object),e.functional,role.domain,role.target))
    except _Budget:return finish('budget_exhausted','preparation_budget')
    except _Refuse as e:return finish('refused',str(e))
    remaining-=prep.work;solve=_Meter(remaining,0)
    try:witness,count,_=_sparse(entries,solve)
    except _Budget:return finish('budget_exhausted','topology_budget')
    except _Refuse as e:return finish('refused',str(e))
    remaining-=solve.work;am=_Meter(remaining,0)
    # Independent row reread, sorting/grouping, optimum replay and exact
    # witness compatibility audit. Sorted-path _audit uses sets, not bitsets.
    try:audit=_audit(world,view,owner,witness,count,am,False,True)
    except _Budget:audit=CardinalityAudit('budget_exhausted','audit_budget',am.work);return finish(audit.status,audit.reason)
    except _Refuse as e:audit=CardinalityAudit('refused',str(e),am.work);return finish(audit.status,audit.reason)
    return finish('verified','current_cardinality_compatibility',witness,count,audit.exact_upper)
