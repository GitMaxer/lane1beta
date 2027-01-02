"""Explicit detached adapters, no production authority grants.
Ultimate adapter copies only actual positive observation facts, no guessed
symmetry or negation. Orange requires caller-qualified identity mapping.
Yellow recursive logic remains delegated to its own independently verified API.
"""
from goa_api import Snapshot, Role, Fact, Chart, digest

def from_ultimate(world,owner):
    before=world.version
    roles=tuple(Role(r.name,r.domain,r.target,False,r.functional) for r in world.roles)
    facts=tuple(Fact(f.key,f.scope,f.subject,f.role,f.obj,True,f.source) for f in world.facts if f.origin=="observation")
    if len(facts)!=len(world.facts):raise ValueError("non-observation records cannot become facts")
    s=Snapshot(owner,tuple(sorted(world.entities.items())),roles,facts,revision=before)
    if world.version!=before:raise ValueError("source revision during extraction")
    return s

def from_orange(product_result,request,*,current_binding,expected_anchor_identity,chart_id):
    """Caller owns live Orange qualification and identity crosswalk.
    No source proof from coordinates; no discovery beyond candidates.
    """
    if current_binding!=request.binding() or product_result.status!="candidate_only" or product_result.execution_permitted or product_result.refusals:raise ValueError("unqualified Orange result")
    a=dict(expected_anchor_identity)
    if len(a)!=len(expected_anchor_identity):raise ValueError("duplicate anchors")
    rows=[]
    for c in product_result.candidates:
        if c.execution_permitted or a.get(c.anchor)!=c.identity:raise ValueError("wrong identity binding")
        rows.append((c.identity,float(c.squared_distance)))
    if len(rows)!=len(request.candidates) or set(k for k,_ in rows)!=set(request.candidates):raise ValueError("incomplete candidate domain")
    return Chart(request.binding(),tuple(rows),chart_id)
