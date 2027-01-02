import hashlib,json
from pathlib import Path
from dataclasses import replace
try:
    from .incremental_compatibility import RevisionInput,build_revision_chain
    from .test_grouped_fact_masks import load_actual
    from .benchmark_representation_selector import fixture
    from .view_representation_selector import select_verified_view_representation
    from .grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from .constructor_selector import build_selected_from_explicit_pairs
except ImportError:
    from incremental_compatibility import RevisionInput,_build_revision_chain
    from test_grouped_fact_masks import load_actual
    from benchmark_representation_selector import fixture
    from view_representation_selector import _verified_view_select
    from grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from constructor_selector import build_selected_from_explicit_pairs
HERE=Path(__file__).parent
LOCK='4913bc879a3b36b688f7f831407f9b3d12e42f46825c4369d57614b3530d2894'
SEEDS=(51001,51007,51011)
SIZES=(8,24,64,128)
FAMILIES=('sparse','dense','forbidden_heavy','typed_chain','mixed')
CAP=10**9

def make_steps(h,Request,Budget,extract,n,f,seed):
    world,keys=fixture(h,f,n,seed);roles=tuple(r.name for r in world.roles)
    subjects=tuple(sorted({world.records[k].subject for k in keys}|{'a0'}))
    eb=Budget(max_work_units=CAP,max_edges=n+16,max_nodes=3*n+32,max_seeds=len(subjects)+4,
              max_lookups=max(32,len(subjects)*len(roles)+4),max_rows=n+16,
              max_role_checks=max(32,len(subjects)*len(roles)+4))
    worlds=[('initial',world)]
    def add(name,w):worlds.append((name,w));return w
    world=add('add_prefix',world.revise(add=(h.Fact('0prefix','C','a0','af','a1','novel'),)))
    world=add('add_middle',world.revise(add=(h.Fact('r0003x','C','a0','aa','a2','shared'),)))
    world=add('add_end',world.revise(add=(h.Fact('zzend','C','a0','aa','a2','shared'),)))
    world=add('retract',world.revise(retract=('r0001',)))
    old=world.records['r0002'];world=add('same_key_source_change',world.revise(retract=(old.key,),add=(replace(old,source='updated'),)))
    old=world.records['r0004'];target=world.schema[old.role].target.lower()+'2'
    if old.obj==target:target=world.schema[old.role].target.lower()+'3'
    world=add('same_key_object_change',world.revise(retract=(old.key,),add=(replace(old,obj=target),)))
    old=world.records['r0005'];world=add('same_key_role_change',world.revise(retract=(old.key,),add=(replace(old,subject='a0',role='af',obj='a3'),)))
    world=add('conflict',world.revise(add=(h.Fact('r0003y','C','a0','af','a2','novel'),)))
    world=add('outside_scope',world.revise(add=(h.Fact('foreign2','other','a0','af','a2','outside'),)))
    changed_roles=tuple(replace(r,functional=not r.functional) if r.name=='aa' else r for r in world.roles)
    world=add('schema_functionality',h.Map(world.entities,changed_roles,world.facts))
    changed=tuple(replace(f,source=f.source+'new') if f.scope=='C' else f for f in world.facts)
    world=add('all_dirty',h.Map(world.entities,world.roles,changed))
    steps=[]
    for name,w in worlds:
        req=Request('owner',w.version,'C',roles,1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        view=extract(w,req,eb,owner='owner')
        assert view.complete and set(e.id for e in view.edges)=={x.key for x in w.facts if x.scope=='C'},(name,n,f,view.reason)
        steps.append((name,RevisionInput(w,view,eb,CAP)))
    return tuple(steps)

def run_chain(steps,verify,reuse):
    if __package__:return build_revision_chain(steps,owner='owner',reuse=reuse)
    return _build_revision_chain(steps,'owner',reuse,verify)

def graph_signature(g):return g.ids,g.rows,g.forbidden

def main():
    assert hashlib.sha256((HERE/'REVISION_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for f in FAMILIES:
                named=make_steps(h,Request,Budget,extract,n,f,seed);steps=tuple(s for _,s in named)
                inc=run_chain(steps,verify,True);full=run_chain(steps,verify,False)
                for (name,s),r,d in zip(named,inc,full):
                    assert r.ok and d.ok,(name,n,f,r)
                    w,v,eb=s.world,s.view,s.verification_budget;ids=tuple(e.id for e in v.edges);m=len(ids)
                    kwargs=dict(owner='owner',generation=w.version,scope='C',scope_version=w.scope_versions['C'])
                    p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=ids,budget=m+m*(m-1)//2)
                    b=build_selected_from_explicit_pairs(p.ids,p.compatible,p.forbidden,budget=CAP)
                    assert b.ok and graph_signature(r.graph)==graph_signature(d.graph)==graph_signature(b.graph)
                    group=grouped_fact_graph(w,keys=ids,budget=CAP,**kwargs);assert group.ok
                    audit=verify_group_certificate(w,group,owner='owner',budget=CAP);assert audit.ok
                    assert graph_signature(group.graph)==graph_signature(b.graph)
                    selector=select_verified_view_representation(w,v,eb,owner='owner',total_budget=CAP) if __package__ else _verified_view_select(w,v,eb,'owner',CAP,verify)
                    assert selector.ok and graph_signature(selector.representation.graph)==graph_signature(b.graph)
                    assert r.verification_work==d.verification_work==selector.verification_work
                    rows.append(dict(seed=seed,n=n,family=f,transition=name,current=m,verify=r.verification_work,
                        extraction=v.cost.work_units,incremental=r.work,full_masks=d.work,full_pair=p.work+b.work+r.verification_work,
                        full_group=group.work+audit.work+r.verification_work,selector=selector.work,changed_pairs=r.checked_pairs,
                        reused_pairs=r.reused_pairs,unchanged=r.unchanged_vertices,runs=r.run_count,constructor=r.constructor_work,
                        edges=len(p.compatible),forbidden=len(p.forbidden)))
                # Explicit same caps; each successful exact work can be replayed,
                # and one-less cutoff last step has no graph authority.
                exact=tuple(replace(s,total_budget=r.work) for s,r in zip(steps,inc))
                assert all(r.ok for r in run_chain(exact,verify,True))
                under=exact[:-1]+(replace(exact[-1],total_budget=exact[-1].total_budget-1),)
                refused=run_chain(under,verify,True)[-1]
                assert not refused.ok and refused.graph is None and refused.work<=refused.budget
    (HERE/'REVISION_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
