import json,hashlib
from dataclasses import replace
try:
    from .benchmark_incremental_compatibility import *
except ImportError:
    from benchmark_incremental_compatibility import *
    from view_representation_selector import _verified_view_select
LOCK2='a0f5f3706e7b20223522aec060fd414c9775b7b3c942856258c7749469b254fa'

def fixed_controls(s,oracle,verify):
    w,v,eb,cap=s.world,s.view,s.verification_budget,s.total_budget
    vr=verify(w,v,replace(eb,max_work_units=min(eb.max_work_units,cap)),owner='owner')
    remaining=cap-vr.work_units
    if not vr.ok or not v.complete:
        return {'full_pair':(None,vr.work_units),'full_group':(None,vr.work_units)}
    keys=tuple(e.id for e in v.edges);n=len(keys)
    if remaining<n:
        pair=None;pwork=0
    else:
        p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=keys,budget=remaining)
        pair=None;pwork=p.work
        if p.complete:
            b=build_selected_from_explicit_pairs(p.ids,p.compatible,p.forbidden,budget=remaining-p.work)
            pair=b.graph if b.ok else None;pwork+=b.work
    g=grouped_fact_graph(w,keys=keys,budget=remaining,owner='owner',generation=w.version,scope='C',scope_version=w.scope_versions['C'])
    gwork=g.work;group=None
    if g.ok:
        audit=verify_group_certificate(w,g,owner='owner',budget=remaining-gwork);gwork+=audit.work
        if audit.ok:group=g.graph
    return {'full_pair':(pair,vr.work_units+pwork),'full_group':(group,vr.work_units+gwork)}

def main():
    assert hashlib.sha256((HERE/'REVISION_TIGHT_PROTOCOL.md').read_bytes()).hexdigest()==LOCK2
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (51101,51109):
        for n in SIZES:
            for f in FAMILIES:
                named=make_steps(h,Request,Budget,extract,n,f,seed)
                truth=[]
                for name,s in named:
                    w,v=s.world,s.view;keys=tuple(e.id for e in v.edges);m=len(keys)
                    p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=keys,budget=m+m*(m-1)//2)
                    b=build_selected_from_explicit_pairs(p.ids,p.compatible,p.forbidden,budget=CAP)
                    assert b.ok;truth.append(graph_signature(b.graph))
                for factor in (2,8):
                    steps=tuple(replace(s,total_budget=(16*n*n+128*n if i==0 else factor*n*n+32*n)) for i,(_,s) in enumerate(named))
                    inc=run_chain(steps,verify,True);full=run_chain(steps,verify,False)
                    for i,(name,s) in enumerate(zip((name for name,_ in named),steps)):
                        controls=fixed_controls(s,oracle,verify)
                        selector=select_verified_view_representation(s.world,s.view,s.verification_budget,owner='owner',total_budget=s.total_budget) if __package__ else _verified_view_select(s.world,s.view,s.verification_budget,'owner',s.total_budget,verify)
                        controls.update(incremental=(inc[i].graph,inc[i].work),full_masks=(full[i].graph,full[i].work),selector=(selector.representation.graph if selector.ok else None,selector.work))
                        for k,(g,work) in controls.items():
                            assert work<=s.total_budget
                            if g is not None:assert graph_signature(g)==truth[i]
                            rows.append(dict(seed=seed,n=n,family=f,transition=name,factor=factor,cap=s.total_budget,method=k,ok=g is not None,work=work,prior_route=inc[i].route if k=='incremental' else None))
    (HERE/'REVISION_TIGHT_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
