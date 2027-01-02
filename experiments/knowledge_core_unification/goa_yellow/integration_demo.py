"""Reproducible detached public contract smoke, using the exact HKB Map.

Synthetic examples only. This never updates HKB or emits a physical event.
Run as a module with GOA_HKB_CORE_PATH pointing to the pinned source.
"""
import json
import os
from .benchmark_pipeline import load_actual
from .cognitive_menu import dispatch, GraphIntent, RelationIntent
from .extraction import GraphRequest, NavigationBatch, NavigationSeed
from .navigation_read import NavigationIntent
from .proofs import Query


def run(h):
    entities={x:'T' for x in ('a','b','x','y','z')}
    roles=tuple(h.Role(r,'T','T') for r in ('r1','r2','head'))
    facts=(h.Fact('f1','C','a','r1','x','source1'),
           h.Fact('f2','C','x','r2','y','source2'),
           h.Fact('f3','C','a','head','y','source3'),
           h.Fact('f4','C','b','head','z','source4'))
    w=h.Map(entities,roles,facts)
    pin=w.version; owner='detached_demo'
    law=h.Law('composed',('r1','r2'),'head')
    query=Query('a','head')
    cue=(1.,)+(0.,)*63
    navigation=NavigationBatch(owner,pin,'C',(
        NavigationSeed('a',0,cue),NavigationSeed('b',0,cue)))
    nav_req=GraphRequest(owner,pin,'C',('head',),1,cue=cue,active_zones=(0,),
                         expected_scope_version=w.scope_versions['C'])
    local_req=GraphRequest(owner,pin,'C',('r1','r2','head'),2,subjects=('a',),
                           expected_scope_version=w.scope_versions['C'])
    cases=(
        ('fast_fact',RelationIntent(owner,pin,'C',query),{},'fact'),
        ('conditional_composition',RelationIntent(owner,pin,'C',query,(law,),True),{},'derived'),
        ('source_independence',RelationIntent(owner,pin,'C',query,(law,),True,'support_masked'),{},'conditional_supported'),
        ('unresolved_identity',NavigationIntent(nav_req),{'navigation':navigation},'ambiguous'),
        ('compatibility',GraphIntent(local_req),{'build_mode':'view_selected'},'compatibility_witness'),
        ('relaxed_hypothesis',GraphIntent(local_req,'kplex_hypothesis','pruned'),{},'hypothesis'),
    )
    rows=[]
    for label,intent,options,expected in cases:
        out=dispatch(w,intent,budget=4096,**options)
        assert out.status==expected,(label,out.status,out.reason)
        assert out.charged<=out.effective_budget and not out.execution_permitted and w.version==pin
        rows.append(dict(case=label,status=out.status,reason=out.reason,
                         work=out.charged,scope=out.cost_scope,execution_permitted=False))
    missing=w.revise(retract=('f3',))
    out=dispatch(missing,RelationIntent(owner,missing.version,'C',query,(law,),True,'obligation_plan'),budget=4096)
    assert out.status=='obligations' and not out.execution_permitted and not out.result.write_permitted
    rows.append(dict(case='missing_observation',status=out.status,reason=out.reason,
                     work=out.charged,scope=out.cost_scope,execution_permitted=False))
    stale=dispatch(missing,RelationIntent(owner,pin,'C',query),budget=4096)
    assert stale.status=='refused' and stale.charged==0
    rows.append(dict(case='stale_snapshot',status=stale.status,reason=stale.reason,
                     work=stale.charged,scope=stale.cost_scope,execution_permitted=False))
    return dict(authority='exact_pinned_HKB_Map_synthetic_fixture',physical_ticks=0,
                hkb_writes=0,rows=rows)


if __name__=='__main__':
    print(json.dumps(run(load_actual(os.environ['GOA_HKB_CORE_PATH'])),indent=2))
