"""Fresh actual current HKB scope comparisons vs independent public controls."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .context_comparison import read_context_comparison,ContextComparisonBudget,ScopeRoleConstraint
from .test_context_comparison import fixture,oracle_slot,check_actual

def revision_case(c,w,i,kind):
    if kind in ('source_revision','stale_scope'):
        scope=i.scopes[-1].context;row=w.lookup(scope,'s0','r0')[0]
        x=w.revise(retract=(row.key,),add=(replace(row,source='new-source-only'),))
        specs=i.scopes if kind=='stale_scope' else tuple(replace(s,scope_version=x.scope_versions[s.context]) for s in i.scopes)
        return x,replace(i,generation=x.version,scopes=specs)
    if kind=='schema_revision':
        roles=tuple(replace(r,functional=not r.functional) if r.name=='r0' else r for r in w.roles)
        x=c.Map(dict(w.entities),roles,w.facts)
        return x,replace(i,generation=x.version,scopes=tuple(replace(s,scope_version=x.scope_versions[s.context]) for s in i.scopes))
    if kind=='unknown_role':
        spec=replace(i.scopes[0],constraints=i.scopes[0].constraints+(ScopeRoleConstraint('not-current-role'),))
        return w,replace(i,scopes=(spec,)+i.scopes[1:])
    return w,i

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);p.add_argument('--seeds',type=int,default=4);a=p.parse_args()
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('heterogeneous','uniform','plain','agreement','source_only','different','missing_conflict','unequal',
            'source_revision','stale_scope','schema_revision','unknown_role')
    methods=('scope_union','scope_union_reserved','role_batch','per_slot')
    caps=(2048,4096,8192,16384,32768,65536,131072,262144,1000000)
    limits=ContextComparisonBudget(max_requested_slots=4096,max_rows_per_scope=4096,max_total_rows=32768,max_nodes_per_scope=4096,
                                    max_comparison_entries=8192,max_pairs=16384)
    rows=[];slot_oracles=slot_checks=pair_checks=source_only=observed_difference=conflict_pairs=unresolved_pairs=0
    for z,kind in enumerate(kinds):
        for j in range(a.seeds):
            seed=966200+z*100+j;scopes=(2,4,8,12)[j%4];subjects=(4,6,8,12)[j%4];roles=(2,4,8,12)[j%4]
            base='agreement' if kind in ('source_revision','stale_scope') else 'heterogeneous' if kind in ('schema_revision','unknown_role') else kind
            w,i=fixture(c,seed,subjects,roles,scopes,base);w,i=revision_case(c,w,i,kind)
            truth=tuple(oracle_slot(w,spec,subject,constraint) for spec in i.scopes for constraint in spec.constraints for subject in i.subjects)
            slot_oracles+=len(truth);expected_qualified=sum(s.qualified for s in truth);full=None
            for cap in caps:
                for method in methods:
                    r=read_context_comparison(binding,w,i,budget=cap,method=method,limits=limits)
                    assert r.work_units<=cap
                    check_actual(w,i,r,allow_partial=True)
                    qualified=sum(x.qualified for x in r.slots);slot_checks+=qualified
                    pair_checks+=sum(len(cmp.pairs) for cmp in r.comparisons)
                    if cap==1000000:
                        assert r.comparison_complete and r.slots==truth,(kind,method,r.reason,len(r.slots),len(truth))
                        assert qualified==expected_qualified
                        if full is None:
                            full=r.comparisons
                            for cmp in r.comparisons:
                                source_only+=sum(p.source_only_difference for p in cmp.pairs)
                                observed_difference+=sum(p.status=='observed_values_differ' for p in cmp.pairs)
                                conflict_pairs+=sum(p.status=='conflict_present' for p in cmp.pairs)
                                unresolved_pairs+=sum(p.status=='unresolved_observations' for p in cmp.pairs)
                        else:assert r.comparisons==full
                    rows.append(dict(kind=kind,scopes=scopes,subjects=subjects,roles=roles,cap=cap,method=method,
                        complete=int(r.complete_all_slots and r.comparison_complete),metadata_complete=int(r.comparison_complete),
                        qualified=qualified,expected=expected_qualified,work=r.work_units,
                        extraction=r.cost.extraction,verification=r.cost.verification,projection=r.cost.projection,comparison=r.cost.comparison))
    summary=[]
    for group in (*kinds,2,4,8,12,'ALL'):
        for cap in caps:
            for m in methods:
                sub=[r for r in rows if r['cap']==cap and r['method']==m and (group=='ALL' or group==r['kind'] or group==r['scopes'])]
                if not sub:continue
                good=[r for r in sub if r['metadata_complete']]
                summary.append(dict(group=group,cap=cap,method=m,attempts=len(sub),complete=sum(r['complete'] for r in sub),
                    metadata_complete=len(good),qualified=sum(r['qualified'] for r in sub),expected=sum(r['expected'] for r in sub),
                    median_work=median(r['work'] for r in sub),median_qualified_work=median(r['work'] for r in good) if good else None,
                    median_extraction=median(r['extraction'] for r in good) if good else None,
                    median_verification=median(r['verification'] for r in good) if good else None,
                    median_projection=median(r['projection'] for r in good) if good else None,median_comparison=median(r['comparison'] for r in good) if good else None))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,actual_maps=len(kinds)*a.seeds,independent_actual_slot_oracles=slot_oracles,
        same_total_trials=len(rows),actual_qualified_slot_checks=slot_checks,actual_pair_checks=pair_checks,
        unrestricted_source_only_differences=source_only,unrestricted_observed_differences=observed_difference,
        unrestricted_conflict_pairs=conflict_pairs,unrestricted_unresolved_pairs=unresolved_pairs,wrong_definitive=0,summary=summary)
    Path(a.json).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items()if k!='summary'},indent=2));print(json.dumps([r for r in summary if r['group']=='ALL'],indent=2))
if __name__=='__main__':main()
