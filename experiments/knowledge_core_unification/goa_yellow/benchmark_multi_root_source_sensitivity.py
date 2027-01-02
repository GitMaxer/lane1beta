"""Prospective actual current root×single-source scenarios, full paid proof/cert."""
import argparse,json,random
from itertools import product
from collections import Counter
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .benchmark_regular_recursive import mixed
from .benchmark_multi_root_transfer import cluster
from .benchmark_multi_root_regular import scaling
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .test_multi_root_source_sensitivity import oracle,sem
from .multi_root_source_sensitivity import (SourceSensitivityBudget,certified_multi_root_source_sensitivity,verify_multi_root_source_sensitivity,selected_source_witness)
from .recursive_source_cuts import recursive_source_cuts
from .nested_source_cuts import CutBudget
SB=SourceSensitivityBudget(max_sources=128,max_expansion=524288,max_groups=131072,max_output=131072)
METHODS=('reverse','scenario_reverse','scenario_forward','root_scalar')

def cases(h):
    for i in range(48):
        seed=26291811+i*607;w,q,laws=mixed(h,seed);qs=tuple(Query(a,q.predicate) for a,t in w.entities.items() if t==w.schema[q.predicate].domain)
        labels=tuple(sorted({f.source for f in w.facts}|{'absent'}));labels=labels[:1 if i%7==0 else 2 if i%5==0 else len(labels)]
        yield seed,'small',w,qs,laws,labels
    for i,(r,n,reg) in enumerate(product((4,16,48),(4,16,48),('converge','disjoint','offset','dense','guarded'))):
        seed=26307117+i*733
        if seed%5==0:seed+=1
        w,qs,laws=scaling(h,seed,r,reg) if reg in ('converge','disjoint','offset') else cluster(h,seed,r,'dense' if reg=='dense' else 'guarded','A' if i%2 else 'B')
        # Independent actual fixture source assignment; no external authority
        # fit pins are altered or repinned. Redundant labels share same slot.
        assert not any(l.fit_versions for l in laws if l.key in ('AtoB','BtoA'))
        rng=random.Random(seed+1);labels=tuple(f'label{i}' for i in range(n));rows=[]
        for j,f in enumerate(w.facts):
            rows.append(replace(f,source=labels[rng.randrange(n)]))
            if j%11==0:rows.append(replace(f,key=f'backup-{j}',source=labels[(j+1)%n]))
        w=h.Map(w.entities,w.roles,tuple(rows));yield seed,reg,w,qs,laws,labels
    for i in range(12):
        seed=26384413+i*619;n=8+2*i;edges=[(j,j+1) for j in range(n-1) if i%3==0 and j%2==0];w,q,laws=fixture(h,n,edges,direction='right',seed=False,extra=(('x0','reach','x1','only'),) if i%2 else ());qs=tuple(Query(f'x{j}','reach') for j in range(min(n,1+i%6)));labels=tuple(['only']+[f'absent{j}' for j in range(1+i%7)]);yield seed,'near_empty',w,qs,laws,labels

def restricted(h,b):
    rows=[]
    for i in range(16):
        n=5+i%5;edge=[(j,j+1) for j in range(n-1) if i%2 or j!=n//2];w,q,laws=fixture(h,n,edge,direction='right',seed=True,extra=((f'x0','reach',f'x{n-1}','head'),));qs=(q,);labels=('head',);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        a=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy='observations_only',method='reverse',total_work_units=1000000,budget=FULL,source_budget=SB);assert a.complete,a.reason
        # Precisely matched existence sub-question: sole direct observed target
        # head source H, all Law.sources empty, exclude H. Existing source-cut
        # independent head qualification excludes H and target seed. Since H
        # is the sole head receipt, target seed is absent in both diagnostics.
        target=f'x{n-1}';expected=target in dict(sem(a.result)[0][0]);assert all(not l.sources for l in laws)
        x=recursive_source_cuts(b,w,p,q,laws,target=target,total_work_units=1000000,recursive_budget=FULL,cut_budget=CutBudget(max_cut_size=0),head_group='head',method='exhaustive',linear_mode='auto');assert x.complete,x.reason
        observed=x.status!='no_eligible_conditional';assert observed==expected,(i,x.status,expected)
        rows.append({'i':i,'conditional':expected,'new_all_endpoint_work':a.work,'old_single_target_support_diagnostic_work':x.work,'old_status':x.status})
    return rows

def run(h):
    b=bind_hkb_read(h.read);counts=Counter();rows=[];caps=(4096,16384,65536,262144,1000000);threshold={str(c):Counter() for c in caps}
    for i,(seed,reg,w,qs,laws,labels) in enumerate(cases(h)):
        policy='observations_only';p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(h,w,qs,laws,labels,policy);counts['worlds']+=1;counts['root_scenarios']+=len(qs)*len(labels);total=sum(len(s) for o in expected for s in o)
        row={'seed':seed,'reg':reg,'roots':len(qs),'labels':len(labels),'expected_available':total};counts['expected_available']+=total
        for m in METHODS:
            a=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy=policy,method=m,total_work_units=1000000,budget=FULL,source_budget=SB);assert a.work<=1000000
            row[m]={'complete':a.complete,'work':a.work,'base':a.base_work,'read':a.read_work,'verify':a.verification_work,'reason':a.reason}
            if a.complete:
                assert sem(a.result)==expected,(seed,m);counts['exact_root_scenarios']+=len(qs)*len(labels);counts['exact_available']+=total
                row[m]['groups']=len(a.result.groups);row[m]['scenario_witness_incidence']=sum(g.scenarios.bit_count() for g in a.result.groups)
                for cap in caps:
                    if a.work<=cap:threshold[str(cap)][m]+=1
                if m=='reverse':
                    v=verify_multi_root_source_sensitivity(b,w,p,qs,laws,a.result,labels=labels,policy=policy,total_work_units=1000000,budget=FULL,source_budget=SB);assert v.ok,v.reason;counts['external_verify']+=1
                    for qi in sorted({0,len(qs)//2,len(qs)-1}):
                        for j in sorted({0,len(labels)//2,len(labels)-1}):
                            if expected[qi][j]:
                                target,status=expected[qi][j][-1];z=selected_source_witness(a.result,qs[qi],target,labels[j],total_work_units=1000000,source_budget=SB);assert z.complete,z.reason;assert (z.steps[0].production is None)==(status=='observed');counts['selected_ordered_witness']+=1
                    if i%6==0:
                        z=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy=policy,method=m,total_work_units=a.work-1,budget=FULL,source_budget=SB);assert not z.complete and z.result is None and z.work<=a.work-1;counts['actual_cap_replay']+=1
            else:assert a.result is None
        rows.append(row)
    agg={}
    for reg in sorted({x['reg'] for x in rows}):
        rr=[r for r in rows if r['reg']==reg];q=[(r['reverse']['work'],min(r[m]['work'] for m in METHODS[1:] if r[m]['complete'])) for r in rr if r['reverse']['complete'] and any(r[m]['complete'] for m in METHODS[1:])]
        agg[reg]={'n':len(rr),'complete':{m:sum(r[m]['complete'] for r in rr) for m in METHODS},'paired':len(q),'wins':sum(a<b for a,b in q),'median':median(a/b for a,b in q) if q else None,'work':[sum(a for a,b in q),sum(b for a,b in q)]}
    compare=restricted(h,b);return {'counts':counts,'agg':agg,'threshold':threshold,'restricted_old_source_cut':compare,'rows':rows}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
