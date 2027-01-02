"""Fresh actual finite named joint source sensitivity, paid exact controls."""
import argparse,json,random
from itertools import product,combinations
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
from .test_multi_root_joint_source_sensitivity import oracle,sem,check_summary
from .multi_root_joint_source_sensitivity import (JointSourceBudget,certified_multi_root_joint_source_sensitivity,verify_multi_root_joint_source_sensitivity,selected_joint_source_witness)
from .multi_root_source_sensitivity import SourceSensitivityBudget,certified_multi_root_source_sensitivity
from .test_multi_root_source_sensitivity import sem as singleton_sem
from .recursive_source_cuts import recursive_source_cuts
from .nested_source_cuts import CutBudget
SB=JointSourceBudget(max_scenarios=256,max_labels=256,max_set_size=8,max_expansion=524288,max_groups=131072,max_output=131072)
SSB=SourceSensitivityBudget(max_sources=128,max_expansion=524288,max_groups=131072,max_output=131072)
METHODS=('reverse','scenario_reverse','scenario_forward','root_scalar')

def named(labels,rng,limit):
    singles=tuple((a,) for a in labels);pool=set()
    for _ in range(limit*3):
        k=rng.choice(tuple(range(2,min(len(labels),4)+1)));pool.add(tuple(sorted(rng.sample(labels,k))))
        if len(pool)>=limit:break
    return singles+tuple(sorted(pool))

def cases(h):
    for i in range(36):
        seed=26721913+i*733;w,q,laws=mixed(h,seed);rng=random.Random(seed+1);pred=rng.choice(sorted({l.head for l in laws}));qs=tuple(Query(a,pred) for a,t in w.entities.items() if t==w.schema[pred].domain);labels=tuple(sorted({f.source for f in w.facts}|{'absent-a','absent-b'}));scenarios=named(labels,rng,8+i%6);policy='observations_and_declared_law_sources' if i%5==0 else 'observations_only'
        if policy!='observations_only':laws=tuple(replace(l,sources=(rng.choice(labels),)) if j%3==0 else l for j,l in enumerate(laws))
        yield seed,'small',w,qs,laws,scenarios,policy
    for i,(r,n,reg) in enumerate(product((4,16,48),(4,16,48),('converge','disjoint','offset','dense','guarded'))):
        seed=26750117+i*619
        if seed%5==0:seed+=1
        rng=random.Random(seed+1);w,qs,laws=scaling(h,seed,r,reg) if reg in ('converge','disjoint','offset') else cluster(h,seed,r,'dense' if reg=='dense' else 'guarded','A' if i%2 else 'B');assert not any(l.fit_versions for l in laws if l.key in ('AtoB','BtoA'))
        labels=tuple(f'label{i}' for i in range(n));scenarios=named(labels,rng,n*2);rows=[]
        for j,f in enumerate(w.facts):
            rows.append(replace(f,source=rng.choice(labels)))
            # Some actual equivalent slot rows have two source labels: pair
            # exclusion can remove both even when each singleton survives.
            if j%3==0:rows.append(replace(f,key=f'back-{j}',source=rng.choice(labels)))
            if i%7==0 and j%5==0:rows.append(replace(f,key=f'third-{j}',source=rng.choice(labels)))
        w=h.Map(w.entities,w.roles,tuple(rows));policy='observations_only'
        yield seed,reg,w,qs,laws,scenarios,policy
    for i in range(16):
        rng=random.Random(26791131+i*503);n=8+i%7;labels=('A','B','C','D','E','F');extra=[]
        for r in range(3):
            for label in ('A','B') if i%2 else ('A','B','C'):extra.append((f'x{r}','edge','x3',label))
        for j in range(3,n-2):
            for label in ('D','E') if i%3 else ('D','E','F'):extra.append((f'x{j}','edge',f'x{j+1}',label))
        extra.extend(((f'x{n-2}','reach',f'x{n-1}','A'),(f'x{n-2}','reach',f'x{n-1}','B'),('x0','reach','x5','A'),('x0','reach','x5','B')))
        w,q,laws=fixture(h,n,(),direction='right',seed=False,extra=tuple(extra));qs=tuple(Query(f'x{j}','reach') for j in range(3));scenarios=tuple((a,) for a in labels if i%4 or a!='F')+tuple(sorted({('A','B'),('D','E'),('A','B','C'),('D','E','F'),('A','D'),('A','B','D','E')}));yield 26791131+i*503,'correlated',w,qs,laws,scenarios,'observations_only'
    for i in range(8):
        n=8+i*4;w,q,laws=fixture(h,n,[(j,j+1) for j in range(n-1) if j%5==0],direction='right',seed=False,extra=(('x0','reach','x1','only'),) if i%2 else ());qs=tuple(Query(f'x{j}','reach') for j in range(min(n,4+i)));labels=tuple(['only']+[f'absent{j}' for j in range(3+i*5)]);scenarios=named(labels,random.Random(26870131+i),len(labels));yield 26870131+i,'near_empty',w,qs,laws,scenarios,'observations_only'

def restricted(h,b):
    rows=[]
    for i in range(16):
        n=5+i%5;edge=[(j,j+1) for j in range(n-1)];w,q,laws=fixture(h,n,edge,direction='right',seed=True,extra=((f'x0','reach',f'x{n-1}','head'),))
        # Even cases have an independently observed alternate row on the
        # selected excluded edge; odd cases lose that path.
        label=f'e{i%min(n-1,5)}'
        if i%2==0:
            extras=tuple(h.Fact(f'alt{j}',S,f.subject,f.role,f.obj,'alternative') for j,f in enumerate(w.facts) if f.role=='edge' and f.source==label);w=w.revise(add=extras)
        qs=(q,);scenarios=(('head',),(label,),tuple(sorted(('head',label))));p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        a=certified_multi_root_joint_source_sensitivity(b,w,p,qs,laws,scenarios=scenarios,policy='observations_only',method='reverse',total_work_units=1000000,budget=FULL,source_budget=SB);assert a.complete,a.reason
        target=f'x{n-1}';expected=target in dict(sem(a.result)[0][2]);assert all(not l.sources for l in laws)
        x=recursive_source_cuts(b,w,p,q,laws,target=target,total_work_units=1000000,recursive_budget=FULL,cut_budget=CutBudget(max_cut_size=0),head_group='head',caller_exclusions=(label,),method='exhaustive',linear_mode='auto');assert x.complete,x.reason;assert (x.status!='no_eligible_conditional')==expected,(i,x.status,expected)
        rows.append({'i':i,'conditional':expected,'joint_all_endpoint_work':a.work,'old_single_target_support_diagnostic_work':x.work,'old_status':x.status})
    return rows

def negative(h,b):
    out=[]
    for i in range(12):
        w,q,laws=fixture(h,6,[(0,1),(1,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes')),extra=(('x2','reach','x5','actual'),));qs=(q,Query('x3','reach'));scenarios=(('actual',),('gsrc',),('contrary','gsrc'),('actual','gsrc'))
        if i%2==0:w=w.revise(add=(h.Fact(f'clash{i}',S,'x1','g','no','contrary'),));expected='conflict'
        else:
            laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws);w=w.revise(add=(h.Fact(f'external{i}',S,'x3','edge','x4','actual'),));expected='stale_law'
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);r={'i':i,'expected':expected}
        for m in METHODS:
            a=certified_multi_root_joint_source_sensitivity(b,w,p,qs,laws,scenarios=scenarios,policy='observations_only',method=m,total_work_units=1000000,budget=FULL,source_budget=SB);assert not a.complete and a.result is None and expected in a.reason;r[m]={'work':a.work,'reason':a.reason}
        out.append(r)
    return out

def run(h):
    b=bind_hkb_read(h.read);counts=Counter();rows=[];caps=(4096,16384,65536,262144,1000000);threshold={str(c):Counter() for c in caps}
    for i,(seed,reg,w,qs,laws,scenarios,policy) in enumerate(cases(h)):
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(h,w,qs,laws,scenarios,policy);counts['worlds']+=1;counts['root_scenarios']+=len(qs)*len(scenarios);total=sum(len(s) for o in expected for s in o);counts['expected_available']+=total
        row={'seed':seed,'reg':reg,'roots':len(qs),'scenarios':len(scenarios),'joint_scenarios':sum(len(z)>1 for z in scenarios),'policy':policy,'expected_available':total}
        for m in METHODS:
            a=certified_multi_root_joint_source_sensitivity(b,w,p,qs,laws,scenarios=scenarios,policy=policy,method=m,total_work_units=1000000,budget=FULL,source_budget=SB);assert a.work<=1000000
            row[m]={'complete':a.complete,'work':a.work,'base':a.base_work,'read':a.read_work,'verify':a.verification_work,'reason':a.reason}
            if a.complete:
                assert sem(a.result)==expected,(seed,m);check_summary(a.result,expected);counts['exact_root_scenarios']+=len(qs)*len(scenarios);counts['exact_available']+=total
                row[m]['groups']=len(a.result.groups);row[m]['scenario_witness_incidence']=sum(g.scenarios.bit_count() for g in a.result.groups)
                for cap in caps:
                    if a.work<=cap:threshold[str(cap)][m]+=1
                if m=='reverse':
                    row['joint_only_loss_indices']=sum(len(v.joint_only_loss_indices) for r in a.result.summaries for v in r.current_values);row['joint_only_loss_targets']=sum(bool(v.joint_only_loss_indices) for r in a.result.summaries for v in r.current_values);row['survives_every_target']=sum(v.survives_every_declared_scenario for r in a.result.summaries for v in r.current_values);row['baseline_targets']=sum(len(r.current_values) for r in a.result.summaries);row['joint_single_covered']=len(a.result.singleton_covered_joint_indices)
                    counts['joint_only_loss_indices']+=row['joint_only_loss_indices'];counts['joint_only_loss_targets']+=row['joint_only_loss_targets'];counts['survives_every_target']+=row['survives_every_target'];counts['baseline_targets']+=row['baseline_targets'];counts['joint_single_covered']+=row['joint_single_covered']
                    v=verify_multi_root_joint_source_sensitivity(b,w,p,qs,laws,a.result,scenarios=scenarios,policy=policy,total_work_units=1000000,budget=FULL,source_budget=SB);assert v.ok,v.reason;counts['external_verify']+=1
                    singles=tuple(z[0] for z in scenarios if len(z)==1)
                    if singles and i%3==0:
                        old=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=singles,policy=policy,method='reverse',total_work_units=1000000,budget=FULL,source_budget=SSB)
                        if old.complete:
                            idx=[j for j,z in enumerate(scenarios) if len(z)==1];assert singleton_sem(old.result)==tuple(tuple(o[j] for j in idx) for o in expected);counts['old_singleton_overlap_checks']+=len(qs)*len(singles)
                    for qi in sorted({0,len(qs)//2,len(qs)-1}):
                        for j in sorted({0,len(scenarios)//2,len(scenarios)-1}):
                            if expected[qi][j]:
                                target,status=expected[qi][j][-1];z=selected_joint_source_witness(a.result,qs[qi],target,scenarios[j],total_work_units=1000000,source_budget=SB);assert z.complete,z.reason;assert (z.steps[0].production is None)==(status=='observed');counts['selected_ordered_witness']+=1
                    if i%6==0:
                        z=certified_multi_root_joint_source_sensitivity(b,w,p,qs,laws,scenarios=scenarios,policy=policy,method=m,total_work_units=a.work-1,budget=FULL,source_budget=SB);assert not z.complete and z.result is None and z.work<=a.work-1;counts['actual_cap_replay']+=1
            else:assert a.result is None
        rows.append(row)
    agg={}
    for reg in sorted({x['reg'] for x in rows}):
        rr=[r for r in rows if r['reg']==reg];q=[(r['reverse']['work'],min(r[m]['work'] for m in METHODS[1:] if r[m]['complete'])) for r in rr if r['reverse']['complete'] and any(r[m]['complete'] for m in METHODS[1:])]
        agg[reg]={'n':len(rr),'complete':{m:sum(r[m]['complete'] for r in rr) for m in METHODS},'paired':len(q),'wins':sum(a<b for a,b in q),'median':median(a/b for a,b in q) if q else None,'work':[sum(a for a,b in q),sum(b for a,b in q)]}
    return {'counts':counts,'agg':agg,'threshold':threshold,'restricted_old_source_cut':restricted(h,b),'negative':negative(h,b),'rows':rows}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('rows','negative')},indent=2))
