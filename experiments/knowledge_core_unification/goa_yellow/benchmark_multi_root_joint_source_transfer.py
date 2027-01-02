"""Independent shifted typed named pair/triple/quadruple scenarios transfer."""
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
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .test_multi_root_joint_source_sensitivity import oracle,sem,check_summary
from .benchmark_multi_root_joint_source_sensitivity import SB,SSB,METHODS,named
from .multi_root_joint_source_sensitivity import certified_multi_root_joint_source_sensitivity,verify_multi_root_joint_source_sensitivity,selected_joint_source_witness
from .multi_root_source_sensitivity import certified_multi_root_source_sensitivity
from .test_multi_root_source_sensitivity import sem as singleton_sem

def cases(h):
    for i in range(24):
        seed=26891313+i*733;w,q,laws=mixed(h,seed);rng=random.Random(seed+1);pred=rng.choice(sorted({l.head for l in laws}));qs=tuple(Query(a,pred) for a,t in w.entities.items() if t==w.schema[pred].domain);labels=tuple(sorted({f.source for f in w.facts}|{'absent-a','absent-b','absent-c'}));scenarios=named(labels,rng,10+i%6)
        if i%3==0:scenarios=tuple(z for z in scenarios if len(z)>1 or z[0]!=labels[-1])
        policy='observations_and_declared_law_sources' if i%4==0 else 'observations_only'
        if policy!='observations_only':laws=tuple(replace(l,sources=(rng.choice(labels),)) if j%3==0 else l for j,l in enumerate(laws))
        yield seed,'shifted_small',w,qs,laws,scenarios,policy
    for i,(r,n,reg) in enumerate(product((8,24,64),(6,20,40),('clusters','staggered','dense','guarded'))):
        seed=26937111+i*619
        if seed%5==0:seed+=1
        rng=random.Random(seed+4);w,qs,laws=cluster(h,seed,r,reg,'A' if i%2 else 'B');labels=tuple(f'candidate_{j}' for j in range(n));active=labels[:max(3,n//2)] if i%3==0 else labels;scenarios=named(labels,rng,n*2);rows=[]
        if i%5==0:scenarios=tuple(z for z in scenarios if len(z)>1 or z[0] not in labels[-2:])
        for j,f in enumerate(w.facts):
            rows.append(replace(f,source=rng.choice(active)))
            if i%3==1 or j%4==0:rows.append(replace(f,key=f'back-{j}',source='outside-label' if i%3==1 else rng.choice(active)))
            if i%4==0 and j%5==0:rows.append(replace(f,key=f'third-{j}',source=rng.choice(active)))
        aa=sorted(a for a,k in w.entities.items() if k=='A')
        for j,a in enumerate(aa):
            if j%3==0:rows.append(h.Fact(f'prefix-{j}',S,a,'j',rng.choice(aa),rng.choice(active)))
        w=h.Map(w.entities,w.roles+(h.Role('j','A','A',False),),tuple(rows));laws=(*laws,h.Law('Aalt-new',('j','e','k'),'h'),h.Law('Bterminal-new',('f','t'),'k'))
        assert not any(l.fit_versions for l in laws if l.key in ('AtoB','BtoA'))
        policy='observations_and_declared_law_sources' if i%6==0 else 'observations_only'
        if policy!='observations_only':laws=tuple(replace(l,sources=tuple(sorted(rng.sample(labels,2)))) if l.key in ('Aalt-new','BtoA') else l for l in laws)
        yield seed,reg,w,qs,laws,scenarios,policy
    for i in range(8):
        n=8+i*3;labels=('A','B','C','D','E','F','G','H');rows=[]
        for r in range(3):
            for label in ('A','B','C','D') if i%2 else ('A','B','C'):rows.append((f'x{r}','edge','x3',label))
        for j in range(3,n-2):
            for label in ('E','F','G','H') if i%3 else ('E','F','G'):rows.append((f'x{j}','edge',f'x{j+1}',label))
        rows.extend(((f'x{n-2}','reach',f'x{n-1}','A'),(f'x{n-2}','reach',f'x{n-1}','B'),('x0','reach','x5','A'),('x0','reach','x5','B')))
        w,q,laws=fixture(h,n,(),direction='right',seed=False,extra=tuple(rows));qs=tuple(Query(f'x{j}','reach') for j in range(3));scenarios=tuple((a,) for a in labels if i%3 or a!='H')+tuple(sorted({('A','B'),('A','B','C'),('A','B','C','D'),('E','F','G'),('E','F','G','H'),('A','E'),('A','B','E','F')}));yield 26981311+i,'four_label',w,qs,laws,scenarios,'observations_only'
    for i in range(6):
        n=8+i*5;w,q,laws=fixture(h,n,[(j,j+1) for j in range(n-1) if j%3==0],direction='right',seed=False,extra=(('x0','reach','x1','only'),) if i%2 else ());qs=tuple(Query(f'x{j}','reach') for j in range(n));labels=tuple(['only']+[f'absent{j}' for j in range(8+i*7)]);scenarios=named(labels,random.Random(27012711+i),len(labels));yield 27012711+i,'near_empty_many',w,qs,laws,scenarios,'observations_only'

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
                    if i%5==0:
                        z=certified_multi_root_joint_source_sensitivity(b,w,p,qs,laws,scenarios=scenarios,policy=policy,method=m,total_work_units=a.work-1,budget=FULL,source_budget=SB);assert not z.complete and z.result is None and z.work<=a.work-1;counts['actual_cap_replay']+=1
            else:assert a.result is None
        rows.append(row)
    agg={}
    for reg in sorted({x['reg'] for x in rows}):
        rr=[r for r in rows if r['reg']==reg];q=[(r['reverse']['work'],min(r[m]['work'] for m in METHODS[1:] if r[m]['complete'])) for r in rr if r['reverse']['complete'] and any(r[m]['complete'] for m in METHODS[1:])]
        agg[reg]={'n':len(rr),'complete':{m:sum(r[m]['complete'] for r in rr) for m in METHODS},'paired':len(q),'wins':sum(a<b for a,b in q),'median':median(a/b for a,b in q) if q else None,'work':[sum(a for a,b in q),sum(b for a,b in q)]}
    return {'counts':counts,'agg':agg,'threshold':threshold,'rows':rows}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
