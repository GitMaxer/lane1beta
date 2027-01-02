"""Independent shifted typed roots/source labels, redundant and absent scenarios."""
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
from .test_multi_root_source_sensitivity import oracle,sem
from .benchmark_multi_root_source_sensitivity import SB,METHODS
from .multi_root_source_sensitivity import certified_multi_root_source_sensitivity,verify_multi_root_source_sensitivity,selected_source_witness

def cases(h):
    for i in range(24):
        seed=26401713+i*733;w,q,laws=mixed(h,seed);rng=random.Random(seed+1);pred=rng.choice(sorted({l.head for l in laws}));qs=tuple(Query(a,pred) for a,t in w.entities.items() if t==w.schema[pred].domain);labels=tuple(sorted({f.source for f in w.facts}|{'absent-a','absent-b'}));policy='observations_and_declared_law_sources' if i%4==0 else 'observations_only'
        if policy!='observations_only':laws=tuple(replace(l,sources=(rng.choice(labels),)) if j%3==0 else l for j,l in enumerate(laws))
        yield seed,'shifted_small',w,qs,laws,labels,policy
    for i,(r,n,reg) in enumerate(product((8,24,64),(6,24,64),('clusters','staggered','dense','guarded'))):
        seed=26458411+i*509
        if seed%5==0:seed+=1
        rng=random.Random(seed+3);w,qs,laws=cluster(h,seed,r,reg,'A' if i%2 else 'B');labels=tuple(f'candidate_{j}' for j in range(n));active=labels[:max(2,n//2)] if i%3==0 else labels;rows=[]
        for j,f in enumerate(w.facts):
            rows.append(replace(f,source=rng.choice(active)))
            if i%3==1 or j%5==0:rows.append(replace(f,key=f'overlap-{j}',source='outside-label' if i%3==1 else rng.choice(active)))
        # Novel actual typed competing prefix relation and terminal law.
        aa=sorted(a for a,k in w.entities.items() if k=='A')
        for j,a in enumerate(aa):
            if j%3==0:rows.append(h.Fact(f'prefix-{j}',S,a,'j',rng.choice(aa),rng.choice(active)))
        w=h.Map(w.entities,w.roles+(h.Role('j','A','A',False),),tuple(rows));laws=(*laws,h.Law('Aalt-new',('j','e','k'),'h'),h.Law('Bterminal-new',('f','t'),'k'))
        assert not any(l.fit_versions for l in laws if l.key in ('AtoB','BtoA'))
        policy='observations_and_declared_law_sources' if i%5==0 else 'observations_only'
        if policy!='observations_only':laws=tuple(replace(l,sources=(rng.choice(labels),)) if l.key in ('Aalt-new','BtoA') else l for l in laws)
        yield seed,reg,w,qs,laws,labels,policy
    for i in range(6):
        n=8+i*5;w,q,laws=fixture(h,n,[(j,j+1) for j in range(n-1) if j%3==0],direction='right',seed=False,extra=(('x0','reach','x1','only'),) if i%2 else ());qs=tuple(Query(f'x{j}','reach') for j in range(n));labels=tuple(['only']+[f'absent{j}' for j in range(16+i*9)]);yield 26497411+i,'near_empty_many',w,qs,laws,labels,'observations_only'

def run(h):
    b=bind_hkb_read(h.read);counts=Counter();rows=[];caps=(4096,16384,65536,262144,1000000);threshold={str(c):Counter() for c in caps}
    for i,(seed,reg,w,qs,laws,labels,policy) in enumerate(cases(h)):
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(h,w,qs,laws,labels,policy);counts['worlds']+=1;counts['root_scenarios']+=len(qs)*len(labels);total=sum(len(s) for o in expected for s in o);counts['expected_available']+=total
        row={'seed':seed,'reg':reg,'roots':len(qs),'labels':len(labels),'policy':policy,'expected_available':total}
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
                    if i%5==0:
                        z=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy=policy,method=m,total_work_units=a.work-1,budget=FULL,source_budget=SB);assert not z.complete and z.result is None and z.work<=a.work-1;counts['actual_cap_replay']+=1
            else:assert a.result is None
        rows.append(row)
    agg={}
    for reg in sorted({x['reg'] for x in rows}):
        rr=[r for r in rows if r['reg']==reg];q=[(r['reverse']['work'],min(r[m]['work'] for m in METHODS[1:] if r[m]['complete'])) for r in rr if r['reverse']['complete'] and any(r[m]['complete'] for m in METHODS[1:])]
        agg[reg]={'n':len(rr),'complete':{m:sum(r[m]['complete'] for r in rr) for m in METHODS},'paired':len(q),'wins':sum(a<b for a,b in q),'median':median(a/b for a,b in q) if q else None,'work':[sum(a for a,b in q),sum(b for a,b in q)]}
    return {'counts':counts,'agg':agg,'threshold':threshold,'rows':rows}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
