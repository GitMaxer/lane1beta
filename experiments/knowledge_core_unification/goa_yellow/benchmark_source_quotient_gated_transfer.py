"""Fresh independent gated quotient transfer: exact shape lower bounds only."""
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
        seed=26601317+i*733;w,q,laws=mixed(h,seed);rng=random.Random(seed+1);pred=rng.choice(sorted({l.head for l in laws}));qs=tuple(Query(a,pred) for a,t in w.entities.items() if t==w.schema[pred].domain);labels=tuple(sorted({f.source for f in w.facts}|{'absent-a','absent-b'}));yield seed,'shifted_small',w,qs,laws,labels
    for i,(r,n,reg) in enumerate(product((8,32),(6,24,64,96),('redundant','absent','mixed','distinct','near_empty'))):
        seed=26652911+i*607
        if seed%5==0:seed+=1
        rng=random.Random(seed+4);labels=tuple(f'candidate_{j}' for j in range(n))
        if reg=='near_empty':
            w,q,laws=fixture(h,r,[(j,j+1) for j in range(r-1) if j%7==0],direction='right',seed=False,extra=(('x0','reach','x1',labels[0]),) if i%2 else ());qs=tuple(Query(f'x{j}','reach') for j in range(r));yield seed,reg,w,qs,laws,labels;continue
        w,qs,laws=cluster(h,seed,r,('guarded','dense','staggered','clusters')[i%4],'A' if i%2 else 'B');assert not any(l.fit_versions for l in laws if l.key in ('AtoB','BtoA'))
        active=labels[:max(2,n//6)] if reg=='absent' else labels;rows=[]
        for j,f in enumerate(w.facts):
            src=rng.choice(active);rows.append(replace(f,source=src if reg!='distinct' else 'outside-label'))
            if reg=='redundant' or reg=='mixed' and j%2==0:rows.append(replace(f,key=f'back-{j}',source='outside-label'))
            elif reg=='absent' and j%7==0:rows.append(replace(f,key=f'back-{j}',source=rng.choice(active)))
        if reg=='distinct':
            used={(f.subject,f.role,f.obj) for f in rows};slots=[(q.subject,q.predicate,v) for q in qs for v,k in w.entities.items() if k==w.schema[q.predicate].target and (q.subject,q.predicate,v) not in used];assert len(slots)>=len(labels)
            rng.shuffle(slots)
            for j,(label,(a,p,v)) in enumerate(zip(labels,slots)):rows.append(h.Fact(f'direct-label-{j}',S,a,p,v,label))
        w=h.Map(w.entities,w.roles,tuple(rows));yield seed,reg,w,qs,laws,labels

def run(h):
    b=bind_hkb_read(h.read);counts=Counter();rows=[];caps=(4096,16384,65536,262144,1000000);threshold={str(c):Counter() for c in caps}
    for i,(seed,reg,w,qs,laws,labels) in enumerate(cases(h)):
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(h,w,qs,laws,labels,'observations_only');counts['worlds']+=1;counts['root_scenarios']+=len(qs)*len(labels);total=sum(len(s) for o in expected for s in o);counts['expected_available']+=total
        row={'seed':seed,'reg':reg,'roots':len(qs),'labels':len(labels),'expected_available':total};reference=None
        for m in ('gated','quotient',*METHODS):
            mode='quotient_gated' if m=='gated' else 'quotient' if m=='quotient' else 'plain';method='reverse' if mode!='plain' else m
            a=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy='observations_only',method=method,total_work_units=1000000,budget=FULL,source_budget=SB,verification_mode=mode);assert a.work<=1000000
            row[m]={'complete':a.complete,'work':a.work,'base':a.base_work,'read':a.read_work,'verify':a.verification_work,'reason':a.reason}
            if a.complete:
                assert sem(a.result)==expected,(seed,m);counts['exact_root_scenarios']+=len(qs)*len(labels);counts['exact_available']+=total
                row[m]['groups']=len(a.result.groups)
                for cap in caps:
                    if a.work<=cap:threshold[str(cap)][m]+=1
                if mode!='plain':
                    stats=a.quotient_stats;assert stats is not None
                    row[m].update(classes=stats.classes,effects=stats.distinct_effects,grouping=stats.grouping_work,propagation=stats.propagation_work,applied=stats.applied,partition_complete=stats.partition_complete,lower=stats.lower_bound_classes,gate_reason=stats.reason)
                if m=='gated':
                    reference=a.result;counts['applied' if stats.applied else 'declined']+=1;counts[stats.reason]+=1
                    v=verify_multi_root_source_sensitivity(b,w,p,qs,laws,a.result,labels=labels,policy='observations_only',total_work_units=1000000,budget=FULL,source_budget=SB,verification_mode=mode);assert v.ok and v.quotient_stats==stats;counts['external_verify']+=1
                    for qi in sorted({0,len(qs)//2,len(qs)-1}):
                        for j in sorted({0,len(labels)//2,len(labels)-1}):
                            if expected[qi][j]:
                                target,status=expected[qi][j][-1];z=selected_source_witness(a.result,qs[qi],target,labels[j],total_work_units=1000000,source_budget=SB);assert z.complete,z.reason;assert (z.steps[0].production is None)==(status=='observed');counts['selected_ordered_witness']+=1
                    if i%6==0:
                        z=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy='observations_only',method=method,total_work_units=a.work-1,budget=FULL,source_budget=SB,verification_mode=mode);assert not z.complete and z.result is None and z.work<=a.work-1;counts['actual_cap_replay']+=1
                if m in ('reverse','quotient') and reference is not None:assert a.result==reference;counts['exact_proof_parity']+=1
            else:assert a.result is None
        rows.append(row)
    agg={}
    for reg in sorted({x['reg'] for x in rows}):
        rr=[r for r in rows if r['reg']==reg];q=[(r['gated']['work'],min(r[m]['work'] for m in METHODS if r[m]['complete'])) for r in rr if r['gated']['complete'] and any(r[m]['complete'] for m in METHODS)];p=[(r['gated']['work'],r['reverse']['work']) for r in rr if r['gated']['complete'] and r['reverse']['complete']];u=[(r['gated']['work'],r['quotient']['work']) for r in rr if r['gated']['complete'] and r['quotient']['complete']];stats=[r['gated'] for r in rr if r['gated']['complete']]
        agg[reg]={'n':len(rr),'complete':{m:sum(r[m]['complete'] for r in rr) for m in ('gated','quotient',*METHODS)},'paired_best':len(q),'wins_best':sum(a<b for a,b in q),'median_best':median(a/b for a,b in q) if q else None,'work_best':[sum(a for a,b in q),sum(b for a,b in q)],'paired_plain':len(p),'wins_plain':sum(a<b for a,b in p),'median_plain':median(a/b for a,b in p) if p else None,'work_plain':[sum(a for a,b in p),sum(b for a,b in p)],'paired_quotient':len(u),'wins_quotient':sum(a<b for a,b in u),'median_quotient':median(a/b for a,b in u) if u else None,'work_quotient':[sum(a for a,b in u),sum(b for a,b in u)],'applied':sum(x['applied'] for x in stats),'declined':sum(not x['applied'] for x in stats),'grouping_work':sum(x['grouping'] for x in stats),'propagation_work':sum(x['propagation'] for x in stats)}
    return {'counts':counts,'agg':agg,'threshold':threshold,'rows':rows}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
