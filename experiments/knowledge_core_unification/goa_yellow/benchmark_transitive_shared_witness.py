"""Fresh actual current shared target witnesses vs direct intern/merge/repeat."""
import argparse,json,random
from itertools import product
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_transitive_copy_scc import finite_oracle,fresh,scaling
from .benchmark_transitive_copy_scc_transfer import star
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .transitive_copy_scc import certified_transitive_scc_read,expand_transitive_witness,verify_expanded_transitive_witness
from .transitive_shared_witness import expand_shared_transitive_witness,verify_shared_transitive_witness


def run(c):
    b=bind_hkb_read(c.read);cases=[];rows=[];tot=Counter();caps=(4096,16384,65536,262144,1000000);coverage={str(cap):default for cap,default in ((k,{}) for k in caps)}
    for i in range(96):
        seed=15177011+i*373;w,q,laws,_=fresh(c,seed);cases.append((seed,'small',len(w.entities),w,q,laws))
    for i,(n,r,reg) in enumerate(product((18,36,72,144),(3,6),('chain','branch','cycle','dense','guarded','typed'))):
        seed=16117141+i*313;w,q,laws,_=scaling(c,n,r,reg,seed)
        if i%2==0:laws=star(c,w,laws,r,seed+7);q=Query('x0',f'h{r-1}')
        cases.append((seed,reg,n,w,q,laws))
    for i,(seed,reg,n,w,q,laws) in enumerate(cases):
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=finite_oracle(w,q,laws);c0=certified_transitive_scc_read(b,w,pin,q,laws,total_work_units=1000000,budget=FULL)
        assert c0.complete and (c0.status,{v.object:v.status for v in c0.result.values})==expected
        all_targets=tuple(v.object for v in c0.result.values);tot['current_worlds']+=1
        if not all_targets:tot['unknown_no_witness_request']+=1;continue
        generic={}
        for method in ('delta','dirty_scan','scan'):
            z=certified_recursive_read(b,w,pin,q,laws,total_work_units=1000000,budget=FULL,method=method)
            if z.complete:assert (z.status,{v:z.result.nodes[j].kind for v,j in z.result.values})==expected
            generic[method]={'complete':z.complete,'work':z.work,'nodes':len(z.result.nodes) if z.complete else 0,'reason':z.reason}
        # Explicit requested target sets from actual already-qualified current
        # endpoint list, not future truth selection. All, one fixed endpoint,
        # and a fixed spread subset (when distinct >=2).
        subsets=[('all',all_targets),('one',(all_targets[-1],))]
        if len(all_targets)>=3:subsets.append(('spread3',(all_targets[0],all_targets[len(all_targets)//2],all_targets[-1])))
        for kind,targets in subsets:
            row={'seed':seed,'regime':reg,'n':n,'request':kind,'targets':len(targets),'base_work':c0.work,'generic':generic}
            def shared(method,cap):
                if c0.work>cap:return {'complete':False,'work':0,'reason':'base_exceeds_cap'}
                x=expand_shared_transitive_witness(c0.result,targets,total_work_units=cap-c0.work,budget=FULL,method=method)
                work=c0.work+x.work
                if not x.complete:
                    assert not x.nodes and not x.roots
                    return {'complete':False,'work':work,'reason':x.reason}
                v=verify_shared_transitive_witness(b,w,laws,c0.result,x,pin=pin,query=q,targets=targets,budget=replace(FULL,max_work_units=min(FULL.max_work_units,cap-work)));work+=v.work
                if v.ok:
                    assert tuple(t for t,_ in x.roots)==targets and all(x.nodes[j].claim.object==t and (x.nodes[j].kind=='observed')==(expected[1][t]=='observed') for t,j in x.roots)
                    return {'complete':True,'work':work,'expand':x.work,'verify':v.work,'nodes':len(x.nodes),'segments':x.segment_entries,'intern_hits':x.intern_hits,'rank':max(x.nodes[j].rank for _,j in x.roots)}
                return {'complete':False,'work':work,'reason':v.reason}
            def repeated(cap):
                work=c0.work;aw=vw=nodes=rank=0
                if work>cap:return {'complete':False,'work':0,'reason':'base_exceeds_cap'}
                for t in targets:
                    x=expand_transitive_witness(c0.result,t,total_work_units=cap-work,budget=FULL);work+=x.work;aw+=x.work
                    if not x.complete:return {'complete':False,'work':work,'reason':x.reason}
                    v=verify_expanded_transitive_witness(b,w,laws,c0.result,x,pin=pin,query=q,budget=replace(FULL,max_work_units=min(FULL.max_work_units,cap-work)));work+=v.work;vw+=v.work
                    if not v.ok:return {'complete':False,'work':work,'reason':v.reason}
                    nodes+=len(x.nodes);rank=max(rank,x.nodes[-1].rank)
                return {'complete':True,'work':work,'expand':aw,'verify':vw,'nodes':nodes,'rank':rank}
            for method in ('dyadic','interned_balanced','merge_balanced'):
                z=shared(method,caps[-1]);row[method]=z
                if z['complete']:tot['current_shared_DAG_verifications']+=1;tot['shared_target_root_checks']+=len(targets)
            row['repeat']=repeated(caps[-1]);tot['repeated_target_verifications']+=len(targets) if row['repeat']['complete'] else 0
            assert row['dyadic']['complete'],(seed,reg,kind,row['dyadic'])
            # Strong direct intern baseline can retain different association,
            # rank and node shape, but exact current target evidence same.
            for cap in caps:
                counts=coverage[str(cap)].setdefault(kind,Counter())
                for m in ('dyadic','interned_balanced','merge_balanced','repeat'):
                    if row[m]['complete'] and row[m]['work']<=cap:counts[m]+=1
                if any(z['complete'] and z['work']<=cap for z in generic.values()):counts['strong_generic']+=1
            if i%12==0 and kind=='all':
                for cap in caps[:-1]:
                    for m in ('dyadic','interned_balanced'):
                        z=shared(m,cap);assert z['complete']==(row[m]['complete'] and row[m]['work']<=cap) and z['work']<=cap;tot['actual_cap_replays']+=1
            rows.append(row);tot['explicit_target_requests']+=1
    ratios={}
    for kind in ('all','one','spread3'):
        ratios[kind]={}
        for reg in ('small','scale'):
            rr=[z for z in rows if z['request']==kind and (z['regime']=='small')==(reg=='small')];sub={}
            for m in ('interned_balanced','merge_balanced','repeat','strong_generic'):
                pp=[]
                for z in rr:
                    if not z['dyadic']['complete']:continue
                    if m=='strong_generic':
                        gs=[x['work'] for x in z['generic'].values() if x['complete']]
                        if not gs:continue
                        v=min(gs)
                    else:
                        if not z[m]['complete']:continue
                        v=z[m]['work']
                    pp.append((z['dyadic']['work'],v))
                sub[m]={'paired':len(pp),'wins':sum(a<b for a,b in pp),'median_ratio':median(a/b for a,b in pp) if pp else None,'work':sum(a for a,b in pp),'control_work':sum(b for a,b in pp)}
            ratios[kind][reg]={'n':len(rr),**sub}
    return {'summary':dict(tot),'rows':rows,'ratios':ratios,'measured_work_cap_coverage':{k:{j:dict(v) for j,v in x.items()} for k,x in coverage.items()},'scope':'fresh actual source-pinned HKB, same current compact certificate plus exact explicit ordered root witness objective; entire generic DAG control, no source/promotion/native, all method read/expansion/independent replay costs included'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
