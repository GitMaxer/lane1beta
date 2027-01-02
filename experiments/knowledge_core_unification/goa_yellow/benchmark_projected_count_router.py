"""Fresh matched-cap exact shared projection count routing."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from dataclasses import replace,asdict
from collections import Counter
from benchmark_count_tier_routing import (load_core,bind_hkb_read,group_fixture,TOPO,raw_count,REGIMES,CAPS,rank,stats,compare)
from experiments.knowledge_core_unification.goa_yellow.projected_count_router import *
SPLITS={'fit':891001,'cal':892001,'gate':893001,'held':894001}
def build(h,b,part):
    rows=[];cost=Counter()
    for j in range(96):
        seed=SPLITS[part]+23*j;rng=random.Random(seed+809)
        k=rng.choice(tuple(TOPO));g=rng.choice(REGIMES if part!='held' else (*REGIMES,'duplicate_filtered','sparse','conflict','skew'));n=rng.choice((4,6,8) if part!='held' else (5,9,12))
        w,p,c,o=group_fixture(h,seed,n,k,g)
        unequal=rng.randrange(2 if part=='held' else 5)==0
        if unequal:
            vars=[]
            for v in p.variables:
                m=rng.randint(2,len(v.subjects));vals=tuple(sorted(rng.sample(v.subjects,m)))
                vars.append(replace(v,subjects=vals))
            p=replace(p,variables=tuple(vars))
        i=CutsetIntent(p,c,o);truth,slots,*_=raw_count(w,p,CutsetBudget().tree.pattern.max_patterns);res={}
        for cap in CAPS:
            z={m:read_projected_count(b,w,i,budget=cap,method=m) for m in FIXED+ADAPTIVE};cost['calls']+=len(z)
            for m,r in z.items():
                assert r.work_units<=cap and not (r.result.logical_proof or r.result.global_fact_completeness or r.result.execution_permitted or r.result.write_permitted)
                if r.result.count_independently_verified:
                    assert r.result.current_pin_verified and (r.result.pattern_count,r.result.slots)==(truth,slots)
                else:assert r.result.pattern_count is None and not(r.result.conditions or r.result.current_edges or r.result.selected or r.result.expanded_patterns)
                if m in ADAPTIVE and r.decision:
                    f=z[r.selected_method]
                    assert f.shared_front_work==r.shared_front_work
                    if f.result.count_independently_verified and r.result.count_independently_verified:
                        cost['accounting_checks']+=1
                        wasted=r.shared_preparation_work if (r.selected_method=='direct_stream' and m in ('auto_class','auto_bound')) or (r.selected_method=='condition_grouped' and m=='auto_support') else 0
                        assert r.work_units==f.work_units+r.selection_work+wasted,(m,k,g,r.work_units,f.work_units,r.selection_work,wasted)
                        assert r.result.pattern_count==f.result.pattern_count and r.result.slots==f.result.slots and r.result.current_edges==f.result.current_edges
                    if r.decision.direct_upper is not None:
                        d=z['direct_stream'];gr=z['condition_grouped']
                        if d.result.count_independently_verified:
                            assert d.work_units-d.shared_front_work-4<=r.decision.direct_upper;cost['upper_checks']+=1
                        if gr.result.count_independently_verified:
                            assert gr.work_units-gr.shared_front_work-4>=r.decision.grouped_floor;cost['floor_checks']+=1
            res[cap]={m:dict(ok=int(r.result.count_independently_verified),work=r.work_units,method=r.selected_method,decision=asdict(r.decision) if r.decision else None,selection_work=r.selection_work,prep=r.shared_preparation_work,front=r.shared_front_work,reason=r.result.reason) for m,r in z.items()}
        rows.append(dict(seed=seed,kind=k,regime=g,n=n,unequal=unequal,truth=truth,results=res))
        if j%24==23:print(part,j+1,flush=True)
    return rows,dict(cost)
def summarize(parts):
    out={};champ={}
    for cap in CAPS:
        fit=parts['fit']
        def values(rs,m):return [r['results'][cap][m] for r in rs]
        base=min(FIXED,key=lambda m:(rank(values(fit,m)),m));adaptive=min(ADAPTIVE,key=lambda m:(rank(values(fit,m)),m));champ[cap]=(base,adaptive)
        for part,rs in parts.items():
            z={m:values(rs,m) for m in FIXED+ADAPTIVE}
            z['portfolio']=[min((r['results'][cap][m] for m in FIXED+ADAPTIVE),key=lambda x:(-x['ok'],x['work'])) for r in rs]
            comp={m:compare(z[m],z[adaptive],rs) for m in FIXED}
            gated=all(not d['group_loss'] and (d['delta']>=3 or d['delta']==0 and d['work_ratio']<=.95) for d in comp.values()) and comp[base]['loss']==0
            out.setdefault(part,{})[cap]=dict(metrics={m:stats(v) for m,v in z.items()},paired={m:compare(z[base],v,rs) for m,v in z.items()},adaptive_comparisons=comp,gate=gated,selections={m:dict(Counter(r['method'] for r in v)) for m,v in z.items() if m in ADAPTIVE},reason_counts={m:dict(Counter(r['decision']['reason'] if r['decision'] else 'unavailable' for r in v)) for m,v in z.items() if m in ADAPTIVE})
    return dict(champion=champ,summary=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    h=load_core(a.hkb_core);b=bind_hkb_read(h.read);parts={};cost={}
    for part in SPLITS:parts[part],cost[part]=build(h,b,part)
    result=dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('PROJECTED_COUNT_ROUTER_PROTOCOL.md').read_bytes()).hexdigest(),parts=parts,research=cost,**summarize(parts),production_admitted=False)
    Path(a.output).write_text(json.dumps(result,sort_keys=True)+'\n');print(result['champion'],result['research'])
