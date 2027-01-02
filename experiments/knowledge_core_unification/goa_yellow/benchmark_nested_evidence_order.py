"""Fresh actual HKB evidence ordering under identical pooled caps."""
import argparse,json,random
from statistics import median
from pathlib import Path
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .benchmark_nested_evidence_factored import fixture
from .benchmark_nested_evidence_obligations import args_for
from .nested_evidence_schedule import EvidenceTarget
from .nested_evidence_order import order_nested_evidence
from .test_nested_evidence_order import oracle,verify_prefixes
from .proofs import Query

def varied(c,seed,n):
    rng=random.Random(seed);entities={'a':'N','b':'N'};roles=[c.Role('h','N','N',False)];facts=[];paths=[]
    for i in range(n):
        v=f'v{i}';entities[v]='N';facts.append(c.Fact(f'head{i}','scope','a','h',v,f'head{i}'))
        length=rng.randint(1,3);path=[];prev='a'
        for j in range(length):
            role=f'r{i}_{j}';nxt=v if j==length-1 else f'x{i}_{j}';entities[nxt]='N'
            roles.append(c.Role(role,'N','N',True));path.append(role)
            facts.append(c.Fact(f'body{i}_{j}','scope',prev,role,nxt,f'blocked{i}'));prev=nxt
        paths.append(tuple(path))
    facts.append(c.Fact('training','fit','a',paths[0][0],'b','fit-data'))
    w=c.Map(entities,tuple(roles),tuple(facts));pins=(('fit',w.scope_versions['fit']),)
    laws=tuple(c.Law(f'law{i}',p,'h',sources=(f'blocked{i}',),fit_versions=pins) for i,p in enumerate(paths))
    targets=tuple(EvidenceTarget(f'v{i}','existing_head_group',f'head{i}',rng.randint(1,12)) for i in range(n))
    return w,laws,Query('a','h'),targets

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);p.add_argument('--seeds',type=int,default=5);a=p.parse_args()
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    methods=('exact','marginal','package','critical');caps=(4096,8192,16384,32768,65536,262144,10000000)
    kinds=('prefix_or','strict_prefix','shared_heads','common_only','connected_no_common','revalidation','varied')
    rows=[];checks=prefixes=stale=missed=0
    for i,kind in enumerate(kinds):
        for j in range(a.seeds):
            seed=902900+i*100+j;n=(3,4,5)[j%3];pair=kind=='strict_prefix';include=kind=='revalidation' and j%2==1
            if kind=='varied':w,l,q,targets=varied(c,seed,n)
            else:
                w,l,q=fixture(c,seed,kind,n,kind!='revalidation')
                targets=None if kind=='shared_heads' else tuple(EvidenceTarget(f'v{k}','existing_head_group',f'head{k}',1+((k*7+seed)%11)) for k in range(n))
            kw,common=args_for(binding,w,l)
            for obs in (4,6,8):
                r=order_nested_evidence(w,q,total_work_units=10000000,observation_budget=obs,order_method='exact',
                      targets=targets,pairwise_distinct_leaves=pair,include_revalidation=include,**kw)
                assert r.final_current_pin_verified,r.reason
                truth=oracle(r.schedule);assert r.prefix_area==truth;checks+=1
                if obs==6:
                    x,y=verify_prefixes(c,binding,w,l,q,r,seed,pair);prefixes+=x;stale+=y
                for cap in caps:
                    for m in methods:
                        if cap<common:continue
                        r2=order_nested_evidence(w,q,total_work_units=cap-common,observation_budget=obs,order_method=m,
                            targets=targets,pairwise_distinct_leaves=pair,include_revalidation=include,
                            stop_utility=1,availability_scenario=(True,False,True),**kw)
                        assert r2.work_units+common<=cap and not r2.hkb_support_qualified and not r2.execution_permitted and not r2.write_permitted
                        if r2.final_current_pin_verified:
                            assert r2.schedule.selected==r.schedule.selected and r2.prefix_area<=truth
                            assert r2.terminal_utility==r.terminal_utility
                            if m=='exact':assert r2.prefix_area==truth
                            if len(r2.steps)>1:
                                assert r2.scenario_available_prefix==1 and r2.scenario_requires_replan;missed+=1
                        rows.append(dict(kind=kind,cap=cap,method=m,complete=int(r2.final_current_pin_verified),area=r2.prefix_area,
                                    work=r2.work_units+common,order_work=r2.order_work,terminal=r2.terminal_utility,
                                    states=r2.states,atoms=len(r2.steps),truth=truth))
    summaries=[]
    for kind in (*kinds,'ALL'):
        for cap in caps:
            for m in methods:
                sub=[r for r in rows if r['cap']==cap and r['method']==m and (kind=='ALL' or r['kind']==kind)]
                valid=[r for r in sub if r['complete']]
                if sub:summaries.append(dict(kind=kind,cap=cap,method=m,attempts=len(sub),complete=len(valid),area=sum(r['area'] for r in sub),optimal_area=sum(r['truth'] for r in valid),terminal=sum(r['terminal'] for r in sub),suboptimal=sum(r['area']<r['truth'] for r in valid),median_work=median(r['work'] for r in sub),median_order_work=median(r['order_work'] for r in valid) if valid else None,median_states=median(r['states'] for r in valid) if valid else None))
    result=dict(hkb_core_sha256=PINNED_CORE_SHA256,maps=len(kinds)*a.seeds,independent_exhaustive_sequence_oracles=checks,
        equal_total_trials=len(rows),actual_stable_external_prefixes=prefixes,actual_stale_prefixes_refused=stale,
        hypothetical_missed_observation_prefix_checks=missed,wrong_definitive=0,summary=summaries)
    Path(a.json).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='summary'},indent=2))
    print(json.dumps([r for r in summaries if r['kind']=='ALL'],indent=2))
if __name__=='__main__':main()
