"""Fresh actual current episodic attribute-order panel."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from dataclasses import replace,asdict
from collections import Counter
from benchmark_count_tier_routing import (load_core,bind_hkb_read,group_fixture,TOPO,raw_count,REGIMES,rank,stats,compare)
from experiments.knowledge_core_unification.goa_yellow.episodic_count import *
from experiments.knowledge_core_unification.goa_yellow.observed_cutset import read_cutset_count
from experiments.knowledge_core_unification.goa_yellow.observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
SPLITS={'fit':901001,'cal':902001,'gate':903001,'held':904001}
CAPS=(65536,262144,1048576)
ONESHOT=('condition_grouped','condition_bucket','condition_stream','direct_stream')
FIXED=(*MODES,'root_lookahead',*ONESHOT)
ONLINE=('online','online_normalized')
MIXTOPO={
 'fork':(((0,1),(0,2),(1,3),(2,4),(3,4)),(1,2,3,4)),
 'diamond':(((0,1),(0,3),(1,2),(2,3),(2,4),(3,4)),(1,2,3,4)),
 'branches':(((0,1),(0,3),(1,2),(3,4),(4,5)),(1,2,3,4,5))}
def mixed_fixture(h,seed,kind,shift):
    rng=random.Random(seed);topo,order=MIXTOPO[kind]
    nroot=rng.choice((12,16,20) if not shift else (16,20,24));sizes=[nroot]+[rng.randint(4 if not shift else 5,8 if not shift else 9) for _ in order]
    names=tuple(tuple(f's{j}-{k:02d}' for k in range(n)) for j,n in enumerate(sizes));types=tuple(f'T{j}' for j in range(len(sizes)))
    entities={x:types[j] for j,d in enumerate(names) for x in d};roles=[];atoms=[];facts=[]
    # Root classes order fixed in developer, alternate/reverse blocks in shifted.
    root_class=[(j//4+j%2)%3 if shift else j//max(1,nroot//3)%3 for j in range(nroot)]
    mode=rng.choice(('balanced','forward_skew','reverse_skew','filtered'))
    for j,(l,r) in enumerate(topo):
        role=f'r{j}';roles.append(h.Role(role,types[l],types[r],False));source='g0' if mode=='filtered' and j%2==1 else None
        atoms.append(PatternAtom(f'x{l}',role,f'x{r}',source))
        for x,a in enumerate(names[l]):
            if l==0:
                cls=root_class[x];half=max(2,len(names[r])//2)
                candidates=names[r][:half] if (cls+j)%3==0 else names[r][-half:] if (cls+j)%3==1 else names[r]
                dd=min(half,len(candidates));targets=rng.sample(candidates,dd)
            else:
                half=len(names[l])//2;dense=(x<half) if (j%2==0)^(mode=='reverse_skew') else x>=half
                if mode=='balanced':dense=(x+j)%3!=0
                degree=max(1,len(names[r])-(1 if shift else 2)) if dense else 1+(x+j)%2
                targets=rng.sample(names[r],min(len(names[r]),degree))
            for y in targets:
                group='g0' if rng.random()<(.65 if shift else .8) else 'g1'
                facts.append(h.Fact(f'f{j}_{x}_{y}','scope',a,role,y,group))
                if rng.random()<.05:facts.append(h.Fact(f'd{j}_{x}_{y}','scope',a,role,y,'duplicate-source'))
    rng.shuffle(facts);w=h.Map(entities,tuple(roles),tuple(facts));vs=tuple(PatternVariable(f'x{j}',types[j],names[j]) for j in range(len(names)))
    p=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms))
    return w,p,('x0',),tuple(f'x{j}' for j in order),mode,nroot
def build(h,b,part):
    rows=[];cost=Counter()
    for j in range(96):
        seed=SPLITS[part]+29*j;rng=random.Random(seed+809);shift=part=='held'
        if j<48:
            k=rng.choice(tuple(TOPO));g=rng.choice(REGIMES if not shift else (*REGIMES,'duplicate_filtered','sparse','conflict'))
            n=rng.choice((12,16) if not shift else (16,20));w,p,c,o=group_fixture(h,seed,n,k,g)
            p=replace(p,variables=tuple(v if v.name==c[0] else replace(v,subjects=tuple(sorted(rng.sample(v.subjects,rng.randint(5 if shift else 4,9 if shift else 8))))) for v in p.variables))
        else:
            k=rng.choice(tuple(MIXTOPO));w,p,c,o,g,n=mixed_fixture(h,seed,k,shift)
        i=CutsetIntent(p,c,o);truth,slots,*_=raw_count(w,p,CutsetBudget().tree.pattern.max_patterns);res={}
        for cap in CAPS:
            z={}
            for m in POLICIES:
                r=read_episodic_count(b,w,i,budget=cap,policy=m,partition_variable=c[0]);cost['episodic_calls']+=1
                assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                if r.count_independently_verified:
                    assert r.current_pin_verified and (r.count,r.slots)==(truth,slots)
                    assert r.verified_partitions==r.partition_universe==len(r.episodes)
                    assert r.work_units==r.shared_setup_work+r.final_work+sum(x.producer_work+x.verifier_work+x.policy_work for x in r.episodes)
                    cost['accounting_checks']+=1
                else:assert r.count is None and not(r.current_edges or r.slots)
                assert [e.ordinal for e in r.episodes]==list(range(len(r.episodes)))
                cost['verified_episodes']+=r.verified_partitions
                z[m]=dict(ok=int(r.count_independently_verified),work=r.work_units,method=m,episodes=[asdict(x) for x in r.episodes],setup=r.shared_setup_work,final=r.final_work,reason=r.reason)
            for m in ONESHOT:
                r=read_cutset_count(b,w,i,budget=cap,method=m);cost['oneshot_calls']+=1
                assert r.work_units<=cap and not(r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                if r.count_independently_verified:assert (r.pattern_count,r.slots)==(truth,slots)
                else:assert r.pattern_count is None and not(r.current_edges or r.slots)
                z[m]=dict(ok=int(r.count_independently_verified),work=r.work_units,method=m,reason=r.reason)
            res[cap]=z
        rows.append(dict(seed=seed,kind=k,regime=g,n=n,truth=truth,results=res))
        if j%24==23:print(part,j+1,flush=True)
    return rows,dict(cost)
def summarize(parts):
    out={};champ={}
    for cap in CAPS:
        fit=parts['fit']
        def values(rs,m):return [r['results'][cap][m] for r in rs]
        base=min(FIXED,key=lambda m:(rank(values(fit,m)),m));ep=min((*MODES,'root_lookahead'),key=lambda m:(rank(values(fit,m)),m));learn=min(ONLINE,key=lambda m:(rank(values(fit,m)),m));champ[cap]=(base,ep,learn)
        for part,rs in parts.items():
            z={m:values(rs,m) for m in FIXED+ONLINE}
            comp={m:compare(z[m],z[learn],rs) for m in FIXED}
            gated=all(not d['group_loss'] and (d['delta']>=3 or d['delta']==0 and d['work_ratio']<=.95) for d in comp.values()) and comp[base]['loss']==0
            diag={}
            if cap==CAPS[-1]:
                n=prior=oracle=0;ep_counts=0
                for r in rs:
                    modes=r['results'][cap]
                    if not all(modes[m]['ok'] for m in (*MODES,'online',ep)):continue
                    p=modes['online'];arms=[modes[m] for m in MODES]
                    n+=1;prior+=modes[ep]['work'];oracle+=p['setup']+p['final'];ep_counts+=len(p['episodes'])
                    for j in range(len(p['episodes'])):
                        xs=[a['episodes'][j] for a in arms]
                        assert len({x['verifier_work'] for x in xs})==1
                        oracle+=min(x['producer_work']+x['verifier_work']+x['policy_work'] for x in xs)+1
                diag=dict(jointly_complete=n,partitions=ep_counts,strong_fixed_partition_work=prior,conditional_paid_hindsight=oracle)
            out.setdefault(part,{})[cap]=dict(metrics={m:stats(v) for m,v in z.items()},paired=comp,gate=gated,online_vs_best_partition=compare(z[ep],z[learn],rs),hindsight=diag)
    return dict(champion=champ,summary=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    h=load_core(a.hkb_core);b=bind_hkb_read(h.read);parts={};cost={}
    for part in SPLITS:parts[part],cost[part]=build(h,b,part)
    result=dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('EPISODIC_COUNT_PROTOCOL.md').read_bytes()).hexdigest(),parts=parts,research=cost,**summarize(parts),production_admitted=False)
    Path(a.output).write_text(json.dumps(result,sort_keys=True)+'\n');print(result['champion'],result['research'])
