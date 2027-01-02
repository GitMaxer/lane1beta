"""Fresh actual HKB finite minimal incompatibility family benchmark."""
import argparse,json,random
from itertools import product
from pathlib import Path
from statistics import median
from collections import Counter
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .benchmark_hypothetical_typed_transfer import small as typed_small
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal
from .hypothetical_conflicts import minimal_hypothetical_conflicts,verify_hypothetical_conflicts
from .benchmark_hypothetical_conflict_oracle import strict_conflict,brute_minimal_conflicts
from .regular_recursive import certified_regular_read

def small(c,seed,count):
    rng=random.Random(seed);w,q,laws,target,ps=typed_small(c,seed,count-2)
    # Explicit paired hypothetical guard values at a real typed guard slot.
    guards=[r for r in w.roles if r.functional and r.target=='Flag']
    if guards:
        role=rng.choice(guards);subjects=[x for x,t in w.entities.items() if t==role.domain]
        a=rng.choice(subjects);vs=[x for x,t in w.entities.items() if t==role.target]
        if len(vs)>1:
            v,z=rng.sample(vs,2);ps+=(Proposal(f'pair.{seed}.0',a,role.name,v),Proposal(f'pair.{seed}.1',a,role.name,z))
    # Independently supplied actual observed target in selected cases;
    # conflict family still required, not target completion.
    if seed%5==0:w=w.revise(add=(c.Fact(f'actual-target-{seed}',S,q.subject,q.predicate,target,'actual-target-source'),))
    return w,q,laws,target,ps

def large(c,group,n):
    size=n+9;target=f'x{size-1}'
    if group=='dense_touched':
        w,q,laws=fixture(c,size,[(0,1)],direction='right',seed=False,guarded=True)
        a=n//2;ps=tuple(Proposal(f'{v}{i}','x0','g',v) for v,k in (('yes',a),('no',n-a)) for i in range(k))
        expected={frozenset((f'yes{i}',f'no{j}')) for i in range(a) for j in range(n-a)}
    elif group=='disjoint_touched':
        w,q,laws=fixture(c,size,[],direction='right',seed=False,guarded=True)
        ps=[];expected=set()
        for i in range(n//2):
            ps.extend((Proposal(f'yes{i}',f'x{i+2}','g','yes'),Proposal(f'no{i}',f'x{i+2}','g','no')));expected.add(frozenset((f'yes{i}',f'no{i}')))
        if n%2:ps.append(Proposal('unused','x0','edge','x1'))
        ps=tuple(ps)
    elif group=='path_conflict':
        steps=min(9,n-3);guards=[(i,'yes') for i in range(steps)]+[(steps,'yes'),(steps,'no')]
        w,q,laws=fixture(c,size,[],direction='right',seed=False,guarded=True,guards=guards)
        ps=[];choices=[]
        for i in range(steps):
            ids=[f'edge{i}a'];ps.append(Proposal(ids[0],f'x{i}','edge',f'x{i+1}'))
            if i<3 and len(ps)<n:ids.append(f'edge{i}b');ps.append(Proposal(ids[-1],f'x{i}','edge',f'x{i+1}'))
            choices.append(ids)
        while len(ps)<n:ps.append(Proposal(f'disconnected{len(ps)}',f'x{size-2}','jump',f'x{size-3}'))
        ps=tuple(ps);expected={frozenset(x) for x in product(*choices)}
    else:
        w,q,laws=fixture(c,size,[(0,1),(1,0)],direction='right',seed=False,guarded=True)
        ps=tuple(Proposal(f'p{i}',f'x{i+2}','reach',target) for i in range(n));expected=set()
    return w,q,laws,target,ps,expected

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];reveal=reachable=external=0;caps=(4096,16384,65536,262144,524288);wins={str(x):Counter() for x in caps}
    cases=[]
    for i in range(48):
        count=(6,8,10)[i%3];w,q,laws,t,ps=small(c,3710089+i*313,count)
        cases.append(('typed-small',i,w,q,laws,t,ps,brute_minimal_conflicts(w,q,laws,ps)))
    for group,n in product(('dense_touched','disjoint_touched','path_conflict','none'),(12,16,24,32,40,48)):
        w,q,laws,t,ps,e=large(c,group,n);cases.append((group,n,w,q,laws,t,ps,e))
    for i in range(6):
        w,q,laws=fixture(c,6,[(0,1),(1,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(0,'no')))
        ps=(Proposal('unrelated','x2','edge','x3'),)
        cases.append(('preexisting',i,w,q,laws,'x5',ps,{frozenset()}))
    for group,label,w,q,laws,t,ps,e in cases:
        pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        row=dict(group=group,label=label,proposals=len(ps),expected_conflicts=len(e))
        def attempt(mode,cap):
            if cap<fee:return None,cap
            a=minimal_hypothetical_conflicts(b,w,pin,q,laws,target=t,proposals=ps,total_work_units=cap-fee,budget=FULL,declared_universe=True,method=mode)
            used=a.work+fee;assert used<=cap
            if a.complete and {frozenset(z.proposal_ids) for z in a.incompatible}!=e:errors.append((group,label,mode,cap,'family'))
            if not a.complete and a.incompatible:errors.append((group,label,mode,cap,'partial'))
            return a,used
        for mode in ('symbolic','exhaustive','branch','projected','structural_branch'):
            a,used=attempt(mode,FULL.max_work_units)
            row[mode]=dict(complete=a.complete,work=used,reason=a.reason,conflicts=len(a.incompatible),checks=a.subset_checks,search_work=a.search_work,completeness_work=a.completeness_work,qualification_work=a.qualification_work)
            if a.complete:
                v=verify_hypothetical_conflicts(b,w,pin,q,laws,a,target=t,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL,method='exhaustive' if group in ('typed-small','preexisting') else 'projected')
                if not v.ok:errors.append((group,label,mode,'external_verify',v.reason))
                external+=int(v.ok)
                if mode=='projected':
                    for conflict in a.incompatible:
                        chosen=[p for p in ps if p.id in conflict.proposal_ids]
                        if not strict_conflict(w,q,laws,chosen) or any(strict_conflict(w,q,laws,[q2 for q2 in chosen if q2!=p]) for p in chosen):errors.append((group,label,'literal_minimal_conflict'))
                        if chosen:
                            new=w.revise(add=tuple(c.Fact('external-fact-'+p.id,S,p.subject,p.predicate,p.object,'fixture-external-source-'+p.id) for p in chosen))
                            ws=conflict.witness
                            if len({r.obj for r in new.lookup(S,ws.subject,ws.predicate)})<2:errors.append((group,label,'actual_local_conflict_reveal'))
                            reveal+=1
                            if ws.kind=='reachable_functional_guard':
                                np,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S)
                                rr=certified_regular_read(b,new,np,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
                                if rr.complete or rr.status!='refused':errors.append((group,label,'actual_reachable_conflict_reveal'))
                                reachable+=1
            for cap in caps:
                x,_=attempt(mode,cap);wins[str(cap)][mode]+=int(x is not None and x.complete)
        rows.append(row)
    summary={}
    for group in ('typed-small','dense_touched','disjoint_touched','path_conflict','none','preexisting'):
        same=[r for r in rows if r['group']==group];paired=[r for r in same if r['projected']['complete'] and any(r[m]['complete'] for m in ('symbolic','exhaustive','branch','structural_branch'))]
        best=lambda r:min(r[m]['work'] for m in ('symbolic','exhaustive','branch','structural_branch') if r[m]['complete'])
        summary[group]=dict(cases=len(same),conflicts=sum(r['expected_conflicts'] for r in same),paired=len(paired),projected_wins=sum(r['projected']['work']<best(r) for r in paired),median_ratio=median(r['projected']['work']/best(r) for r in paired) if paired else None,work={m:sum(r[m]['work'] for r in same) for m in ('symbolic','exhaustive','branch','projected','structural_branch')},complete={m:sum(r[m]['complete'] for r in same) for m in ('symbolic','exhaustive','branch','projected','structural_branch')})
    return dict(rows=rows,summary=summary,equal_caps=wins,actual_detached_local_conflict_reveals=reveal,actual_reachable_query_conflict_reveals=reachable,external_replays=external,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
