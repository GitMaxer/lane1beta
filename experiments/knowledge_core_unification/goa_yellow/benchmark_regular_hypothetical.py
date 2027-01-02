"""Fresh actual HKB finite hypothetical completion scaling qualification."""
import argparse,json,random
from itertools import product
from pathlib import Path
from statistics import median
from collections import Counter
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal,minimal_hypothetical_completion,verify_hypothetical_completion
from .benchmark_hypothetical_oracle import literal_oracle,exhaustive_oracle
from .regular_recursive import certified_regular_read

def small(c,seed,count):
    rng=random.Random(seed);n=rng.randrange(6,10);target=f'x{n-1}'
    edges={(0,1),(1,0)}
    edges.update((a,b) for a,b in product(range(n-1),repeat=2) if a!=b and rng.random()<.12)
    guarded=seed%2==0;guards=[(a,rng.choice(('yes','no'))) for a in range(n-1) if rng.random()<.35] if guarded else []
    extra=[(f'x{a}','reach',f'x{rng.randrange(n-1)}','existing') for a in range(n-1) if rng.random()<.15]
    w,q,laws=fixture(c,n,sorted(edges),direction='right',seed=False,guarded=guarded,guards=guards,extra=extra)
    laws+=(c.Law('jump-alt',('jump','reach'),'step',guard=('g','yes') if seed%3==0 else None),)
    ps=[]
    for i in range(count):
        r=rng.random()
        if r<.42:
            a=rng.randrange(n-1);p=rng.choice(('reach','step'))
            if a==0 and p=='reach':a=1
            v=target
        elif r<.76:a=rng.randrange(n-1);p=rng.choice(('edge','jump'));v=f'x{rng.randrange(n-1)}'
        else:a=rng.randrange(n-1);p='g';v=rng.choice(('yes','no'))
        ps.append(Proposal(f'p{i}',f'x{a}',p,v))
    return w,q,laws,target,tuple(ps)

def large(c,reg,count):
    # Independently specified support families (not selected from outputs).
    n=count+8;target=f'x{n-1}'
    if reg=='disjoint':
        k=count//2;w,q,laws=fixture(c,n,[],direction='right',seed=False)
        ps=[];expected=set()
        for i in range(k):
            a=f'x{i+1}';ids=(f'edge{i}',f'seed{i}')
            ps.extend((Proposal(ids[0],'x0','edge',a),Proposal(ids[1],a,'reach',target)));expected.add(frozenset(ids))
        while len(ps)<count:ps.append(Proposal('unused'+str(len(ps)),'x'+str(n-2),'jump','x'+str(n-3)))
    elif reg=='guarded':
        k=(count-2)//2;w,q,laws=fixture(c,n,[],direction='right',seed=False,guarded=True)
        ps=[Proposal('yes','x0','g','yes'),Proposal('no','x0','g','no')];expected=set()
        for i in range(k):
            a=f'x{i+1}';ids=(f'edge{i}',f'seed{i}')
            ps.extend((Proposal(ids[0],'x0','edge',a),Proposal(ids[1],a,'reach',target)));expected.add(frozenset(('yes',)+ids))
        while len(ps)<count:ps.append(Proposal('unused'+str(len(ps)),f'x{n-2}','jump',f'x{n-3}'))
    elif reg=='chain':
        # One necessary explicit proposal per missing path link, three
        # independent binary alternatives for identical logical links.
        steps=min(9,count-3);w,q,laws=fixture(c,n,[],direction='right',seed=False,extra=((f'x{steps}','reach',target,'actual-terminal'),))
        ps=[];choices=[]
        for i in range(steps):
            ids=[f'edge{i}a'];ps.append(Proposal(ids[0],f'x{i}','edge',f'x{i+1}'))
            if i<3 and len(ps)<count:
                ids.append(f'edge{i}b');ps.append(Proposal(ids[-1],f'x{i}','edge',f'x{i+1}'))
            choices.append(ids)
        while len(ps)<count:ps.append(Proposal('unused'+str(len(ps)),f'x{n-2}','jump',f'x{n-3}'))
        expected={frozenset(x) for x in product(*choices)}
    else:
        w,q,laws=fixture(c,n,[(0,1),(1,0)],direction='right',seed=False)
        ps=[Proposal(f'unreachable{i}',f'x{i+2}','reach',target) for i in range(count)]
        expected=set()
    assert len(ps)==count
    return w,q,laws,target,tuple(ps),expected

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];caps=(4096,16384,65536,262144,524288);wins={str(x):Counter() for x in caps}
    cases=[]
    for i in range(48):
        count=(6,8,10)[i%3];w,q,laws,target,ps=small(c,2570087+i*131,count)
        expect=exhaustive_oracle(w,q,laws,target,ps);cases.append(('small',str(i),w,q,laws,target,ps,expect))
    for reg,count in product(('disjoint','guarded','chain','none'),(12,16,20,24,32,40)):
        w,q,laws,target,ps,expect=large(c,reg,count);cases.append((reg,str(count),w,q,laws,target,ps,expect))
    reveal_checks=0;external_replays=0
    for group,label,w,q,laws,target,ps,expect in cases:
        pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        row=dict(group=group,label=label,proposals=len(ps),expected_plans=len(expect),fit_pinned=False)
        def attempt(mode,cap):
            if cap<fee:return None,cap
            a=minimal_hypothetical_completion(b,w,pin,q,laws,target=target,proposals=ps,total_work_units=cap-fee,budget=FULL,declared_universe=True,method=mode)
            used=a.work+fee;assert used<=cap
            if a.complete and {frozenset(p.proposal_ids) for p in a.plans}!=expect:errors.append((group,label,mode,cap,'minimal_family'))
            if not a.complete and a.plans:errors.append((group,label,mode,cap,'partial_exposed'))
            return a,used
        for mode in ('symbolic','exhaustive','branch'):
            a,used=attempt(mode,FULL.max_work_units)
            row[mode]=dict(complete=a.complete,work=used,reason=a.reason,plans=len(a.plans),checks=a.subset_checks,conflicting_masks=len(a.rejected_conflict_masks),search_work=a.search_work,completeness_work=a.completeness_work,qualification_work=a.qualification_work)
            if a.complete:
                # Small cross-method exact replay. Large symbolic replay
                # independently verifies complete reverse antichain, strict
                # literal closure and all ordered actual/proposal receipts.
                v=verify_hypothetical_completion(b,w,pin,q,laws,a,target=target,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL,method='exhaustive' if group=='small' else mode)
                if not v.ok:errors.append((group,label,mode,'external_verify',v.reason))
                external_replays+=int(v.ok)
                if mode=='symbolic':
                    for plan in a.plans:
                        chosen=[p for p in ps if p.id in plan.proposal_ids]
                        if not literal_oracle(w,q,laws,target,chosen):errors.append((group,label,'literal_positive'))
                        if any(literal_oracle(w,q,laws,target,[q2 for q2 in chosen if q2!=p]) for p in chosen):errors.append((group,label,'not_minimal'))
                        # Actual detached external reveal, never in algorithm.
                        new=w.revise(add=tuple(c.Fact('external-fact-'+p.id,S,p.subject,p.predicate,p.object,'fixture-external-source-'+p.id) for p in chosen))
                        np,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S)
                        current=certified_regular_read(b,new,np,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
                        if not current.complete or not any(v.object==target and v.status=='conditional_law' for v in current.result.values):errors.append((group,label,'actual_external_reveal'))
                        reveal_checks+=1
            for cap in caps:
                x,_=attempt(mode,cap);wins[str(cap)][mode]+=int(x is not None and x.complete)
        rows.append(row)
    summary={}
    for group in ('small','disjoint','guarded','chain','none'):
        same=[r for r in rows if r['group']==group];paired=[r for r in same if r['symbolic']['complete'] and (r['exhaustive']['complete'] or r['branch']['complete'])]
        summary[group]=dict(cases=len(same),plans=sum(r['expected_plans'] for r in same),paired=len(paired),symbolic_wins=sum(r['symbolic']['work']<min(r[m]['work'] for m in ('exhaustive','branch') if r[m]['complete']) for r in paired),median_ratio=median(r['symbolic']['work']/min(r[m]['work'] for m in ('exhaustive','branch') if r[m]['complete']) for r in paired) if paired else None,work={m:sum(r[m]['work'] for r in same) for m in ('symbolic','exhaustive','branch')},complete={m:sum(r[m]['complete'] for r in same) for m in ('symbolic','exhaustive','branch')})
    return dict(rows=rows,summary=summary,equal_caps=wins,actual_detached_external_reveal_checks=reveal_checks,external_replays=external_replays,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
