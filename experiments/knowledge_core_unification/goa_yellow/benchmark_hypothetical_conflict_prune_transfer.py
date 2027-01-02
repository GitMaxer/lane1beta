"""Fresh heterogeneous typed dense joint conflict-cut transfer."""
import argparse,json,random
from itertools import product
from pathlib import Path
from statistics import median
from collections import Counter
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .regular_hypothetical import Proposal,minimal_hypothetical_completion
from .hypothetical_conflict_prune import joint_hypothetical_conflicts_and_completion,verify_joint_hypothetical_diagnostic
from .regular_recursive import certified_regular_read

def make(c,n,reg,seed):
    rng=random.Random(seed)
    roles=tuple(c.Role(p,d,t,False) for p,d,t in (
        ('ab','A','B'),('ba','B','A'),('route','A','B'),('hA0','A','V'),('hA1','A','V'),('hA2','A','V'),
        ('hB','B','V'),('hB2','B','V'),('termB','B','V')))+(c.Role('gA','A','Flag',True),c.Role('gB','B','Flag',True))
    entities={'a':'A','b':'B','b2':'B','bad':'B','target':'V','yes':'Flag','no':'Flag'}
    facts=[c.Fact('actual-good-seed',S,'b2','hB2','target','good-source')]
    if reg=='typed_cycle':
        facts.extend((c.Fact('actual-ab',S,'a','ab','b','ab-source'),c.Fact('actual-ba',S,'b','ba','a','ba-source'),c.Fact('actual-invalid-seed',S,'a','hA2','target','invalid-terminal')))
        laws=(c.Law('g-yes',('ab','hB'),'hA0',guard=('gA','yes')),
              c.Law('return',('ba','hA1'),'hB'),c.Law('g-no',('hA2',),'hA1',guard=('gA','no')),
              c.Law('cycle',('hA0',),'hA2'),c.Law('alternate',('route','hB2'),'hA0'),c.Law('term',('termB',),'hB2'))
        a=(n-1)//2;d=n-1-a
        ps=[Proposal(f'yes{i}','a','gA','yes') for i in range(a)]+[Proposal(f'no{i}','a','gA','no') for i in range(d)]+[Proposal('valid-route','a','route','b2')]
        bad={frozenset((f'yes{i}',f'no{j}')) for i in range(a) for j in range(d)};good={frozenset({'valid-route'})}
    elif reg=='typed_reachable':
        facts.extend((c.Fact('actual-bad-seed',S,'bad','hB','target','bad-source'),c.Fact('actual-bad-yes',S,'bad','gB','yes','g1'),c.Fact('actual-bad-no',S,'bad','gB','no','g2')))
        laws=(c.Law('to-bad',('ab','hB'),'hA0'),c.Law('bad-cycle',('ba','hA0'),'hB',guard=('gB','yes')),
              c.Law('good-route',('ab','hB2'),'hA0'),c.Law('term',('termB',),'hB2'))
        a=n//2;ps=[Proposal(f'bad{i}','a','ab','bad') for i in range(a)]+[Proposal(f'good{i}','a','ab','b2') for i in range(n-a)]
        bad={frozenset({f'bad{i}'}) for i in range(a)};good={frozenset({f'good{i}'}) for i in range(n-a)}
    else:
        facts.extend((c.Fact('actual-ab',S,'a','ab','b','actual-edge'),c.Fact('actual-seed',S,'b','hB','target','actual-terminal')))
        laws=(c.Law('g-yes',('ab','hB'),'hA0',guard=('gA','yes')),c.Law('cycle',('ba','hA0'),'hB'))
        ps=[Proposal(f'yes{i}','a','gA','yes') for i in range(n)];bad=set();good={frozenset({x.id}) for x in ps}
    rng.shuffle(ps)
    return c.Map(entities,roles,tuple(facts)),Query('a','hA0'),laws,'target',tuple(ps),bad,good

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];reveal=0;caps=(4096,16384,65536,262144,524288);wins={str(x):Counter() for x in caps}
    for i,(reg,n) in enumerate(product(('typed_cycle','typed_reachable','typed_none'),(14,18,22,28,36,44))):
        w,q,laws,t,ps,bad,good=make(c,n,reg,4790031+i*449);pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        row=dict(regime=reg,proposals=n,expected_conflicts=len(bad),expected_plans=len(good))
        def attempt(mode,cap):
            if cap<fee:return None,cap
            if mode.startswith('cold'):
                a=minimal_hypothetical_completion(b,w,pin,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=cap-fee,budget=FULL,method='branch' if mode=='cold_branch' else 'symbolic')
                if a.complete and {frozenset(p.proposal_ids) for p in a.plans}!=good:errors.append((reg,n,mode,cap,'family'))
            else:
                a=joint_hypothetical_conflicts_and_completion(b,w,pin,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=cap-fee,budget=FULL,method=mode)
                if a.complete and ({frozenset(p.proposal_ids) for p in a.plans}!=good or {frozenset(x.proposal_ids) for x in a.conflicts.incompatible}!=bad):errors.append((reg,n,mode,cap,'joint_family'))
                if not a.complete and (a.plans or a.conflicts is not None):errors.append((reg,n,mode,cap,'partial_exposed'))
            assert a.work+fee<=cap
            return a,a.work+fee
        modes=('cold_symbolic','cold_branch','separate','separate_branch','pruned')
        for mode in modes:
            a,used=attempt(mode,FULL.max_work_units)
            row[mode]=dict(complete=a.complete,work=used,reason=a.reason,plans=len(a.plans))
            if mode=='pruned' and a.complete:
                row[mode].update(pruned_masks=a.pruned_masks)
                v=verify_joint_hypothetical_diagnostic(b,w,pin,q,laws,a,target=t,proposals=ps,total_work_units=FULL.max_work_units,budget=FULL,declared_universe=True,method='pruned')
                if not v.ok:errors.append((reg,n,'external_joint_replay',v.reason))
                for p in a.plans:
                    chosen=[z for z in ps if z.id in p.proposal_ids];new=w.revise(add=tuple(c.Fact('external-'+z.id,S,z.subject,z.predicate,z.object,'fixture-external-source-'+z.id) for z in chosen))
                    np,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S)
                    rr=certified_regular_read(b,new,np,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
                    if not rr.complete or not any(x.object==t and x.status=='conditional_law' for x in rr.result.values):errors.append((reg,n,'actual_external_reveal'))
                    reveal+=1
            for cap in caps:
                x,_=attempt(mode,cap);wins[str(cap)][mode]+=int(x is not None and x.complete)
        rows.append(row)
    summary={}
    for reg in ('typed_cycle','typed_reachable','typed_none'):
        same=[r for r in rows if r['regime']==reg];paired=[r for r in same if r['pruned']['complete'] and any(r[m]['complete'] for m in ('separate','separate_branch'))]
        best=lambda r:min(r[m]['work'] for m in ('separate','separate_branch') if r[m]['complete'])
        summary[reg]=dict(cases=len(same),paired=len(paired),pruned_wins=sum(r['pruned']['work']<best(r) for r in paired),median_ratio=median(r['pruned']['work']/best(r) for r in paired) if paired else None,work={m:sum(r[m]['work'] for r in same) for m in modes},complete={m:sum(r[m]['complete'] for r in same) for m in modes})
    return dict(rows=rows,summary=summary,equal_caps=wins,actual_detached_valid_reveal_checks=reveal,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
