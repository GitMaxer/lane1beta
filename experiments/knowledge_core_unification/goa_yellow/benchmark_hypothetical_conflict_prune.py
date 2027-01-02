"""Fresh dense joint conflict+valid plan pruning with exact current controls."""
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
    roles=tuple(c.Role(x,'T','T',False) for x in ('h0','h1','h2','h3','edge','t'))+(c.Role('g','T','Flag',True),c.Role('g2','T','Flag',True))
    entities={'a':'T','b':'T','bad':'T','target':'T','yes':'Flag','no':'Flag'}
    facts=[c.Fact('actual-good-terminal',S,'b','h3','target','good-source')]
    ps=[];bad=set();good=set()
    if reg=='dense':
        facts.append(c.Fact('actual-terminal',S,'a','h2','target','terminal-source'))
        laws=(c.Law('g-yes-step',('h1',),'h0',guard=('g','yes')),c.Law('g-no-step',('h2',),'h1',guard=('g','no')),
                c.Law('fold-cycle',('h0',),'h2'),c.Law('alternative',('edge','h3'),'h0'),c.Law('terminal',('t',),'h3'))
        a=(n-1)//2;d=n-1-a
        ps=[Proposal(f'yes{i}','a','g','yes') for i in range(a)]+[Proposal(f'no{i}','a','g','no') for i in range(d)]+[Proposal('valid-route','a','edge','b')]
        bad={frozenset((f'yes{i}',f'no{j}')) for i in range(a) for j in range(d)};good={frozenset({'valid-route'})}
    elif reg=='mixed':
        facts.extend((c.Fact('actual-terminal',S,'a','h2','target','terminal-source'),c.Fact('actual-alternate',S,'a','h3','target','actual-alt-source')))
        laws=(c.Law('g-yes',('h1',),'h0',guard=('g','yes')),c.Law('g-no',('h2',),'h1',guard=('g','no')),
              c.Law('cycle',('h0',),'h2'),c.Law('g2-alternate',('h3',),'h0',guard=('g2','yes')),c.Law('terminal',('t',),'h3'))
        groups=[n//4,n//4,n//4,n-3*(n//4)]
        for k,(g,v,count) in enumerate(zip(('g','g','g2','g2'),('yes','no','yes','no'),groups)):
            ps.extend(Proposal(f'{k}.{i}','a',g,v) for i in range(count))
        bad={frozenset((f'0.{i}',f'1.{j}')) for i in range(groups[0]) for j in range(groups[1])}|{frozenset((f'2.{i}',f'3.{j}')) for i in range(groups[2]) for j in range(groups[3])}
        good={frozenset({f'2.{i}'}) for i in range(groups[2])}
    elif reg=='reachable':
        facts.extend((c.Fact('bad-terminal',S,'bad','h1','target','bad-source'),c.Fact('bad-yes',S,'bad','g','yes','observed1'),c.Fact('bad-no',S,'bad','g','no','observed2')))
        laws=(c.Law('bad-route',('edge','h1'),'h0'),c.Law('bad-guard-cycle',('h0',),'h1',guard=('g','yes')),
              c.Law('good-route',('edge','h3'),'h0'),c.Law('terminal',('t',),'h3'))
        a=n//2;ps=[Proposal(f'bad{i}','a','edge','bad') for i in range(a)]+[Proposal(f'good{i}','a','edge','b') for i in range(n-a)]
        bad={frozenset({f'bad{i}'}) for i in range(a)};good={frozenset({f'good{i}'}) for i in range(n-a)}
    else:
        facts.append(c.Fact('actual-terminal',S,'a','h1','target','actual-source'))
        laws=(c.Law('g-yes',('h1',),'h0',guard=('g','yes')),c.Law('cycle',('h0',),'h1'))
        ps=[Proposal(f'yes{i}','a','g','yes') for i in range(n)];good={frozenset({x.id}) for x in ps}
    rng.shuffle(ps)
    return c.Map(entities,roles,tuple(facts)),Query('a','h0'),laws,'target',tuple(ps),bad,good

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];reveal=0;caps=(4096,16384,65536,262144,524288);wins={str(x):Counter() for x in caps}
    for i,(reg,n) in enumerate(product(('dense','mixed','reachable','no_conflict'),(12,16,24,32,40,48))):
        w,q,laws,t,ps,bad,good=make(c,n,reg,4500091+i*313);pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        row=dict(regime=reg,proposals=n,expected_conflicts=len(bad),expected_plans=len(good))
        def attempt(mode,cap):
            if cap<fee:return None,cap
            if mode=='completion_only':
                a=minimal_hypothetical_completion(b,w,pin,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=cap-fee,budget=FULL)
                if a.complete and {frozenset(p.proposal_ids) for p in a.plans}!=good:errors.append((reg,n,mode,cap,'family'))
            else:
                a=joint_hypothetical_conflicts_and_completion(b,w,pin,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=cap-fee,budget=FULL,method=mode)
                if a.complete and ({frozenset(p.proposal_ids) for p in a.plans}!=good or {frozenset(x.proposal_ids) for x in a.conflicts.incompatible}!=bad):errors.append((reg,n,mode,cap,'joint_family'))
                if not a.complete and (a.plans or a.conflicts is not None):errors.append((reg,n,mode,cap,'partial_exposed'))
            assert a.work+fee<=cap
            return a,a.work+fee
        for mode in ('completion_only','separate','pruned'):
            a,used=attempt(mode,FULL.max_work_units)
            row[mode]=dict(complete=a.complete,work=used,reason=a.reason,plans=len(a.plans))
            if mode=='pruned' and a.complete:
                row[mode].update(pruned_masks=a.pruned_masks,conflict_work=a.conflict_work,plan_work=a.plan_work,current_base_work=a.current_base_work)
                v=verify_joint_hypothetical_diagnostic(b,w,pin,q,laws,a,target=t,proposals=ps,total_work_units=FULL.max_work_units,budget=FULL,declared_universe=True,method='pruned')
                if not v.ok:errors.append((reg,n,'external_joint_replay',v.reason))
                for p in a.plans:
                    chosen=[z for z in ps if z.id in p.proposal_ids]
                    new=w.revise(add=tuple(c.Fact('external-'+z.id,S,z.subject,z.predicate,z.object,'fixture-external-source-'+z.id) for z in chosen))
                    np,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S)
                    rr=certified_regular_read(b,new,np,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
                    if not rr.complete or not any(x.object==t and x.status=='conditional_law' for x in rr.result.values):errors.append((reg,n,'actual_external_reveal'))
                    reveal+=1
            for cap in caps:
                x,_=attempt(mode,cap);wins[str(cap)][mode]+=int(x is not None and x.complete)
        rows.append(row)
    summary={}
    for reg in ('dense','mixed','reachable','no_conflict'):
        same=[r for r in rows if r['regime']==reg];paired=[r for r in same if r['pruned']['complete'] and r['separate']['complete']]
        summary[reg]=dict(cases=len(same),paired=len(paired),pruned_wins=sum(r['pruned']['work']<r['separate']['work'] for r in paired),median_ratio=median(r['pruned']['work']/r['separate']['work'] for r in paired) if paired else None,work={m:sum(r[m]['work'] for r in same) for m in ('completion_only','separate','pruned')},complete={m:sum(r[m]['complete'] for r in same) for m in ('completion_only','separate','pruned')})
    return dict(rows=rows,summary=summary,equal_caps=wins,actual_detached_valid_reveal_checks=reveal,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
