"""Fresh heterogeneous typed proposal universe transfer with shuffled labels."""
import argparse,json,random
from pathlib import Path
from statistics import median
from itertools import product
from collections import Counter
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_regular_recursive import mixed
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal,minimal_hypothetical_completion,verify_hypothetical_completion
from .benchmark_hypothetical_oracle import exhaustive_oracle,literal_oracle
from .regular_recursive import certified_regular_read
from .proofs import Query

def small(c,seed,count):
    rng=random.Random(seed);old,q,laws=mixed(c,seed)
    goal=f'goal.{seed}';domain=old.schema[q.predicate].target
    entities=dict(old.entities);entities[goal]=domain;w=c.Map(entities,old.roles,old.facts)
    heads={l.head for l in laws};roles=list(w.schema.values());ps=[]
    for i in range(count):
        r=rng.choice(roles)
        # Caller-supplied known typed labels. Goal is declared in actual
        # fixture vocabulary before proposals; no new observation is implied.
        u=rng.choice([x for x,t in entities.items() if t==r.domain])
        vs=[x for x,t in entities.items() if t==r.target]
        v=goal if r.target==domain and (r.name in heads or rng.random()<.30) else rng.choice(vs)
        if (u,r.name,v)==(q.subject,q.predicate,goal):
            opts=[x for x,t in entities.items() if t==r.domain and x!=q.subject]
            if opts:u=rng.choice(opts)
            else:v=rng.choice([x for x in vs if x!=goal])
        ps.append(Proposal(f'caller.{seed}.{i}',u,r.name,v))
    rng.shuffle(ps);return w,q,laws,goal,tuple(ps)

def large(c,reg,count,seed):
    rng=random.Random(seed);names={'root':'A','target':'V','yes':'Flag','no':'Flag','unusedA':'A','unusedB':'B','unusedC':'C'}
    # Each branch uses distinct explicit typed entity labels. Some share a
    # common actual terminal, some introduce separately confirmed guards.
    k=max(1,(count-(2 if reg=='guarded' else 0))//3)
    for i in range(k):
        names[f'b{i}']='B';names[f'c{i}']='C'
    roles=(c.Role('ab','A','B',False),c.Role('bc','B','C',False),c.Role('ca','C','A',False),
           c.Role('hA','A','V',False),c.Role('hB','B','V',False),c.Role('hC','C','V',False),
           c.Role('gA','A','Flag',True),c.Role('gC','C','Flag',True))
    facts=[];laws=(c.Law('next-A',('ab','hB'),'hA',guard=('gA','yes') if reg=='guarded' else None),
                    c.Law('next-B',('bc','hC'),'hB'),c.Law('cycle-C',('ca','hA'),'hC',guard=('gC','yes') if reg=='conflict' else None))
    ps=[];expected=set()
    if reg=='guarded':ps.extend((Proposal('guardYES','root','gA','yes'),Proposal('guardNO','root','gA','no')))
    for i in range(k):
        ids=(f'ab{i}',f'bc{i}',f'seed{i}')
        if reg=='none':
            # All candidates exist only on disconnected typed subjects.
            ps.extend((Proposal(ids[0],'unusedA','ab',f'b{i}'),Proposal(ids[1],f'b{i}','bc',f'c{i}'),Proposal(ids[2],f'c{i}','hC','target')))
        else:
            ps.extend((Proposal(ids[0],'root','ab',f'b{i}'),Proposal(ids[1],f'b{i}','bc',f'c{i}'),Proposal(ids[2],f'c{i}','hC','target')))
            if reg=='conflict' and i%3==0:
                # Actual but currently unreachable functional guard conflict.
                facts.extend((c.Fact(f'conf{i}a',S,f'c{i}','gC','yes','actual-source-a'),c.Fact(f'conf{i}b',S,f'c{i}','gC','no','actual-source-b')))
            else:expected.add(frozenset(ids+('guardYES',) if reg=='guarded' else ids))
    while len(ps)<count:ps.append(Proposal(f'unused{len(ps)}','unusedC','ca','unusedA'))
    rng.shuffle(ps)
    return c.Map(names,roles,tuple(facts)),Query('root','hA'),laws,'target',tuple(ps),expected

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];reveal=replays=0;caps=(4096,16384,65536,262144,524288);wins={str(x):Counter() for x in caps}
    cases=[]
    for i in range(36):
        n=(6,8,10)[i%3];w,q,laws,t,ps=small(c,2770131+i*313,n)
        cases.append(('typed-small',i,w,q,laws,t,ps,exhaustive_oracle(w,q,laws,t,ps)))
    for i,(reg,n) in enumerate(product(('disjoint','guarded','conflict','none'),(14,18,22,28,36,48))):
        w,q,laws,t,ps,e=large(c,reg,n,2990183+i*419);cases.append((reg,n,w,q,laws,t,ps,e))
    for group,label,w,q,laws,t,ps,e in cases:
        pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        row=dict(group=group,label=label,proposals=len(ps),expected_plans=len(e))
        def attempt(mode,cap):
            if cap<fee:return None,cap
            a=minimal_hypothetical_completion(b,w,pin,q,laws,target=t,proposals=ps,total_work_units=cap-fee,budget=FULL,declared_universe=True,method=mode)
            used=a.work+fee;assert used<=cap
            if a.complete and {frozenset(p.proposal_ids) for p in a.plans}!=e:errors.append((group,label,mode,cap,'family'))
            if not a.complete and a.plans:errors.append((group,label,mode,cap,'partial'))
            return a,used
        for mode in ('symbolic','exhaustive','branch'):
            a,used=attempt(mode,FULL.max_work_units)
            row[mode]=dict(complete=a.complete,work=used,reason=a.reason,plans=len(a.plans),checks=a.subset_checks,conflicting_masks=len(a.rejected_conflict_masks))
            if a.complete:
                v=verify_hypothetical_completion(b,w,pin,q,laws,a,target=t,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL,method='exhaustive' if group=='typed-small' else 'symbolic')
                if not v.ok:errors.append((group,label,mode,'external_verify',v.reason))
                replays+=int(v.ok)
                if mode=='symbolic':
                    for plan in a.plans:
                        chosen=[p for p in ps if p.id in plan.proposal_ids]
                        if not literal_oracle(w,q,laws,t,chosen) or any(literal_oracle(w,q,laws,t,[q2 for q2 in chosen if q2!=p]) for p in chosen):errors.append((group,label,'literal_minimal'))
                        new=w.revise(add=tuple(c.Fact('external-fact-'+p.id,S,p.subject,p.predicate,p.object,'fixture-external-source-'+p.id) for p in chosen))
                        np,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S)
                        current=certified_regular_read(b,new,np,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
                        if not current.complete or not any(v.object==t and v.status=='conditional_law' for v in current.result.values):errors.append((group,label,'external_reveal'))
                        reveal+=1
            for cap in caps:
                x,_=attempt(mode,cap);wins[str(cap)][mode]+=int(x is not None and x.complete)
        rows.append(row)
    summary={}
    for group in ('typed-small','disjoint','guarded','conflict','none'):
        same=[r for r in rows if r['group']==group];paired=[r for r in same if r['symbolic']['complete'] and any(r[m]['complete'] for m in ('exhaustive','branch'))]
        best=lambda r:min(r[m]['work'] for m in ('exhaustive','branch') if r[m]['complete'])
        summary[group]=dict(cases=len(same),plans=sum(r['expected_plans'] for r in same),paired=len(paired),symbolic_wins=sum(r['symbolic']['work']<best(r) for r in paired),median_ratio=median(r['symbolic']['work']/best(r) for r in paired) if paired else None,work={m:sum(r[m]['work'] for r in same) for m in ('symbolic','exhaustive','branch')},complete={m:sum(r[m]['complete'] for r in same) for m in ('symbolic','exhaustive','branch')})
    return dict(rows=rows,summary=summary,equal_caps=wins,actual_detached_external_reveal_checks=reveal,external_replays=replays,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
