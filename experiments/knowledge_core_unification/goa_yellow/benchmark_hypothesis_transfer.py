"""Fresh shared-topology, steady-cap external revisions; no privileged initial read."""
import argparse,json,random
from pathlib import Path
from collections import Counter
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,select_laws_scan
from .hypothesis_refinement import refine
from .benchmark_hypothesis_refinement import CB,FULL,S,Q,oracle,METHODS,attempt
CAPS=(2048,4096,8192)
def fixture(core,seed):
    rng=random.Random(seed);names=['root',*[f'x{i}' for i in range(7)],'yes','no'];types={x:'T' for x in names}
    ps=tuple(f'p{i}' for i in range(5));gs=('g0','g1');roles=tuple(core.Role(p,'T','T',rng.random()<.30) for p in ps)+(core.Role('h','T','T',seed%4==0),)+tuple(core.Role(g,'T','T',True) for g in gs)
    rows=[]
    for a in names[:8]:
        for p in ps:
            if rng.random()<.62:
                for v in rng.sample(names[:8],rng.randint(1,2)):rows.append((a,p,v,f's{rng.randrange(6)}'))
    for g in gs:
        if rng.random()<.78:rows.append(('root',g,rng.choice(('yes','no')),f's{rng.randrange(6)}'))
    for v in rng.sample(names[1:8],rng.randrange(4)):rows.append(('root','h',v,f's{rng.randrange(6)}'))
    facts=tuple(core.Fact(f'f{i}',S,*row) for i,row in enumerate(rows));w=core.Map(types,roles,facts)
    laws=tuple(core.Law(f'law{i:02d}',tuple(rng.choices(ps,k=rng.randint(1,4))),'h',guard=(rng.choice(gs),rng.choice(('yes','no'))) if rng.random()<.5 else None,sources=tuple(rng.sample([f's{i}' for i in range(6)],rng.randrange(3)))) for i in range(8+seed%5))
    return w,laws
def change(core,w,seed,t):
    rng=random.Random(seed);ps=[r.name for r in w.roles if r.name.startswith('p')]
    if t%5==1:
        g=rng.choice(('g0','g1'));old=w.lookup(S,'root',g);v='yes' if not old or old[0].obj=='no' else 'no'
        return w.revise(retract=tuple(x.key for x in old),add=(core.Fact(f'x{seed}',S,'root',g,v,'new'),)),'guard'
    if t%5==2:
        rows=[f for f in w.facts if f.scope==S and f.role in ps and f.subject=='root']
        if rows:return w.revise(retract=(rng.choice(rows).key,)),'retract'
    if t%5==3:
        rows=w.lookup(S,'root','h')
        if rows:
            f=rng.choice(rows);return w.revise(retract=(f.key,),add=(core.Fact(f.key,S,f.subject,f.role,f.obj,'external'),)),'source'
    if t%5==4:
        p=rng.choice(ps);old={f.obj for f in w.lookup(S,'root',p)};v=next((x for x in sorted(w.entities) if x not in old),None)
        if v:return w.revise(add=(core.Fact(f'x{seed}',S,'root',p,v,'external'),)),'new_path'
    p=rng.choice(ps);v=rng.choice(tuple(w.entities));return w.revise(add=(core.Fact(f'x{seed}',S,'root',p,v,'external'),)),'alternative'
def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[]
    for i in range(30):
        w,laws=fixture(core,297000+i);history={};prev=None
        for t in range(8):
            action='initial'
            if t:w,action=change(core,w,298000+i*31+t,t)
            p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=CB);s=select_laws_scan(b,w,laws,p,Q.predicate,CB);common=pc+s.work_units
            expected,aggregate=oracle(core,w,laws);changed={k for k,v in expected.items() if prev is not None and v!=prev[k]}
            for cap in CAPS:
                for m in METHODS:
                    prior=history.get((cap,m));r,spent=attempt(b,w,laws,p,s,common,cap,m,prior)
                    if r.complete and (r.status,r.values)!=aggregate:errors.append((i,t,cap,m,'aggregate'))
                    if spent>cap:errors.append((i,t,cap,m,'cap'))
                    keys={x.law for x in r.candidates}
                    for x in r.candidates:
                        if (x.status,tuple(v for v,_ in x.values))!=expected[x.law][:2]:errors.append((i,t,cap,m,x.law,'candidate'))
                        if any(z.version!=w.version for n in x.evidence for z in n.receipts):errors.append((i,t,cap,m,x.law,'stale'))
                    history[cap,m]=r
                    rows.append(dict(i=i,t=t,kind=action,cap=cap,method=m,checked=len(keys),changed=len(changed),changed_covered=len(keys&changed),complete=r.complete,work=spent))
            prev=expected
    summary={}
    for cap in CAPS:
        summary[str(cap)]={}
        for m in METHODS:
            rs=[r for r in rows if r['cap']==cap and r['method']==m and r['t']]
            summary[str(cap)][m]=dict(n=len(rs),work=sum(r['work'] for r in rs),complete=sum(r['complete'] for r in rs),checked=sum(r['checked'] for r in rs),changed=sum(r['changed'] for r in rs),changed_covered=sum(r['changed_covered'] for r in rs))
    return dict(rows=rows,summary=dict(errors=errors,fixtures=30,revisions=210,metrics=summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
