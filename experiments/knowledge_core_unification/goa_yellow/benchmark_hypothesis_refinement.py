"""Fresh actual HKB externally versioned competing-path episodes."""
import argparse,json,random
from dataclasses import replace
from pathlib import Path
from collections import Counter
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,select_laws_scan,CatalogBudget
from .proofs import Query
from .hypothesis_refinement import refine,RefinementBudget,Refinement
S='scope';Q=Query('root','h')
CB=CatalogBudget(max_work_units=500000)
FULL=RefinementBudget(max_work_units=1000000,max_slots=4096,max_rows=16384,max_states=262144,max_obligations=16384)
METHODS=('restart','static_cost','greedy','prior_cost','prior_impact','prior_impact_light')
CAPS=(1024,2048,4096,8192)
def fixture(core,seed,n):
    rng=random.Random(seed);types={'root':'A','yes':'Flag','no':'Flag'}|{f'b{i}_{j}':'B' for i in range(n) for j in range(3)}|{f'c{i}_{j}':'C' for i in range(n) for j in range(3)}|{f'z{i}':'Z' for i in range(n+2)}
    roles=[core.Role('h','A','Z',False)];rows=[];laws=[]
    for i in range(n):
        p=f'p{i}';q=f'q{i}';r=f'r{i}';g=f'g{i}';length=2+i%2;roles.extend((core.Role(p,'A','B',i%5==0),core.Role(q,'B','Z' if length==2 else 'C',False),core.Role(g,'A','Flag',True)))
        if length==3:roles.append(core.Role(r,'C','Z',False))
        guard=(g,'yes') if rng.random()<.6 else None
        laws.append(core.Law(f'law{i:02d}',(p,q) if length==2 else (p,q,r),'h',guard=guard,sources=(f'train{i}',) if i%4==0 else ()))
        if guard and rng.random()<.78:rows.append(('root',g,rng.choice(('yes','yes','no')),f'gsrc{i}'))
        for j in range(1 if i%5==0 else rng.randint(1,3)):
            if rng.random()<.94:rows.append(('root',p,f'b{i}_{j}',f's{i}'))
        for j in range(3):
            if rng.random()<.60:
                rows.append((f'b{i}_{j}',q,f'z{i}' if length==2 else f'c{i}_{j}',f's{i}'))
                if rng.random()<.30:rows.append((f'b{i}_{j}',q,f'z{i}' if length==2 else f'c{i}_{j}',f'alt{i}'))
            if length==3 and rng.random()<.8:rows.append((f'c{i}_{j}',r,f'z{i}',f's{i}'))
        if rng.random()<.48:rows.append(('root','h',f'z{i}',f's{i}' if i%3==0 else f'head{i}'))
    facts=tuple(core.Fact(f'f{i}',S,*row) for i,row in enumerate(rows));return core.Map(types,tuple(roles),facts),tuple(laws)
def oracle(core,w,laws):
    out={}
    for l in laws:
        e=core.read(w,(l,),S,Q.subject,budget=4096);out[l.key]=(e.status,e.values,tuple(sorted({t.status for t in e.traces})))
    a=core.read(w,laws,S,Q.subject,budget=4096)
    return out,(a.status,a.values)
def advance(core,w,laws,seed,t):
    """External test observations/retractions, not GOA instructions."""
    rng=random.Random(seed);law=rng.choice(laws);i=int(law.key[3:]);kind=('guard','missing_link','source','retract','head','competing','unrelated','guard')[t%8];add=[];retract=[]
    if kind=='guard' and law.guard:
        p,v=law.guard;old=w.lookup(S,'root',p);target='yes' if not old or old[0].obj=='no' else 'no'
        retract.extend(x.key for x in old);add.append(core.Fact(f'x{seed}',S,'root',p,target,'new_guard'))
    elif kind=='missing_link':
        # Reachable missing downstream link; guard may still block.
        first=w.lookup(S,'root',law.path[0]);candidates=[x.obj for x in first if not w.lookup(S,x.obj,law.path[1])]
        if candidates:
            a=rng.choice(candidates);target=f'z{i}' if len(law.path)==2 else f'c{i}_{a[-1]}';add.append(core.Fact(f'x{seed}',S,a,law.path[1],target,'external_link'))
        else:kind='missing_unavailable'
    elif kind=='source':
        old=w.lookup(S,'root','h');rows=[x for x in old if x.obj==f'z{i}']
        if rows:
            f=rows[0];retract.append(f.key);add.append(core.Fact(f.key,S,f.subject,f.role,f.obj,'new_independent'))
        else:kind='source_unavailable'
    elif kind=='retract':
        rows=[x for x in w.facts if x.scope==S and x.role in law.path]
        if rows:retract.append(rng.choice(rows).key)
        else:kind='retract_unavailable'
    elif kind=='head':
        if not w.lookup(S,'root','h') or f'z{i}' not in {x.obj for x in w.lookup(S,'root','h')}:add.append(core.Fact(f'x{seed}',S,'root','h',f'z{i}','independent'))
        else:kind='head_unavailable'
    elif kind=='competing':
        p=law.path[0];existing={x.obj for x in w.lookup(S,'root',p)};target=next((x for x in (f'b{i}_{j}' for j in range(3)) if x not in existing),None)
        if target:add.append(core.Fact(f'x{seed}',S,'root',p,target,'alternate'))
        else:kind='competing_unavailable'
    else:
        p=law.path[0];add.append(core.Fact(f'x{seed}','other','root',p,f'b{i}_0','unrelated'));kind='unrelated'
    return w.revise(retract=tuple(retract),add=tuple(add)),kind

def attempt(b,w,laws,p,s,common,total,m,prior):
    if common<=total:
        r=refine(b,w,laws,p,s,Q,budget=replace(FULL,max_work_units=total-common),catalog_budget=CB,method=m,prior=prior)
        return r,r.work+common
    # Current caller pin and selection cannot be obtained in this cap. Run
    # actual capped preflight; caller pin helper raises without meter on
    # failure, conservatively bill its full cap instead of invented cost.
    try:
        bp,bc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=replace(CB,max_work_units=total))
        bs=select_laws_scan(b,w,laws,bp,Q.predicate,replace(CB,max_work_units=total-bc))
        spent=bc+bs.work_units
        assert not bs.complete
    except ValueError:spent=total
    r=Refinement(p,Q,(),(),tuple(l.key for l in laws),'incomplete_catalog_preflight',(),False,0,0,0,0,m)
    return r,spent

def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[]
    for i in range(32):
        w,laws=fixture(core,295000+i,10+i%3*5)
        history={(cap,m):None for cap in CAPS for m in METHODS};prev_oracle=None
        for t in range(9):
            action='initial'
            if t:w,action=advance(core,w,laws,296000+i*31+t,t-1)
            p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=CB);s=select_laws_scan(b,w,laws,p,Q.predicate,CB);common=pc+s.work_units
            expected,aggregate=oracle(core,w,laws)
            changed={k for k,v in expected.items() if prev_oracle is not None and v!=prev_oracle[k]}
            # Wide initial complete qualification same budget for every policy,
            # then bounded current reads; no future full results leak to hints.
            for cap in CAPS:
                total=1000000 if t==0 else cap
                for m in METHODS:
                    prior=history[cap,m];r,spent=attempt(b,w,laws,p,s,common,total,m,prior)
                    if spent>total:errors.append((i,t,cap,m,'cap'))
                    if r.complete and (r.status,r.values)!=aggregate:errors.append((i,t,cap,m,'aggregate',(r.status,r.values),aggregate))
                    keys=set()
                    for c in r.candidates:
                        keys.add(c.law);e=expected[c.law]
                        if (c.status,tuple(v for v,_ in c.values))!=e[:2]:errors.append((i,t,cap,m,c.law,'candidate'))
                        if any(z.version!=w.version or z.scope_version!=w.scope_versions[S] for n in c.evidence for z in n.receipts):errors.append((i,t,cap,m,c.law,'stale_receipt'))
                    if not r.complete and r.values:errors.append((i,t,cap,m,'partial_aggregate'))
                    history[cap,m]=r
                    rows.append(dict(i=i,t=t,kind=action,cap=cap,method=m,work=spent,complete=r.complete,checked=len(keys),changed=len(changed),changed_covered=len(keys&changed),positive=sum(c.status in ('supported','inferred','dependent_match') for c in r.candidates),explicit_negative=sum(any(n.kind in ('observed_inactive_guard','functional_guard_conflict','functional_path_conflict','functional_head_conflict','observed_head_collision','dependent_observed_mismatch','competing_grounded_path') for n in c.evidence) for c in r.candidates),orderwork=r.ordering_work,verify=r.verification_work))
            prev_oracle=expected
    summary={}
    for cap in CAPS:
        summary[str(cap)]={}
        for m in METHODS:
            rs=[r for r in rows if r['cap']==cap and r['method']==m and r['t']]
            summary[str(cap)][m]=dict(n=len(rs),work=sum(r['work'] for r in rs),complete=sum(r['complete'] for r in rs),checked=sum(r['checked'] for r in rs),changed=sum(r['changed'] for r in rs),changed_covered=sum(r['changed_covered'] for r in rs),positive=sum(r['positive'] for r in rs),explicit_negative=sum(r['explicit_negative'] for r in rs),ordering=sum(r['orderwork'] for r in rs))
    return dict(rows=rows,summary=dict(errors=errors,fixtures=32,revisions=256,metrics=summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
