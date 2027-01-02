"""Independent exhaustive local-repair hypotheses oracle on actual HKB."""
import argparse,json,random
from itertools import product
from collections import defaultdict,Counter
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,CatalogBudget
from .proofs import Query
from .repair_reasoning import analyze_repairs,verify_repair_analysis,certified_repair_analysis,RepairBudget
S='scope'
FULL=RepairBudget(max_work_units=1000000,max_slots=4096,max_rows=16384,max_conflict_slots=32,max_choices_per_slot=128,max_repairs=8192,max_values=16384,max_proof_nodes=32768,max_states=262144,max_cache_entries=16384,max_cache_items=262144,max_case_values=262144)


def oracle(w,q,laws):
    """Independent global finite bottom-up closure for every full observed repair.

    This is test-only and may enumerate unrelated conflict slots; matching a
    unique adaptive case cylinder validates query-local coverage/correlation.
    No filtered HKB Map construction or write.
    """
    by=defaultdict(list);roles=set([q.predicate]);changed=True
    while changed:
        changed=False
        for l in laws:
            if l.head in roles and l not in by[l.head]:
                by[l.head].append(l);roles.update(l.path);changed=True
    # Selected law pins all validated, guard-only roles observed not intensional.
    selected=[l for ls in by.values() for l in ls]
    if any(w.scope_versions.get(s)!=v for l in selected for s,v in l.fit_versions):return None
    if any(w.entities.get(q.subject)!=w.schema[q.predicate].domain for _ in [0]):return None
    order=[];pending={p:{x for l in by[p] for x in l.path} for p in roles}
    while pending:
        ready=sorted(p for p,ds in pending.items() if not ds)
        if not ready:return None
        order.extend(ready)
        for p in ready:del pending[p]
        for ds in pending.values():ds.difference_update(ready)
    observed=defaultdict(set)
    for row in w.facts:
        if row.scope==S:observed[row.subject,row.role].add(row.obj)
    needed=roles|{l.guard[0] for l in selected if l.guard};conflicts=tuple(sorted((k,tuple(sorted(vs))) for k,vs in observed.items() if k[1] in needed and w.schema[k[1]].functional and len(vs)>1))
    if len(conflicts)>10:raise AssertionError('oracle case bound')
    cases=[]
    for choices in product(*(vs for _,vs in conflicts)):
        assignment={k:v for (k,_),v in zip(conflicts,choices)}
        def obs(key):return {assignment[key]} if key in assignment else set(observed[key])
        table={}
        for p in order:
            for a,k in w.entities.items():
                if k!=w.schema[p].domain:continue
                direct=obs((a,p));values=set(direct);bad=None
                for l in sorted(by[p],key=lambda l:l.key):
                    if l.guard and l.guard[1] not in obs((a,l.guard[0])):continue
                    frontier={a}
                    for pred in l.path:
                        nxt=set()
                        for u in sorted(frontier):
                            child_values,child_bad=table[u,pred]
                            if child_bad is not None:bad=child_bad;break
                            nxt.update(child_values)
                        if bad is not None:break
                        frontier=nxt
                        if not frontier:break
                    if bad is not None:break
                    values.update(frontier)
                    if w.schema[p].functional and len(values)>1:bad=(a,p);break
                table[a,p]=values,bad
        vals,bad=table[q.subject,q.predicate];cases.append((assignment,'derived_conflict' if bad else 'conditional' if vals else 'unknown',set() if bad else vals))
    union=set();intersection=None;bad=False
    for _,status,vals in cases:
        union.update(vals);intersection=vals.copy() if intersection is None else intersection&vals;bad|=status=='derived_conflict'
    inv=() if bad else tuple(sorted(intersection or ()));alt=tuple(sorted(union-set(inv)));status='repair_conflict_hypothesis' if bad else 'invariant_conditional' if inv else 'alternatives' if alt else 'unknown'
    return status,inv,alt,cases

def compare(r,expected):
    if expected is None:return not r.complete and r.status=='refused'
    if not r.complete or (r.status,r.invariant,r.alternatives)!=expected[:3]:return False
    for ass,status,values in expected[3]:
        matching=[c for c in r.cases if all(ass.get((x.subject,x.predicate))==x.object for x in c.choices)]
        if len(matching)!=1 or matching[0].status!=status or {v for v,_ in matching[0].values}!=values:return False
    return True

def small_fixture(core,seed):
    rng=random.Random(seed);names=['a','b','c','d','yes','no'];entities={a:'T' for a in names};roles=tuple(core.Role(p,'T','T',p in ('g','p') or p=='q' and seed%2==0 or p=='m' and seed%5==0 or p=='h' and seed%7==0) for p in ('p','q','r','g','m','h'))
    rows=[];functional={r.name:r.functional for r in roles};conflicts=0
    for a,p in product(names[:4],('p','q','r','m','h')):
        if rng.random()<(.72 if p in ('p','q','r') else .18):
            v=rng.choice(names[:4]);rows.append((a,p,v,f's{rng.randrange(4)}'))
            if rng.random()<.30 and (not functional[p] or conflicts<5):
                v2=rng.choice([x for x in names[:4] if x!=v]);rows.append((a,p,v2,f's{rng.randrange(4)}'));conflicts+=functional[p]
            if rng.random()<.18:rows.append((a,p,v,'corroborating'))
    for a in names[:4]:
        if rng.random()<.75:
            v=rng.choice(('yes','no'));rows.append((a,'g',v,'gsrc'))
            if conflicts<5 and rng.random()<.30:rows.append((a,'g','no' if v=='yes' else 'yes','gother'));conflicts+=1
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts)
    laws=[core.Law('inner',tuple(rng.choices(('p','q','r'),k=rng.randrange(1,4))),'m',guard=('g','yes') if seed%3==0 else None),core.Law('outer',tuple(rng.choices(('m','p','q','r'),k=rng.randrange(1,4))),'h',guard=('g','yes') if seed%4==0 else None)]
    if seed%2==0:laws.append(core.Law('competitor',tuple(rng.choices(('m','p','q','r'),k=rng.randrange(1,4))),'h',guard=('g','no') if seed%6==0 else None))
    return w,Query('a','h'),tuple(laws)

def named(core):
    entities={a:'T' for a in ('a','b','c','d','e','yes','no')};roles=tuple(core.Role(p,'T','T',p in ('p','g')) for p in ('p','q','r','g','m','h'))
    def make(name,rows,laws,rs=roles):
        w=core.Map(entities,rs,tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)))
        return name,w,Query('a','h'),tuple(laws)
    base=[('a','p','b','s1'),('a','p','c','s2'),('a','p','b','s3'),('b','q','d','s4'),('c','q','d','s5')]
    laws=[core.Law('law',('p','q'),'h')]
    result=[make('invariant_converging_conflict',base,laws),make('alternatives_different_endpoints',base[:-1]+[('c','q','e','s5')],laws),make('missing_branch_not_negative',base[:-1],laws),make('guard_conflict_same_slot_correlated',base+[('a','g','yes','g1'),('a','g','no','g2')],[core.Law('yes',('p','q'),'h',guard=('g','yes')),core.Law('no',('p','q'),'h',guard=('g','no'))]),make('same_slot_twice_correlated',[('a','p','a','s1'),('a','p','b','s2'),('b','p','c','s3')],[core.Law('twice',('p','p'),'h')]),make('unrelated_conflict_not_enumerated',base+[('e','p','a','x1'),('e','p','b','x2')],laws),make('stale_law',base,[core.Law('bad',('p','q'),'h',fit_versions=((S,'stale'),))]),make('recursive_refusal',base,[core.Law('cycle1',('m',),'h'),core.Law('cycle2',('h',),'m')])]
    functional=tuple(core.Role(r.name,r.domain,r.target,r.functional or r.name=='h') for r in roles)
    result.append(make('derived_conflict_not_pruned',base+[('a','h','d','obs1'),('a','h','e','obs2')],laws,functional))
    # Competing laws use the same p slot, so a branch may choose b or c but
    # cannot combine incompatible values of that functional premise.
    result.append(make('competing_laws_correlated',base+[('b','r','e','x'),('c','r','d','y')],[core.Law('one',('p','q'),'h'),core.Law('two',('p','r'),'h')]))
    return result

def scale_fixture(core,depth,variant):
    # Binary conflicts occur sequentially in typed chain; alternatives
    # converge or vary, forcing correlated repairs across all stages.
    # Because actual HKB Law body max4, nested acyclic intermediate roles
    # compose the full chain without inventing a long upstream law.
    entities={f'x{i}':'T' for i in range(depth+1)}|{f'b{i}':'T' for i in range(depth)}|{f'c{i}':'T' for i in range(depth)}
    roles=(core.Role('p','T','T',True),core.Role('q','T','T',False))+tuple(core.Role(f'm{i}','T','T',False) for i in range(depth))+ (core.Role('h','T','T',False),)
    rows=[]
    for i in range(depth):
        rows.extend([(f'x{i}','p',f'b{i}','a'),(f'x{i}','p',f'c{i}','b'),(f'b{i}','q',f'x{i+1}','q1')])
        if variant!='branch_missing' or i%3:rows.append((f'c{i}','q',f'x{i+1}','q2'))
        if variant=='source_duplicate':rows.append((f'x{i}','p',f'b{i}','independent'))
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts)
    # Prefix-composed chain (shared subproblems) or suffix-composed chain.
    if variant=='suffix':
        laws=[core.Law('last',('p','q'),f'm{depth-1}')]+[core.Law(f'l{i}',('p','q',f'm{i+1}'),f'm{i}') for i in range(depth-2,-1,-1)]+[core.Law('out',('m0',),'h')]
    else:
        laws=[core.Law('first',('p','q'),'m0')]+[core.Law(f'l{i}',(f'm{i-1}','p','q'),f'm{i}') for i in range(1,depth)]+[core.Law('out',(f'm{depth-1}',),'h')]
    return w,Query('x0','h'),tuple(laws)

def run(core):
    b=bind_hkb_read(core.read);errors=[];random=[];checks=verify=partition_verify=0;named_out={}
    panels=[(str(seed),*small_fixture(core,15500+seed)) for seed in range(180)]+named(core)
    for name,w,q,laws in panels:
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws);row={}
        for m,shared,indexed in (('static',False,False),('shared',True,False),('indexed',True,True)):
            r=analyze_repairs(b,w,pin,q,laws,budget=FULL,shared=shared,indexed=indexed)
            if not compare(r,expected):errors.append((name,m,r.status,r.reason,expected[:3] if expected else None))
            else:checks+=1
            if r.complete:
                v=verify_repair_analysis(b,w,laws,r,pin=pin,query=q,budget=FULL)
                if not v.ok:errors.append((name,m,'verify',v.reason))
                else:verify+=1
                pv=verify_repair_analysis(b,w,laws,r,pin=pin,query=q,budget=FULL,completeness_mode='partition')
                if not pv.ok:errors.append((name,m,'partition_verify',pv.reason))
                else:partition_verify+=1
            row[m]={'work':r.work,'complete':r.complete,'status':r.status,'invariant':r.invariant,'alternatives':r.alternatives,'assignments':r.repair_assignments,'cases':len(r.cases),'conflict_slots':sum(s.conflict for s in r.slots),'cross_hits':r.cross_hits}
        if name.isdigit():random.append(row)
        else:named_out[name]=row
    scale=[];caps=(2048,8192,32768,131072,524288);wins={str(c):Counter() for c in caps};pooled_caps=(8192,32768,131072,524288,1000000);pooled={str(c):Counter() for c in pooled_caps}
    for depth,variant in product((3,5,7,9),('prefix','suffix','branch_missing','source_duplicate')):
        w,q,laws=scale_fixture(core,depth,variant);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws);row={'depth':depth,'variant':variant}
        for m,shared,indexed in (('static',False,False),('shared',True,False),('indexed',True,True)):
            r=analyze_repairs(b,w,pin,q,laws,budget=FULL,shared=shared,indexed=indexed)
            row[m]={'work':r.work,'complete':r.complete,'assignments':r.repair_assignments,'cases':len(r.cases),'cross_hits':r.cross_hits,'cross_cache_entries':r.cross_cache_entries}
            if r.complete and not compare(r,expected):errors.append((row,'full_mismatch'))
            for cap in caps:
                x=analyze_repairs(b,w,pin,q,laws,budget=replace(FULL,max_work_units=cap),shared=shared,indexed=indexed)
                if x.complete:
                    wins[str(cap)][m]+=1
                    if not compare(x,expected):errors.append((row,cap,'cap_mismatch'))
                elif x.invariant or x.alternatives or x.cases or x.nodes:errors.append((row,cap,'partial_invariance'))
                assert x.work<=cap
            for cap in pooled_caps:
                x=certified_repair_analysis(b,w,pin,q,laws,total_work_units=cap,budget=FULL,shared=shared,indexed=indexed)
                if x.complete:
                    pooled[str(cap)][m]+=1
                    if not compare(x.result,expected):errors.append((row,cap,'certified_cap_mismatch'))
                elif x.result is not None:errors.append((row,cap,'uncertified_exposed'))
                assert x.work<=cap
                if cap==pooled_caps[-1]:row[m]['certified_total_work']=x.work;row[m]['certified_complete']=x.complete;row[m]['verification_work']=x.verification_work
                if m!='shared':
                    y=certified_repair_analysis(b,w,pin,q,laws,total_work_units=cap,budget=FULL,shared=shared,indexed=indexed,completeness_mode='partition')
                    if y.complete:
                        pooled[str(cap)][m+'_partition']+=1
                        if not compare(y.result,expected):errors.append((row,cap,'partition_cap_mismatch'))
                    elif y.result is not None:errors.append((row,cap,'partition_uncertified_exposed'))
                    assert y.work<=cap
                    if cap==pooled_caps[-1]:row[m]['partition_total_work']=y.work;row[m]['partition_complete']=y.complete;row[m]['partition_verification_work']=y.verification_work
        scale.append(row)
    return {'actual_HKB_cases':len(panels),'oracle_checks':checks,'independent_verifications':verify,'independent_partition_verifications':partition_verify,'random':random,'named':named_out,'scale':scale,'equal_read_caps':wins,'equal_pooled_certified_caps':pooled,'errors':errors}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('random','named','scale')},indent=2));assert not r['errors']
if __name__=='__main__':main()
