"""Independent actual-HKB finite acyclic closure oracle and nested DAG controls."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import random

from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .extraction import ExtractionBudget,verify_current_view
from .nested_reasoning import (NestedBudget,nested_reason,verify_nested_witnesses,
                               verify_nested_replay)
from .proofs import Query

SCOPE='scope'
FULL=NestedBudget(max_work_units=500000,max_law_depth=16,max_slots=2048,max_rows=4096,
                  max_edges=4096,max_nodes=2048,max_proof_nodes=4096,
                  max_relation_states=500000,max_frontier=2048)
VERIFY=ExtractionBudget(max_roles=128,max_role_checks=4096,max_lookups=4096,
                        max_rows=4096,max_edges=4096,max_nodes=2048,max_work_units=100000)


def oracle(world,query,laws):
    """Independent bottom-up finite set closure on detached actual Map facts.

    This is deliberately not the production query-demand memoization. It
    enumerates actual entities/observations and every finite path combination
    before set union. It retains conflicts per grounded relation and propagates
    them only when another rule reaches that relation. No HKB writes.
    """
    schema=world.schema;by_head=defaultdict(list);dependencies={r.name:set() for r in world.roles}
    for law in laws:
        if any(world.scope_versions.get(scope)!=pin for scope,pin in law.fit_versions):return 'refused',{}
        head=schema[law.head];kind=head.domain
        if law.guard:
            g=schema[law.guard[0]]
            if not g.functional or g.domain!=kind or g.target!=world.entities.get(law.guard[1]):return 'refused',{}
        for p in law.path:
            r=schema[p]
            if r.domain!=kind:return 'refused',{}
            kind=r.target
        if kind!=head.target:return 'refused',{}
        dependencies[law.head].update(law.path);by_head[law.head].append(law)
    order=[];pending={p:set(ds) for p,ds in dependencies.items()}
    while pending:
        ready=sorted(p for p,ds in pending.items() if not ds)
        if not ready:return 'refused',{}
        order.extend(ready)
        for p in ready:del pending[p]
        for ds in pending.values():ds.difference_update(ready)
    obs=defaultdict(set)
    for f in world.facts:
        if f.scope==SCOPE:obs[f.subject,f.role].add(f.obj)
    if world.entities.get(query.subject)!=schema[query.predicate].domain:return 'refused',{}
    table={}
    for pred in order:
        role=schema[pred]
        for subject,kind in world.entities.items():
            if kind!=role.domain:continue
            direct=set(obs[subject,pred]);values=set(direct);conflict=role.functional and len(direct)>1
            for law in by_head[pred]:
                if conflict:break
                if law.guard:
                    gp,gv=law.guard;guards=obs[subject,gp]
                    if len(guards)>1:conflict=True;break
                    if gv not in guards:continue
                # Independent finite path enumeration (duplicates retained
                # until endpoint union), not the query-local frontier cache.
                paths=[subject]
                for p in law.path:
                    expanded=[]
                    for entity in paths:
                        children,_,bad=table[(entity,p)]
                        if bad:conflict=True;break
                        expanded.extend(children)
                        if len(expanded)>100000:return 'oracle_bound',{}
                    if conflict:break
                    paths=expanded
                    if not paths:break
                if conflict:break
                values.update(paths)
                if role.functional and len(values)>1:conflict=True;break
            table[subject,pred]=(values,direct,conflict)
    values,direct,conflict=table[(query.subject,query.predicate)]
    if conflict:return 'refused',{}
    if not values:return 'unknown',{}
    return 'fact' if values<=direct else 'conditional_derived',{v:'observed' if v in direct else 'conditional' for v in values}


def actual(result):return result.status,{v.object:v.status for v in result.values}


def run_one(w,q,laws,mode,budget=FULL):
    r=nested_reason(w,q,laws,owner=OWNER,context=SCOPE,expected_generation=w.version,
                    expected_scope_version=w.scope_versions.get(SCOPE,''),budget=budget,memoize=mode)
    assert r.work<=budget.max_work_units and not r.execution_permitted and not r.write_permitted
    if r.status in ('fact','conditional_derived'):
        assert verify_current_view(w,r.view,VERIFY,owner=OWNER).ok
        assert verify_nested_witnesses(w,r,laws,owner=OWNER,verification_budget=VERIFY).ok
    return r


def named(core):
    kinds={'a':'A','b':'B','c':'C','c2':'C','d':'D','d2':'D','yes':'Flag','no':'Flag'}
    roles=(core.Role('r','A','B'),core.Role('s','B','C'),core.Role('t','C','D'),
           core.Role('mid','A','C'),core.Role('alt','A','C'),core.Role('h','A','D'),
           core.Role('g','A','Flag'),core.Role('g_source','A','Flag'))
    base=[('a','r','b','src1'),('b','s','c','src2'),('c','t','d','src3')]
    simple=(core.Law('inner',('r','s'),'mid'),core.Law('outer',('mid','t'),'h'))
    guarded=(core.Law('inner',('r','s'),'mid',guard=('g','yes')),core.Law('outer',('mid','t'),'h'))
    def make(name,rows,laws=simple,rr=roles):
        facts=tuple(core.Fact(f'r{i}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(rows))
        return name,core.Map(kinds,rr,facts),Query('a','h'),laws
    out=[make('nested_conditional',base),
         make('corroborating_leaf_sources',base+[('a','r','b','independent-src')]),
         make('observed_intermediate_agrees',base+[('a','mid','c','external')]),
         make('observed_intermediate_conflict',base+[('a','mid','c2','external')]),
         make('outer_observed_agrees',base+[('a','h','d','external')]),
         make('outer_observed_conflict',base+[('a','h','d2','external')]),
         make('competing_inner',base+[('a','alt','c2','external')],(*simple,core.Law('other',('alt',),'mid'))),
         make('guard_active',base+[('a','g','yes','g1')],guarded),
         make('guard_missing',base,guarded),
         make('guard_false',base+[('a','g','no','g1')],guarded),
         make('guard_conflict',base+[('a','g','yes','g1'),('a','g','no','g2')],guarded),
         make('derived_guard_does_not_activate',base+[('a','g_source','yes','g1')],(*guarded,core.Law('guard_law',('g_source',),'g'))),
         make('stale_nested',base,(core.Law('inner',('r','s'),'mid',fit_versions=((SCOPE,'stale'),)),simple[1])),
         make('missing_leaf',base[:2]),
         make('ill_typed_inner',base,(core.Law('bad',('r','t'),'mid'),simple[1])),
         make('nonfunctional_inner_converges',base+[('a','alt','c2','ext'),('c2','t','d','ext2')],(*simple,core.Law('other',('alt',),'mid')),
              tuple(core.Role(r.name,r.domain,r.target,False if r.name=='mid' else r.functional) for r in roles)),
         make('nonfunctional_inner_outer_conflict',base+[('a','alt','c2','ext'),('c2','t','d2','ext2')],(*simple,core.Law('other',('alt',),'mid')),
              tuple(core.Role(r.name,r.domain,r.target,False if r.name=='mid' else r.functional) for r in roles)),
         make('nonfunctional_nested_values',base+[('a','alt','c2','ext'),('c2','t','d2','ext2')],(*simple,core.Law('other',('alt',),'mid')),
              tuple(core.Role(r.name,r.domain,r.target,False if r.name in ('mid','h') else r.functional) for r in roles))]
    cycle_roles=(core.Role('m','T','T'),core.Role('n','T','T'),core.Role('leaf','T','T'))
    cycle=core.Map({'a':'T'},cycle_roles,(core.Fact('leaf',SCOPE,'a','leaf','a','src'),))
    out.append(('recursive_cycle',cycle,Query('a','m'),(core.Law('L1',('n',),'m'),core.Law('L2',('m',),'n'))))
    return out


def random_case(core,seed):
    rng=random.Random(seed);names=('a','b','c','d','e','yes','no');preds=('p','q','m1','m2','m3','h','g')
    roles=tuple(core.Role(p,'T','T',True if p=='g' else rng.random()<.45) for p in preds)
    rows=[]
    for a,p,b in product(names[:5],preds[:-1],names[:5]):
        density=.18 if p in ('p','q') else .035
        if rng.random()<density:rows.append((a,p,b,f's{rng.randrange(6)}'))
    for a in names[:5]:
        for val in ('yes','no'):
            if rng.random()<.3:rows.append((a,'g',val,f's{rng.randrange(6)}'))
    if not rows:rows.append(('a','p','a','s0'))
    w=core.Map({x:'T' for x in names},roles,tuple(core.Fact(f'r{i}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)))
    laws=[]
    ordered=preds[:-1]
    for i,head in enumerate(ordered[2:],2):
        for j in range(1+int(rng.random()<.35)):
            path=tuple(rng.choice(ordered[:i]) for _ in range(rng.randint(1,2)))
            guard=('g','yes') if rng.random()<.25 else None
            laws.append(core.Law(f'L{head}-{j}',path,head,guard=guard,sources=(f's{rng.randrange(6)}',),
                                 fit_versions=((SCOPE,'stale'),) if rng.random()<.03 else ()))
    return w,Query('a','h'),tuple(laws)


def scaling_world(core,depth,width,seed):
    rng=random.Random(seed);names=tuple('a' if i==0 else f'n{i}' for i in range(width))
    roles=tuple(core.Role(f'r{i}','T','T',width==1) for i in range(depth+1))
    rows=[]
    for a in names:
        # Seed-dependent branching but every entity has a self-loop leaf.
        targets={a,*rng.sample(names,min(len(names),max(1,width//2)))}
        for b in sorted(targets):rows.append((a,b,f's{rng.randrange(9)}'))
    facts=tuple(core.Fact(f'r{i}',SCOPE,a,'r0',b,s) for i,(a,b,s) in enumerate(rows))
    w=core.Map({x:'T' for x in names},roles,facts)
    laws=tuple(core.Law(f'L{i}',(f'r{i-1}',f'r{i-1}'),f'r{i}') for i in range(1,depth+1))
    return w,Query('a',f'r{depth}'),laws


def unrolled_size(result,cap=10**9):
    # Count proof tree occurrences without constructing an exponential tree.
    sizes={}
    for n in result.nodes:
        sizes[n.id]=min(cap,1+sum(sizes[x] for x in n.children)+(sizes[n.observed_guard] if n.observed_guard else 0))
    return min(cap,sum(sizes[v.proof_node] for v in result.values))


def flatten_diagnostic(world,query,laws,cap):
    """Restricted pure unguarded single-rule role expansion, no law proof.

    Counts explicit expansion and observed transitions under same logical cap;
    it cannot qualify nested law provenance/competing alternatives. Only used
    on scaling fixtures whose intensional roles have no observed rows.
    """
    rules={l.head:l.path for l in laws};stack=[query.predicate];work=0;frontier={query.subject};cache={}
    def pay(n=1):
        nonlocal work
        if work+n>cap:return False
        work+=n;return True
    while stack:
        if not pay():return False,work,set()
        p=stack.pop()
        if p in rules:
            if not pay(len(rules[p])):return False,work,set()
            stack.extend(reversed(rules[p]));continue
        nxt=set()
        for a in sorted(frontier):
            if not pay():return False,work,set()
            key=a,p
            if key not in cache:
                if not pay():return False,work,set()
                rows=world.lookup(SCOPE,a,p)
                if not pay(len(rows)):return False,work,set()
                cache[key]=tuple(f.obj for f in rows)
            if not pay(len(cache[key])):return False,work,set()
            nxt.update(cache[key])
        frontier=nxt
        if not frontier:break
    return True,work,frontier


def run(core):
    cases=named(core)+[(f'random-{i}',*random_case(core,121100+i)) for i in range(256)]
    counts=Counter();mismatch=[];oracle_bound=0;named_results={};witness_checks=0
    for name,w,q,laws in cases:
        before=w.version;before_count=len(w.facts);expect=oracle(w,q,laws)
        if expect[0]=='oracle_bound':oracle_bound+=1;continue
        a=run_one(w,q,laws,True);b=run_one(w,q,laws,False)
        for r in (a,b):
            counts[(expect[0],r.status)]+=1
            if actual(r)!=expect:mismatch.append((name,r.memoize,expect,actual(r),r.reason))
            if r.status in ('fact','conditional_derived'):
                witness_checks+=1
                assert verify_nested_replay(w,r,laws,budget=FULL)
        assert w.version==before and len(w.facts)==before_count
        if not name.startswith('random-'):
            named_results[name]={'oracle':expect[0],'nested':a.status,'reason':a.reason,'values':len(a.values),
                                 'observed_nodes':sum(n.kind=='observed' for n in a.nodes),
                                 'conditional_nodes':sum(n.kind=='conditional_law' for n in a.nodes)}
    scaling={}
    for depth,width,seed in product((1,2,4,6,8,10),(1,4),(121401,121409)):
        w,q,laws=scaling_world(core,depth,width,seed)
        # At high branching the brute oracle may deliberately hit its path
        # bound; fixture leaves all self-loops and outputs computed by a flat
        # bounded diagnostic, while exact memo/static comparisons retain caps.
        expect=oracle(w,q,laws)
        a=run_one(w,q,laws,True);b=run_one(w,q,laws,False)
        if expect[0]!='oracle_bound':assert actual(a)==expect
        assert a.status=='conditional_derived'
        if b.complete:assert actual(b)==actual(a)
        # Equal fixed logical-work caps, not selected from candidate outcomes.
        rows=[]
        for cap in (128,512,2048,8192):
            budget=NestedBudget(max_work_units=cap,max_law_depth=16,max_slots=2048,max_rows=4096,max_edges=4096,max_nodes=2048,max_proof_nodes=4096,max_relation_states=500000,max_frontier=2048)
            x=run_one(w,q,laws,True,budget);y=run_one(w,q,laws,False,budget)
            for z in (x,y):
                if z.complete:assert actual(z)==actual(a)
            flat,fw,fvalues=flatten_diagnostic(w,q,laws,cap)
            if flat:assert fvalues=={v.object for v in a.values}
            rows.append({'cap':cap,'memo_status':x.status,'static_status':y.status,'memo_work':x.work,'static_work':y.work,'flat_leaf_only_complete':flat,'flat_work':fw})
        scaling[f'{depth}-{width}-{seed}']={'memo_work':a.work,'static_work':b.work,'static_status':b.status,'memo_hits':a.memo_hits,
            'memo_relation_states':a.relation_states,'static_relation_states':b.relation_states,'dag_nodes':len(a.nodes),'unrolled_tree_occurrences':unrolled_size(a),
            'oracle_status':expect[0],'equal_cap_rows':rows}
    # Ordinary HKB inspection of only the outer law has no observed mid
    # relation. Nested conditional proof is separate, never inserted into Map.
    _,w,q,laws=named(core)[0];full=run_one(w,q,laws,True)
    ordinary=core.read(w,(laws[1],),SCOPE,'a')
    assert ordinary.status=='unknown' and not w.lookup(SCOPE,'a','mid') and not w.lookup(SCOPE,'a','h')
    witness_check=verify_nested_witnesses(w,full,laws,owner=OWNER,verification_budget=VERIFY)
    assert witness_check.ok and not witness_check.completeness_verified
    from dataclasses import replace
    for cap in range(witness_check.work):
        assert not verify_nested_witnesses(w,full,laws,owner=OWNER,verification_budget=replace(VERIFY,max_work_units=cap)).ok
    assert verify_nested_witnesses(w,full,laws,owner=OWNER,verification_budget=replace(VERIFY,max_work_units=witness_check.work)).ok
    # Hard cap, current generation and conflicting leaf row closure controls.
    for cap in range(full.work):
        z=run_one(w,q,laws,True,NestedBudget(max_work_units=cap))
        assert not z.values and not z.complete
    assert run_one(w,q,laws,True,NestedBudget(max_work_units=full.work)).status=='conditional_derived'
    revised=w.revise(retract=('r0',))
    stale=nested_reason(revised,q,laws,owner=OWNER,context=SCOPE,expected_generation=w.version,expected_scope_version=w.scope_versions[SCOPE],budget=FULL)
    assert stale.status=='refused' and stale.reason=='stale_owner_generation_scope'
    _,conf,q,claws=next(row for row in named(core) if row[0]=='observed_intermediate_conflict')
    truncated=run_one(conf,q,claws,True,NestedBudget(max_rows=0))
    assert truncated.status=='hypothesis' and not truncated.values
    return {'hkb_blob_git_sha1':PIN,'oracle_worlds':len(cases),'oracle_bound_retained':oracle_bound,
            'oracle_comparisons':2*(len(cases)-oracle_bound),'status_pairs':{f'{a}->{b}':n for (a,b),n in sorted(counts.items())},
            'mismatches':mismatch,'actual_witness_verifications':witness_checks,'named_cases':named_results,'scaling':scaling,
            'ordinary_outer_hkb_status':ordinary.status,'ordinary_outer_hkb_no_inserted_mid_or_head':True,
            'witness_verify_boundary':{'exact':witness_check.work,'all_lower_refused':witness_check.work},
            'budget_boundary':{'exact':full.work,'all_lower_no_qualified_values':full.work},'stale_refused':True,'truncated_conflict_no_value':True,
            'scope':'actual pinned HKB synthetic facts; independent finite bottom-up closure oracle; nested Law DAG conditional only, no HKB support/fact promotion, no native execution; flattened control leaf reachability only'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['mismatches']:raise SystemExit(1)

if __name__=='__main__':main()
