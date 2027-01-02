"""Fresh actual-HKB shared nested law-prefix cache vs strong memo-only control."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .benchmark_nested_reasoning import FULL,VERIFY,SCOPE,oracle,actual,unrolled_size
from .nested_reasoning import (NestedBudget,nested_reason,verify_nested_witnesses,
                               verify_nested_replay)
from .proofs import Query


def fixture(core,width,count,seed,regime):
    rng=random.Random(seed)
    names=('a',*(f'n{i:03d}' for i in range(width-1)))
    types={x:'T' for x in (*names,'yes','no','out0','out1')}
    common=('p0','p1','p2','m0','m1','m2','g','h')
    suffix=tuple(f'end{i:02d}' for i in range(count))
    first=tuple(f'first{i:02d}' for i in range(count)) if regime=='disjoint' else ()
    roles=tuple(core.Role(p,'T','T',p=='g' or p=='h' and regime=='conflicting') for p in (*common,*suffix,*first))
    rows=[]
    def add(a,p,b):rows.append((a,p,b,f's{rng.randrange(8)}'))
    for p in ('p0','p1','p2',*first):
        for a in names:
            targets={a,*rng.sample(names,rng.randint(1,min(3,width)))}
            for b in sorted(targets):add(a,p,b)
    for i,p in enumerate(suffix):
        for a in names:
            add(a,p,'out1' if regime=='conflicting' and i==count-1 else 'out0')
    if regime=='guarded':add('a','g','yes')
    laws=[core.Law('inner0',('p0','p1'),'m0'),core.Law('inner1',('m0','p2'),'m1'),core.Law('inner2',('m1','p0'),'m2')]
    for i,p in enumerate(suffix):
        body=(first[i],'m1','m2',p) if regime=='disjoint' else ('m0','m1','m2',p)
        guard=('g','yes' if i%2==0 else 'no') if regime=='guarded' else None
        laws.append(core.Law(f'outer{i:02d}',body,'h',guard=guard))
    facts=tuple(core.Fact(f'r{i:05d}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(rows))
    return core.Map(types,roles,facts),Query('a','h'),tuple(laws)


def run_one(w,q,laws,mode,budget=FULL):
    r=nested_reason(w,q,laws,owner=OWNER,context=SCOPE,expected_generation=w.version,
                    expected_scope_version=w.scope_versions[SCOPE],budget=budget,
                    memoize=True,shared_prefix=mode)
    assert r.work<=budget.max_work_units and not r.execution_permitted and not r.write_permitted
    if r.status in ('fact','conditional_derived'):
        v=verify_nested_witnesses(w,r,laws,owner=OWNER,verification_budget=VERIFY)
        assert v.ok and not v.completeness_verified
    return r


def run(core):
    fresh=[];mismatches=[];exact=0;oracle_bound=0;witness_verifications=0
    for case in range(128):
        regime=('shared','disjoint','guarded','conflicting')[case%4]
        w,q,laws=fixture(core,3+case%4,2+case%5,122100+case,regime)
        expect=oracle(w,q,laws)
        if expect[0]=='oracle_bound':oracle_bound+=1;continue
        a=run_one(w,q,laws,False);b=run_one(w,q,laws,True)
        if actual(a)!=expect or actual(b)!=expect:mismatches.append((case,regime,expect,actual(a),actual(b)))
        else:exact+=2
        assert actual(a)==actual(b)
        if a.complete and a.status in ('fact','conditional_derived'):
            assert a.values==b.values and a.nodes==b.nodes
            assert verify_nested_replay(w,a,laws,budget=FULL) and verify_nested_replay(w,b,laws,budget=FULL)
            witness_verifications+=2
        fresh.append((regime,a.work,b.work,a.status,b.prefix_hits))
    scaling={}
    for regime,width,count,seed in product(('shared','disjoint','guarded','conflicting'),(4,12,24),(4,8,16),(122301,122309)):
        w,q,laws=fixture(core,width,count,seed,regime)
        a=run_one(w,q,laws,False);b=run_one(w,q,laws,True)
        assert actual(a)==actual(b)
        if a.complete and a.status in ('fact','conditional_derived'):assert a.values==b.values and a.nodes==b.nodes
        if a.status not in ('conditional_derived','refused'):
            # Preserve structural/output-budget refusals instead of silently
            # replacing hard cases. Equal caps still evaluated below.
            pass
        cap_rows=[]
        for cap in (512,2048,8192,32768):
            budget=NestedBudget(max_work_units=cap,max_law_depth=16,max_slots=2048,max_rows=4096,max_edges=4096,max_nodes=2048,max_proof_nodes=4096,max_relation_states=500000,max_frontier=2048)
            aa=run_one(w,q,laws,False,budget);bb=run_one(w,q,laws,True,budget)
            for z in (aa,bb):
                if z.status in ('conditional_derived','fact') and z.complete:assert actual(z)==actual(a)
            cap_rows.append({'cap':cap,'memo_status':aa.status,'prefix_status':bb.status,'memo_work':aa.work,'prefix_work':bb.work,'prefix_hits':bb.prefix_hits})
        # Separate current witness and exact replay work; not silently free
        # transport-grade acceptance. These do not change local proof status.
        verification={};replay={}
        if a.status in ('conditional_derived','fact'):
            for m,r in (('memo',a),('prefix',b)):
                x=verify_nested_witnesses(w,r,laws,owner=OWNER,verification_budget=VERIFY);assert x.ok
                y=run_one(w,q,laws,m=='prefix');assert y==r
                verification[m]=x.work;replay[m]=y.work
        scaling[f'{regime}-{width}-{count}-{seed}']={'memo_work':a.work,'prefix_work':b.work,'memo_status':a.status,'prefix_status':b.status,'prefix_hits':b.prefix_hits,
            'memo_relation_states':a.relation_states,'prefix_relation_states':b.relation_states,'dag_nodes':len(a.nodes),
            'witness_verify_work':verification,'replay_work':replay,'equal_caps':cap_rows}
    return {'hkb_blob_git_sha1':PIN,'fresh_oracle_worlds':128,'oracle_bound_retained':oracle_bound,'oracle_exact_comparisons':exact,
            'mismatches':mismatches,'actual_witness_verifications':witness_verifications,'scaling':scaling,
            'scope':'actual pinned HKB synthetic facts, memo-only strong baseline vs exact query-local shared prefix; current witness/replay cost separate; no HKB support/fact promotion or native execution'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['mismatches']:raise SystemExit(1)

if __name__=='__main__':main()
