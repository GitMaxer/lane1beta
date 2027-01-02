"""Joint complete law selection + nested proof + independent acceptance cost.

Actual pinned HKB binding, explicit complete caller catalog. Warm catalog
issue is charged separately; independent full selection scan, current leaf
DAG witness verification, and exact nested replay are all measured, not free.
No runtime or transport activation; positive qualification here is detached.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import median

from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .benchmark_nested_reasoning import FULL,VERIFY,SCOPE,oracle,actual
from .benchmark_nested_prefix import fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import (CatalogBudget,caller_catalog_pin,issue_law_catalog,
                          nested_from_catalog,verify_selection_scan)
from .nested_reasoning import nested_reason,verify_nested_witnesses
from .proofs import Query

CB=CatalogBudget(max_work_units=1_000_000,max_catalog_laws=1024,max_selected_laws=32,max_dependency_roles=1024,max_dependency_depth=16)
CAPS=(8192,32768,131072)


def augmented(core,regime,width,count,seed,noise):
    w,q,laws=fixture(core,width,count,seed,regime)
    roles=list(w.roles);extra=[]
    for i in range(noise):
        leaf=f'irrelevant_leaf{i:04d}';head=f'irrelevant_head{i:04d}'
        roles.extend((core.Role(leaf,'T','T'),core.Role(head,'T','T')))
        extra.append(core.Law(f'noise{i:04d}',(leaf,),head,
                              fit_versions=((SCOPE,'unrelated-stale'),) if i==0 else ()))
    if noise:
        roles.extend((core.Role('unrelated_cycle_a','T','T'),core.Role('unrelated_cycle_b','T','T')))
        extra.extend((core.Law('unrelated_cycle1',('unrelated_cycle_b',),'unrelated_cycle_a'),
                      core.Law('unrelated_cycle2',('unrelated_cycle_a',),'unrelated_cycle_b')))
    return core.Map(dict(w.entities),tuple(roles),w.facts),q,tuple((*laws,*extra)),tuple(laws)


def evaluate(binding,world,catalog,pin,laws,query,mode,total_cap):
    route=nested_from_catalog(catalog,world,pin,query,total_work_units=total_cap,
                              catalog_budget=CB,nested_budget=FULL,memoize=True,shared_prefix=mode)
    work=route.work_units
    if work>total_cap:raise AssertionError('route overspent')
    local=route.nested
    if local is None:
        return {'local_status':route.status,'read_work':work,'selection_work':route.selection.work_units,
                'proof_work':0,'accepted':False,'acceptance_status':'no_local_result','acceptance_work':0,
                'total_work':work,'selection_verify_work':0,'replay_materialize_work':0,'witness_verify_work':0,'replay_work':0},route
    if local.status not in ('conditional_derived','fact') or not local.complete:
        return {'local_status':local.status,'read_work':work,'selection_work':route.selection.work_units,
                'proof_work':local.work,'accepted':False,'acceptance_status':'not_positive_complete',
                'acceptance_work':0,'total_work':work,'selection_verify_work':0,'replay_materialize_work':0,'witness_verify_work':0,'replay_work':0},route
    # Independent raw complete-catalog scan, then actual current proof leaves,
    # then exact replay with same declaration/selection pins. Each receives
    # only the actual remaining total budget. A local positive may fail the
    # stricter acceptance cap; no positive authority is granted here.
    selection=verify_selection_scan(binding,world,laws,pin,route.selection,expected_predicate=query.predicate,
                                    budget=replace(CB,max_work_units=min(CB.max_work_units,total_cap-work)))
    sv=selection.work_units;work+=sv;mw=wv=rv=0;ok=False;status='selection_'+selection.reason
    if selection.ok:
        reserve=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                      for d in route.selection.declarations)+len(route.selection.dependency_roles)
        if reserve>total_cap-work:
            status='replay_materialization_work_limit'
        else:
            mw=reserve;work+=mw
            selected=route.selection.materialize(binding)
            check=verify_nested_witnesses(world,local,selected,owner=OWNER,
                                          verification_budget=replace(VERIFY,max_work_units=min(VERIFY.max_work_units,total_cap-work)))
            wv=check.work;work+=wv;status='witness_'+check.reason
            if check.ok:
                replay=nested_reason(world,query,selected,owner=OWNER,context=pin.context,
                                     expected_generation=pin.generation,expected_scope_version=pin.scope_version,
                                     expected_law_digest=route.selection.law_digest,selection_digest=route.selection.selection_digest,
                                     budget=replace(FULL,max_work_units=min(FULL.max_work_units,total_cap-work)),
                                     memoize=True,shared_prefix=mode)
                rv=replay.work;work+=rv
                ok=replay==local
                status='detached_replay_verified' if ok else 'replay_'+replay.reason
    assert work<=total_cap
    return {'local_status':local.status,'read_work':route.work_units,'selection_work':route.selection.work_units,
            'proof_work':local.work,'accepted':ok,'acceptance_status':status,'acceptance_work':sv+mw+wv+rv,
            'total_work':work,'selection_verify_work':sv,'replay_materialize_work':mw,'witness_verify_work':wv,'replay_work':rv},route


def run(core):
    binding=bind_hkb_read(core.read);cases={};mismatch=[];counts=Counter();catalog_issue_work=0
    for regime,width,count,noise,seed in product(('shared','disjoint','guarded','conflicting'),(8,16),(8,16),(0,64,256),(123101,123109)):
        world,_,all_laws,relevant=augmented(core,regime,width,count,seed,noise)
        pin,pinwork=caller_catalog_pin(binding,world,all_laws,owner=OWNER,context=SCOPE,budget=CB)
        issued=issue_law_catalog(binding,world,all_laws,pin,CB)
        assert issued.catalog is not None
        issue=pinwork+issued.work_units;catalog_issue_work+=issue
        # Two actual differentSubjects share the same catalog; issuance
        # amortization is explicit, never silently excluded from fresh cost.
        for subject in ('a','n001'):
            query=Query(subject,'h');key=f'{regime}-{width}-{count}-{noise}-{seed}-{subject}'
            expect=oracle(world,query,relevant)
            if expect[0]=='oracle_bound':counts['oracle_bound']+=1
            full={};caps={}
            for mode,name in ((False,'memo'),(True,'prefix')):
                data,r=evaluate(binding,world,issued.catalog,pin,all_laws,query,mode,500000)
                full[name]=data
                if r.nested is not None and expect[0]!='oracle_bound' and actual(r.nested)!=expect:
                    mismatch.append((key,name,expect,actual(r.nested),r.reason))
                if r.selection.complete:
                    selected=r.selection.materialize(binding)
                    assert {l.key for l in selected}=={l.key for l in relevant}
                    assert r.nested is None or r.nested.expected_law_digest==r.selection.law_digest
                if data['local_status'] in ('fact','conditional_derived'):
                    assert data['accepted']
            for cap in CAPS:
                row={}
                for mode,name in ((False,'memo'),(True,'prefix')):
                    data,r=evaluate(binding,world,issued.catalog,pin,all_laws,query,mode,cap)
                    if data['accepted'] and expect[0]!='oracle_bound':assert actual(r.nested)==expect
                    row[name]=data
                caps[str(cap)]=row
            cases[key]={'expected':expect[0],'fresh_pin_issue_work':issue,'full':full,'caps':caps}
    return {'hkb_blob_git_sha1':PIN,'catalog_worlds':len(cases)//2,'actual_queries':len(cases),'two_queries_per_catalog':True,
            'fresh_catalog_pin_issue_work_sum':catalog_issue_work,'equal_total_caps':CAPS,'oracle_bound_retained':counts['oracle_bound'],
            'cases':cases,'mismatches':mismatch,'scope':'complete caller law catalog binding, actual pinned HKB synthetic facts, nested conditional proof + independent complete-selection/witness + current replay cost; no HKB support/fact promotion or native execution'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    # Keep large per-case compact metrics in file only; stdout summary.
    print(json.dumps({k:v for k,v in r.items() if k!='cases'},indent=2))
    if r['mismatches']:raise SystemExit(1)

if __name__=='__main__':main()
