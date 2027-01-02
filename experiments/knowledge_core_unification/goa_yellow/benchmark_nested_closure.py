"""Fresh actual HKB current semantic closure vs strong exact replay.

Warm issued catalog, same route, raw selection verification and materialize.
Current witness validation counted exactly once in both arms. Frozen cap grid.
"""
from collections import Counter
import json
from itertools import product
from pathlib import Path
from statistics import median
import os
from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .benchmark_nested_reasoning import FULL,VERIFY,SCOPE,oracle,actual,random_case,named
from .benchmark_nested_catalog_prefix import CB,augmented
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .qualified_catalog_read import read_qualified_catalog
from .nested_reasoning import nested_reason,verify_nested_witnesses
from .nested_closure_verifier import verify_nested_closure
from .proofs import Query

CAPS=(512,2048,8192,32768,131072)
V2=os.environ.get('GOA_CLOSURE_V2')=='1'
SEEDS=(124071,124079,124087) if V2 else (124011,124019,124027)
MODES=('exact_replay','semantic_closure','semantic_trie') if V2 else ('exact_replay','semantic_closure')

def run(h):
    binding=bind_hkb_read(h.read);rows=[];cold=0;mismatch=[]
    for regime,width,count,noise,seed in product(('shared','disjoint','guarded','conflicting'),(4,12,24),(4,12),(0,128),SEEDS):
        w,q,laws,relevant=augmented(h,regime,width,count,seed,noise)
        expected=oracle(w,q,relevant)
        pin,pinwork=caller_catalog_pin(binding,w,laws,owner=OWNER,context=SCOPE,budget=CB)
        issue=issue_law_catalog(binding,w,laws,pin,CB);assert issue.catalog is not None
        cold+=pinwork+issue.work_units
        out={}
        for cap in CAPS:
            for mode in MODES:
                r=read_qualified_catalog(w,q,binding=binding,catalog=issue.catalog,pin=pin,laws=laws,total_work_units=cap,
                    catalog_budget=CB,nested_budget=FULL,verification_budget=VERIFY,shared_prefix=True,qualification=mode)
                assert r.work_units<=cap and not r.execution_permitted and not r.write_permitted
                if r.status in ('conditional_derived','fact'):
                    if (r.status,{v.object:v.status for v in r.qualified_values})!=expected:
                        mismatch.append((regime,width,count,noise,seed,mode,cap,r.status,expected))
                    if mode!='exact_replay':assert r.semantic_verification.ok and not r.replay_verified
                else:assert not r.qualified_values
                out[(cap,mode)]=(r.status,r.work_units,r.witness_work,r.replay_work,r.closure_work)
        rows.append((regime,width,count,noise,seed,expected[0],out))
    # Independent random actual-world check includes factor types, missing
    # guards, unknowns, conflicts and functional vs set-valued head roles.
    randomly=Counter()
    for seed in (range(124701,124861) if V2 else range(124501,124661)):
        w,q,laws=random_case(h,seed)
        expected=oracle(w,q,laws);r=nested_reason(w,q,laws,owner=OWNER,context=SCOPE,
              expected_generation=w.version,expected_scope_version=w.scope_versions[SCOPE],budget=FULL,shared_prefix=True)
        if expected[0]=='oracle_bound':randomly['oracle_bound']+=1;continue
        if actual(r)!=expected:mismatch.append(('random_oracle',seed,actual(r),expected))
        verified=verify_nested_closure(w,r,laws,owner=OWNER,total_budget=FULL.max_work_units,
                                      verification_budget=VERIFY,closure_budget=FULL,method='trie' if V2 else 'set_reference')
        want=r.status in ('fact','conditional_derived','unknown') and r.complete
        if verified.ok!=want:mismatch.append(('random_verifier',seed,r.status,verified.reason))
        randomly['attempted']+=1;randomly['verified']+=verified.ok;randomly['refused']+=not verified.ok
    def sums(rows):
        result={}
        for cap in CAPS:
            vals={}
            for mode in MODES:
                xs=[row[-1][cap,mode] for row in rows]
                vals[mode]={'qualified':sum(x[0] in ('fact','conditional_derived') for x in xs),
                             'work':sum(x[1] for x in xs),'witness':sum(x[2] for x in xs),
                             'replay':sum(x[3] for x in xs),'closure':sum(x[4] for x in xs),
                             'attempts':len(xs)}
            result[str(cap)]=vals
        return result
    paired={}
    for regime in ('shared','disjoint','guarded','conflicting'):
        rr=[r for r in rows if r[0]==regime]
        good=[r for r in rr if r[-1][CAPS[-1],MODES[0]][0] in ('fact','conditional_derived') and r[-1][CAPS[-1],MODES[-1]][0] in ('fact','conditional_derived')]
        paired[regime]={'summary':sums(rr),'paired_qualified':len(good),
              'median_work_ratio':median(r[-1][CAPS[-1],MODES[-1]][1]/r[-1][CAPS[-1],MODES[0]][1] for r in good) if good else None,
              'semantic_wins':sum(r[-1][CAPS[-1],MODES[-1]][1]<r[-1][CAPS[-1],MODES[0]][1] for r in good)}
    return {'hkb_blob_git_sha1':PIN,'caps':CAPS,'seeds':SEEDS,'worlds':len(rows),'total_attempts':len(rows)*len(CAPS)*len(MODES),
            'catalog_issue_and_pin_work':cold,'summary':sums(rows),'per_regime':paired,'random_actual':dict(randomly),'mismatches':mismatch,
            'scope':'actual pinned synthetic HKB, explicit caller catalog warm read + raw selection + current witness + same-cap semantic closure or exact replay; detached no native or truth writes'}

if __name__=='__main__':
    data=run(load_core(os.environ['GOA_HKB_CORE_PATH']))
    print(json.dumps(data,indent=2,sort_keys=True))
    if data['mismatches']:raise SystemExit(1)
