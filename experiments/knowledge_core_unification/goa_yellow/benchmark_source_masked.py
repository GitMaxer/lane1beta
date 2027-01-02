"""Fresh actual-HKB masked provenance ablation and structural scaling."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import random

from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .benchmark_source_support import (BASE,SCOPE,expected,actual,check_witness,
                                        named,random_world,view_for,scale_world)
from .proofs import Query
from .source_support import support_hkb

MODES={'scalar':(False,False,False),'complement_scalar':(False,True,False),
       'bitset_rerun':(True,False,False),'bitset_masked':(True,False,True),
       'complement_bitset_rerun':(True,True,False),'complement_bitset_masked':(True,True,True)}


def trial(world,laws,v,mode,budget=500000):
    bits,comp,masked=MODES[mode]
    r=support_hkb(world,v,Query('a','h'),laws,owner=OWNER,
                  verification_budget=BASE,extension_budget=BASE,budget=budget,
                  bitset=bits,complement=comp,backpointers=masked)
    assert r.work<=budget and not r.execution_permitted
    if r.complete:
        for value in r.values:check_witness(world,laws,value)
    return r


def many_output_world(core,n,fraction,seed):
    rng=random.Random(seed)
    roots=max(2,n//4)
    names={'a':'A'}
    names.update({f'b{i:04d}':'B' for i in range(roots)})
    names.update({f'c{i:04d}':'C' for i in range(n)})
    names.update({f'd{i:04d}':'D' for i in range(n)})
    roles=(core.Role('p','A','B',False),core.Role('q','B','C',False),
           core.Role('u','C','D',True),core.Role('h','A','D',False))
    triples=[]
    for i in range(roots):triples.append(('a','p',f'b{i:04d}','common'))
    for i in range(n):
        c=f'c{i:04d}';d=f'd{i:04d}';s=f's{i:04d}'
        # Shared convergent prefix with seed-random fanout, not merely labels.
        for j in rng.sample(range(roots),rng.randint(1,min(3,roots))):
            triples.append((f'b{j:04d}','q',c,'common'))
        triples.append((c,'u',d,s))
        if rng.random()<fraction:triples.append((c,'u',d,'alternate'))
        triples.append(('a','h',d,s))
    facts=tuple(core.Fact(f'r{i:05d}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(triples))
    return core.Map(names,roles,facts),(core.Law('law',('p','q','u'),'h'),)


def run(core):
    cases=named(core)+[(f'fresh-{i}',*random_world(core,99200+i)) for i in range(256)]
    mismatches=[];conservative=0;deferred=0;verified=0;structural=set()
    for name,w,laws in cases:
        structural.add(tuple((f.subject,f.role,f.obj) for f in w.facts))
        native=core.read(w,laws,SCOPE,'a',budget=20000);expect=expected(native)
        if expect[0]=='deferred':deferred+=1;continue
        v=view_for(w,laws);got=[]
        for mode in MODES:
            r=trial(w,laws,v,mode);value=actual(r);got.append(value)
            verified+=sum(x.witness is not None for x in r.values)
            if value!=expect:
                if native.status=='unknown' and value==('refused',{}) and r.base.reason and r.base.reason.final.reason=='conflicting_conclusion':conservative+=1
                else:mismatches.append((name,mode,expect,value))
        assert len({str(x) for x in got})==1
    scaling={}
    for n,fraction,seed in product((8,32,96,192),(0.,.2,.8,1.),(99471,99479)):
        w,laws=many_output_world(core,n,fraction,seed);native=core.read(w,laws,SCOPE,'a',budget=20000);expect=expected(native);v=view_for(w,laws)
        full={m:trial(w,laws,v,m) for m in MODES}
        assert all(actual(r)==expect for r in full.values())
        # One equal cap from the bitset rerun control; another from strong
        # complement scalar. Both fixed before observing candidate outputs.
        cap=full['bitset_rerun'].work-1
        cap_scalar=full['complement_scalar'].work-1
        tight={m:trial(w,laws,v,m,cap) for m in MODES}
        tight_scalar={m:trial(w,laws,v,m,cap_scalar) for m in MODES}
        for r in (*tight.values(),*tight_scalar.values()):
            if r.complete:assert actual(r)==expect
        scaling[f'{n}-{fraction}-{seed}']={'values':len(native.values),
            'supported_values':sum(x.status=='supported' for x in full['scalar'].values),
            'full_work':{m:r.work for m,r in full.items()},
            'support_work':{m:r.support_work for m,r in full.items()},
            'masked_witnesses':{m:r.backpointer_witnesses for m,r in full.items()},
            'history_fallbacks':{m:r.history_fallbacks for m,r in full.items()},
            'rerun_cap':cap,'rerun_cap_complete':{m:r.complete for m,r in tight.items()},
            'scalar_cap':cap_scalar,'scalar_cap_complete':{m:r.complete for m,r in tight_scalar.items()}}
    return {'hkb_blob_git_sha1':PIN,'fresh_oracle_worlds':len(cases),'unique_structural_sets':len(structural),
            'oracle_modes':len(MODES),'oracle_comparisons':(len(cases)-deferred)*len(MODES),
            'deferred_hkb_retained':deferred,'conservative_unknown_refusals':conservative,
            'other_mismatches':mismatches,'independent_receipt_witnesses_checked':verified,
            'scaling':scaling,'scope':'actual pinned HKB, synthetic randomized facts, conditional source-group support only; no verified-law promotion or native execution'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['other_mismatches']:raise SystemExit(1)

if __name__=='__main__':main()
