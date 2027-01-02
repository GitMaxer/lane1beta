"""Fresh actual-HKB exact source-blocker / inverse provenance ablation."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .benchmark_source_support import BASE,expected,actual,check_witness,named,random_world,view_for
from .benchmark_source_masked import many_output_world
from .proofs import Query
from .source_support import support_hkb

# bitset, complement, masked, inverse, necessary blockers
MODES={'complement_scalar':(False,True,False,False,False),
       'bitset_rerun':(True,False,False,False,False),
       'bitset_masked':(True,False,True,False,False),
       'bitset_inverse':(True,False,False,True,False),
       'blocker_scalar':(False,True,False,False,True),
       'blocker_masked':(True,False,True,False,True),
       'blocker_inverse':(True,False,False,True,True)}


def trial(world,laws,v,mode,budget=500000):
    bits,comp,masked,inverse,blockers=MODES[mode]
    r=support_hkb(world,v,Query('a','h'),laws,owner=OWNER,
                  verification_budget=BASE,extension_budget=BASE,budget=budget,
                  bitset=bits,complement=comp,backpointers=masked,inverse=inverse,blockers=blockers)
    assert r.work<=budget and not r.execution_permitted
    if r.complete:
        for value in r.values:check_witness(world,laws,value)
    return r


def run(core):
    cases=named(core)+[(f'fresh-{i}',*random_world(core,99600+i)) for i in range(256)]
    mismatch=[];conservative=0;deferred=0;witnesses=0;blocked=0;structures=set()
    for name,w,laws in cases:
        structures.add(tuple((f.subject,f.role,f.obj) for f in w.facts))
        native=core.read(w,laws,'scope','a',budget=20000);expect=expected(native)
        if expect[0]=='deferred':deferred+=1;continue
        v=view_for(w,laws);got=[]
        for mode in MODES:
            r=trial(w,laws,v,mode);value=actual(r);got.append(value)
            witnesses+=sum(x.witness is not None for x in r.values);blocked+=r.blocked_candidates
            if value!=expect:
                if native.status=='unknown' and value==('refused',{}) and r.base.reason and r.base.reason.final.reason=='conflicting_conclusion':conservative+=1
                else:mismatch.append((name,mode,expect,value))
        assert len({str(x) for x in got})==1
    scaling={};scale_witnesses=0
    for n,fraction,seed in product((8,32,96,192),(0.,.2,.8,1.),(99901,99907)):
        w,laws=many_output_world(core,n,fraction,seed);native=core.read(w,laws,'scope','a',budget=20000);expect=expected(native);v=view_for(w,laws)
        full={m:trial(w,laws,v,m) for m in MODES};assert all(actual(r)==expect for r in full.values())
        cap=full['bitset_masked'].work-1
        tight={m:trial(w,laws,v,m,cap) for m in MODES}
        for r in (*full.values(),*tight.values()):
            if r.complete:
                assert actual(r)==expect
                scale_witnesses+=sum(x.witness is not None for x in r.values)
        scaling[f'{n}-{fraction}-{seed}']={'values':len(native.values),'supported_values':sum(x.status=='supported' for x in full['complement_scalar'].values),
            'full_work':{m:r.work for m,r in full.items()},'support_work':{m:r.support_work for m,r in full.items()},
            'blocked_candidates':{m:r.blocked_candidates for m,r in full.items()},'blocker_work':{m:r.blocker_work for m,r in full.items()},
            'inverse_witnesses':{m:r.inverse_witnesses for m,r in full.items()},'masked_witnesses':{m:r.backpointer_witnesses for m,r in full.items()},
            'masked_control_cap':cap,'tight_complete':{m:r.complete for m,r in tight.items()}}
    return {'hkb_blob_git_sha1':PIN,'fresh_oracle_worlds':len(cases),'unique_structural_sets':len(structures),
            'oracle_modes':len(MODES),'oracle_comparisons':(len(cases)-deferred)*len(MODES),'deferred_hkb_retained':deferred,
            'conservative_unknown_refusals':conservative,'other_mismatches':mismatch,
            'oracle_independent_receipts_checked':witnesses,'oracle_blocked_candidate_occurrences':blocked,
            'scaling_independent_receipts_checked':scale_witnesses,'scaling':scaling,
            'scope':'actual pinned HKB synthetic facts; necessary source blockers remove only impossible candidates; all surviving positive support still actual witness; no HKB/native authorization'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['other_mismatches']:raise SystemExit(1)

if __name__=='__main__':main()
