"""Fresh 2x2 causal operator ablation over actual HKB, equal pooled work.

A: verified functional value reuse + bounded selection reserve.
B: exact targeted retry only on actually skipped atomic guard posting.
No parameters fitted on these structurally randomized held worlds.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import median

from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .benchmark_recurrent_pooled import BASE,BUDGETS,SCOPE,arm,oracle
from .benchmark_guard_retry import randomized_fixture,FAMILIES,WIDTHS
from .benchmark_guard_plan import classify_guard
from .guard_plan import guarded_reason_hkb
from .proofs import Query

SEEDS=(97111,97117,97123)
MODES={'00_guard_v1':(False,0.),'10_cache_only':(True,0.),
       '01_retry_only':(False,.35),'11_combined':(True,.35)}


def run(core):
    all_modes=(*MODES,'static_minimal')
    def counters():return {m:{'correct':0,'abstain':0,'unsafe':0,'work':0,'attempts':0,'retry_verified':0} for m in all_modes}
    total=counters();by_family={f:counters() for f in FAMILIES};by_budget={str(b):counters() for b in BUDGETS}
    full={f:{m:[] for m in all_modes} for f in FAMILIES};unsafe=[];structures=set()
    paired={m:{'combined_only':0,'control_only':0,'both':0,'neither':0} for m in all_modes if m!='11_combined'}
    for f,width,seed in product(FAMILIES,WIDTHS,SEEDS):
        world,laws,force=randomized_fixture(core,f,width,seed)
        structures.add(tuple((r.subject,r.role,r.obj) for r in world.facts))
        expected=oracle(core,world,laws)
        for cap in BUDGETS:
            got={}
            for m in all_modes:
                if m=='static_minimal':
                    ans,work,_,stop=arm(world,laws,force,m,cap,.4);verified=0
                else:
                    cache,retry=MODES[m]
                    x=guarded_reason_hkb(world,Query('a','h'),laws,owner=OWNER,context=SCOPE,
                                         budget=cap,extraction_budget=BASE,verification_budget=BASE,
                                         extraction_fraction=.4,cache_guard_value=cache,retry_fraction=retry)
                    ans=classify_guard(x);work=x.work;stop=x.status;verified=int(x.retry_status=='extended_verified')
                    assert not retry or x.retry_fraction==retry
                    assert x.cache_guard_value==cache
                    if not retry: assert x.retry_status=='not_requested'
                assert work<=cap
                correct=ans==expected;abstain=ans[0]=='abstain';bad=not correct and not abstain;got[m]=correct
                if bad:unsafe.append((f,width,seed,cap,m,ans,expected,stop))
                for d in (total[m],by_family[f][m],by_budget[str(cap)][m]):
                    d['correct']+=correct;d['abstain']+=abstain;d['unsafe']+=bad;d['work']+=work;d['attempts']+=1;d['retry_verified']+=verified
                if cap==BUDGETS[-1] and correct:full[f][m].append(work)
            for m,d in paired.items():
                a,b=got['11_combined'],got[m];d['both' if a and b else 'combined_only' if a else 'control_only' if b else 'neither']+=1
    q={m:total[m]['correct'] for m in MODES}
    return {'hkb_blob_git_sha1':PIN,'held_seeds':SEEDS,'budgets':BUDGETS,
            'unique_structural_triple_sets':len(structures),'held_worlds':len(SEEDS)*len(FAMILIES)*len(WIDTHS),
            'fixed_extraction_fraction':.4,'fixed_retry_fraction':.35,'total':total,
            'by_family':by_family,'by_budget':by_budget,'paired_combined_vs':paired,
            'factorial_quality_interaction':q['11_combined']-q['10_cache_only']-q['01_retry_only']+q['00_guard_v1'],
            'full_budget_median_work':{f:{m:median(v) if v else None for m,v in d.items()} for f,d in full.items()},
            'unsafe_discrepancies':unsafe,'scope':'actual pinned HKB, structurally randomized synthetic facts; detached operator control, no learned law or native efficacy'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['unsafe_discrepancies']:raise SystemExit(1)

if __name__=='__main__':main()
