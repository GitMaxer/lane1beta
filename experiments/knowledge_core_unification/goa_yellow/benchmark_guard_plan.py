"""Prospective guard-first routing vs strongest static and fixed exact-slot plan.

Fresh calibration 94103/94109 and held 94121/94129/94133. Same HKB Map,
laws, query and pooled ceiling for every arm. Includes inactive/active,
missing, contradictory, stale, and heavily corroborated guards. No native.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import median

from .benchmark_proofs_hkb import load_core, OWNER, PIN
from .benchmark_recurrent_pooled import (BASE, BUDGETS, SPLITS, SCOPE, arm,
                                         classify, fixture, oracle)
from .guard_plan import guarded_reason_hkb
from .proofs import Query

CAL=(94103,94109)
HELD=(94121,94129,94133)
WIDTHS=(4,16,48)
FAMILIES=('inactive_large','active_large','missing_guard','conflict_guard',
          'stale_inactive','both_active','heavy_guard','unguarded','direct')
MODES=('static_minimal','fixed_targeted','recurrent','guard_first')


def guard_fixture(core,family,width,seed):
    if family in ('unguarded','direct'):
        return fixture(core,'chain' if family=='unguarded' else 'direct',width,seed)
    w,laws,force=fixture(core,'guarded_distractor',width,seed)
    guard_ids=tuple(f.key for f in w.lookup(SCOPE,'a','g'))
    if family=='active_large':
        w=w.revise(retract=guard_ids,add=(core.Fact('guard-no',SCOPE,'a','g','no','new'),))
    elif family=='missing_guard':w=w.revise(retract=guard_ids)
    elif family=='conflict_guard':w=w.revise(add=(core.Fact('guard-conflict',SCOPE,'a','g','no','new'),))
    elif family=='stale_inactive':
        laws=tuple(core.Law(l.key,l.path,l.head,l.guard,l.sources,((SCOPE,'stale-version'),) if l.key=='inactive' else l.fit_versions) for l in laws)
    elif family=='both_active':
        laws=tuple(core.Law(l.key,l.path,l.head,('g','yes'),l.sources,l.fit_versions) for l in laws)
    elif family=='heavy_guard':
        w=w.revise(add=tuple(core.Fact(f'guard-extra{i:03d}',SCOPE,'a','g','yes',f'group{i}') for i in range(16)))
    return w,laws,force


def classify_guard(result):
    if result.status=='refused_stale_law':return 'refused',()
    return classify(result.reason) if result.reason is not None else ('abstain',())


def evaluate(world,laws,force,mode,cap,split):
    if mode!='guard_first':
        ans,work,_,stop=arm(world,laws,force,mode,cap,split)
        return ans,work,stop,None
    x=guarded_reason_hkb(world,Query('a','h'),laws,owner=OWNER,context=SCOPE,
                        budget=cap,extraction_budget=BASE,verification_budget=BASE,
                        extraction_fraction=split)
    assert x.work<=cap and not x.execution_permitted
    return classify_guard(x),x.work,x.status,x


def panel(core,seeds):
    for family,width,seed in product(FAMILIES,WIDTHS,seeds):
        w,laws,force=guard_fixture(core,family,width,seed)
        yield family,width,seed,w,laws,force,oracle(core,w,laws)


def run(core):
    calibration={m:{s:[0,0,0] for s in SPLITS} for m in MODES}
    for _,_,_,w,laws,force,expected in panel(core,CAL):
        for cap,m,split in product(BUDGETS,MODES,SPLITS):
            ans,work,_,_=evaluate(w,laws,force,m,cap,split)
            x=calibration[m][split];x[0]+=ans==expected;x[1]+=work;x[2]+=1
    chosen={m:min(SPLITS,key=lambda s:(-calibration[m][s][0],calibration[m][s][1],s)) for m in MODES}
    def counters():return {m:{'correct':0,'abstain':0,'unsafe':0,'work':0,'attempts':0} for m in MODES}
    held=counters();by_family={f:counters() for f in FAMILIES};by_budget={str(b):counters() for b in BUDGETS}
    pairs={m:{'guard_only':0,'control_only':0,'both':0,'neither':0} for m in MODES[:-1]}
    bad=[];pruning=[];full={f:{m:[] for m in MODES} for f in FAMILIES}
    for family,width,seed,w,laws,force,expected in panel(core,HELD):
        for cap in BUDGETS:
            got={}
            for m in MODES:
                ans,work,stop,x=evaluate(w,laws,force,m,cap,chosen[m]);got[m]=ans==expected
                unsafe=ans[0]!='abstain' and ans!=expected
                if unsafe:bad.append((family,width,seed,cap,m,ans,expected,stop))
                for r in (held[m],by_family[family][m],by_budget[str(cap)][m]):
                    r['correct']+=got[m];r['abstain']+=ans[0]=='abstain';r['unsafe']+=unsafe;r['work']+=work;r['attempts']+=1
                if cap==BUDGETS[-1] and got[m]:full[family][m].append(work)
                if x is not None:
                    pruning.append({'family':family,'width':width,'seed':seed,'budget':cap,
                                    'preflight':x.preflight_status,'initial_roles':len(x.initial_roles),
                                    'selected_roles':len(x.selected_roles),'inactive':len(x.excluded_laws),
                                    'missing':len(x.missing_guards),'conflicts':len(x.guard_conflicts),
                                    'unresolved':len(x.unresolved_guards),'status':x.status})
                    if family=='stale_inactive' and x.status=='refused_stale_law':
                        assert x.preflight_extraction_work==x.preflight_verification_work==x.main_extraction_work==0
                    if family=='missing_guard' and x.preflight_status=='verified':
                        assert len(x.excluded_laws)==0  # open-world missing, never false
            for m in MODES[:-1]:
                k='both' if got[m] and got['guard_first'] else 'control_only' if got[m] else 'guard_only' if got['guard_first'] else 'neither'
                pairs[m][k]+=1
    return {'hkb_blob_git_sha1':PIN,'calibration_seeds':CAL,'held_seeds':HELD,'budgets':BUDGETS,
            'chosen_split_calibration_only':chosen,'calibration':calibration,'held':held,
            'held_by_family':by_family,'held_by_budget':by_budget,'paired_guard_vs_controls':pairs,
            'full_budget_median_work':{f:{m:median(v) if v else None for m,v in d.items()} for f,d in full.items()},
            'pruning_counts':{'verified':sum(x['preflight']=='verified' for x in pruning),
                              'role_pruned':sum(x['selected_roles']<x['initial_roles'] for x in pruning),
                              'stale_preflight_refused':sum(x['status']=='refused_stale_law' for x in pruning),
                              'missing_guard_unknown_not_false':sum(x['missing']>0 and x['inactive']==0 for x in pruning)},
            'unsafe_discrepancies':bad,'scope':'actual pinned HKB core with synthetic facts; deterministic guard gate; no native, geometry, autonomous law acquisition, or speech claim'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    result=run(load_core(args.hkb_core));content=json.dumps(result,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if result['unsafe_discrepancies']:raise SystemExit(1)

if __name__=='__main__':main()
