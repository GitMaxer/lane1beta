"""Guard retry candidate, fresh structurally randomized actual-HKB panel.

Unlike prior template panels, seed changes topology, branch density, guard
corroboration and direct status, not merely source labels. CAL selects only
extraction split. Retry fraction .35 fixed before held. All actions same
pooled ceilings; no native, geometry, HKB writes, or law acquisition claims.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_proofs_hkb import load_core, OWNER, PIN
from .benchmark_recurrent_pooled import BASE,BUDGETS,SPLITS,SCOPE,arm,classify,oracle
from .benchmark_guard_plan import classify_guard
from .guard_plan import guarded_reason_hkb
from .proofs import Query

CAL=(96101,96107)
HELD=(96113,96119,96127)
WIDTHS=(4,16,48)
FAMILIES=('inactive_large','active_large','missing_guard','conflict_guard',
          'stale_inactive','both_active','heavy_guard','unguarded','direct')
MODES=('static_minimal','fixed_targeted','recurrent','guard_first','guard_retry')


def randomized_fixture(core,family,width,seed):
    rng=random.Random((seed<<12)+width*131+FAMILIES.index(family))
    n=max(2,width+rng.randint(-max(1,width//3),max(1,width//3)))
    kinds={'a':'A','yes':'Flag','no':'Flag','d0':'D','d1':'D'}
    for i in range(n):kinds[f'b{i}']='B';kinds[f'c{i}']='C';kinds[f'n{i}']='N';kinds[f'm{i}']='M'
    roles=(core.Role('h','A','D',True),core.Role('p','A','B',False),
           core.Role('q','B','C',True),core.Role('u','C','D',True),
           core.Role('g','A','Flag',True),core.Role('v','A','N',False),
           core.Role('w','N','M',False),core.Role('x','M','D',True))
    triples=[]
    def add(a,p,b):triples.append((a,p,b,f's{rng.randrange(8)}'))
    force=family!='direct'
    if family=='direct':
        mode=rng.choice(('direct_fact','direct_missing','direct_conflict'))
        if mode!='direct_missing':
            for i in range(rng.randint(1,4)):add('a','h','d0')
            if mode=='direct_conflict':add('a','h','d1')
        else:add('b0','q','c0')
        laws=()
    else:
        targets=randomized_targets=rng.sample(range(n),rng.randint(1,n if family=='unguarded' else min(n,4)))
        for i in targets:
            add('a','p',f'b{i}')
            if family!='unguarded' or rng.random()>.15:
                c=rng.randrange(n)
                add(f'b{i}','q',f'c{c}')
                if family!='unguarded' or rng.random()>.25:add(f'c{c}','u','d0')
        if family=='unguarded':laws=(core.Law('live',('p','q','u'),'h'),)
        else:
            for i in rng.sample(range(n),rng.randint(max(1,n//2),n)):
                add('a','v',f'n{i}')
                for j in rng.sample(range(n),rng.randint(1,min(8,n))):add(f'n{i}','w',f'm{j}')
            # At least one x observation; random omissions can produce open
            # branches, but actual oracle decides whether any d1 is inferred.
            add('m0','x','d1')
            for i in range(1,n):
                if rng.random()>.12:add(f'm{i}','x','d1')
            if family=='active_large':add('a','g','no')
            elif family=='conflict_guard':add('a','g','yes');add('a','g','no')
            elif family=='heavy_guard':
                for _ in range(rng.randint(8,40)):add('a','g','yes')
            elif family!='missing_guard':add('a','g','yes')
            laws=(core.Law('live',('p','q','u'),'h',guard=('g','yes')),
                  core.Law('inactive',('v','w','x'),'h',guard=('g','yes' if family=='both_active' else 'no'),
                           fit_versions=((SCOPE,'stale-version'),) if family=='stale_inactive' else ()))
    # Deduplicate identical observed triples except direct/guard corroboration;
    # avoid a manufactured path-count explosion from repeated source rows.
    observations=[];seen=set()
    for a,p,b,s in triples:
        key=(a,p,b)
        if p not in ('g','h') and key in seen:continue
        seen.add(key);observations.append((a,p,b,s))
    facts=tuple(core.Fact(f'row{i:05d}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(observations))
    if not facts:facts=(core.Fact('unrelated',SCOPE,'b0','q','c0','s0'),)
    return core.Map(kinds,roles,facts),laws,force


def evaluate(world,laws,force,mode,cap,split):
    if mode not in ('guard_first','guard_retry'):
        ans,work,_,stop=arm(world,laws,force,mode,cap,split)
        return ans,work,stop,None
    x=guarded_reason_hkb(world,Query('a','h'),laws,owner=OWNER,context=SCOPE,
                        budget=cap,extraction_budget=BASE,verification_budget=BASE,
                        extraction_fraction=split,retry_fraction=.35 if mode=='guard_retry' else 0.)
    assert x.work<=cap and not x.execution_permitted
    return classify_guard(x),x.work,x.status,x


def panel(core,seeds):
    for f,w,s in product(FAMILIES,WIDTHS,seeds):
        world,laws,force=randomized_fixture(core,f,w,s)
        yield f,w,s,world,laws,force,oracle(core,world,laws)


def run(core):
    calibration={m:{s:[0,0,0] for s in SPLITS} for m in MODES}
    for _,_,_,w,laws,force,expected in panel(core,CAL):
        for cap,m,split in product(BUDGETS,MODES,SPLITS):
            ans,work,_,_=evaluate(w,laws,force,m,cap,split)
            x=calibration[m][split];x[0]+=ans==expected;x[1]+=work;x[2]+=1
    chosen={m:min(SPLITS,key=lambda s:(-calibration[m][s][0],calibration[m][s][1],s)) for m in MODES}
    def counters():return {m:{'correct':0,'abstain':0,'unsafe':0,'work':0,'attempts':0} for m in MODES}
    held=counters();by_family={f:counters() for f in FAMILIES};by_budget={str(b):counters() for b in BUDGETS}
    pairs={m:{'retry_only':0,'control_only':0,'both':0,'neither':0} for m in MODES[:-1]}
    bad=[];retry_counts={};full={f:{m:[] for m in MODES} for f in FAMILIES};structure=set()
    for family,width,seed,w,laws,force,expected in panel(core,HELD):
        structure.add(tuple((f.subject,f.role,f.obj) for f in w.facts))
        for cap in BUDGETS:
            got={}
            for m in MODES:
                ans,work,stop,x=evaluate(w,laws,force,m,cap,chosen[m]);got[m]=ans==expected
                unsafe=ans[0]!='abstain' and ans!=expected
                if unsafe:bad.append((family,width,seed,cap,m,ans,expected,stop))
                for r in (held[m],by_family[family][m],by_budget[str(cap)][m]):
                    r['correct']+=got[m];r['abstain']+=ans[0]=='abstain';r['unsafe']+=unsafe;r['work']+=work;r['attempts']+=1
                if cap==BUDGETS[-1] and got[m]:full[family][m].append(work)
                if m=='guard_retry':
                    retry_counts[x.retry_status]=retry_counts.get(x.retry_status,0)+1
                    if x.retry_status=='extended_verified':assert x.preflight_retry_work>0
                    if x.status=='refused_stale_law':assert x.main_extraction_work==x.preflight_extraction_work==0
            for m in MODES[:-1]:
                k='both' if got[m] and got['guard_retry'] else 'control_only' if got[m] else 'retry_only' if got['guard_retry'] else 'neither'
                pairs[m][k]+=1
    # Budget lattice on independent randomized heavy witness; no cap may
    # produce an incorrect qualified status or spend above requested work.
    world,laws,force=randomized_fixture(core,'heavy_guard',19,96137)
    expected=oracle(core,world,laws);qualified=[]
    for cap in range(0,2049):
        ans,work,_,_=evaluate(world,laws,force,'guard_retry',cap,.4)
        assert work<=cap and (ans==expected or ans[0]=='abstain')
        if ans==expected:qualified.append(cap)
    return {'hkb_blob_git_sha1':PIN,'calibration_seeds':CAL,'held_seeds':HELD,'budgets':BUDGETS,
            'held_unique_structural_triple_sets':len(structure),'held_worlds':len(FAMILIES)*len(WIDTHS)*len(HELD),
            'chosen_split_calibration_only':chosen,'retry_fraction_fixed':.35,'calibration':calibration,
            'held':held,'held_by_family':by_family,'held_by_budget':by_budget,'paired_retry_vs_controls':pairs,
            'full_budget_median_work':{f:{m:median(v) if v else None for m,v in d.items()} for f,d in full.items()},
            'retry_status_counts':retry_counts,'budget_lattice':{'tested_caps':2049,'qualified':len(qualified),'min_qualified':min(qualified) if qualified else None,'incorrect':0},
            'unsafe_discrepancies':bad,'scope':'fresh structurally randomized synthetic facts on actual pinned HKB core; detached read-only, no native or learned law claim'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['unsafe_discrepancies']:raise SystemExit(1)

if __name__=='__main__':main()
