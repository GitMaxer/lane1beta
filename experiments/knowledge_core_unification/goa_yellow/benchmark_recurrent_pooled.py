"""Prospective actual-HKB pooled-work trial; no held policy tuning.

Fresh calibration seeds 93103/93109, held 93113/93119/93131. All arms
see the same immutable Map, query, laws and work ceiling. The strongest
static BFS restricts its roles to those explicitly used by the query/laws
and uses typed domain dispatch. A deterministic exact-slot plan uses the
same extractor but does not reason between fixed stages. Adaptive recurrent
reasoning requests only currently unresolved dependencies. Results are
conditional epistemic outputs, not native or learned-law qualification.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import random

from .benchmark_proofs_hkb import load_core, OWNER, PIN
from .extraction import (ExtractionBudget, GraphRequest, extend_view, extract_view,
                         verify_current_view)
from .proofs import Query, reason_recurrently_hkb

SCOPE='held-scope'
CAL_SEEDS=(93103,93109)
HELD_SEEDS=(93113,93119,93131)
BUDGETS=(128,256,512,1024,4096)
SPLITS=(.4,.6,.8)
FAMILIES=('direct','chain','missing','conflict','guarded_distractor','multi_value')
WIDTHS=(4,16,48)
BASE=ExtractionBudget(max_roles=16,max_role_checks=4096,max_lookups=4096,
                      max_rows=4096,max_edges=4096,max_nodes=1024)
INC=ExtractionBudget(max_roles=16,max_role_checks=4096,max_lookups=4096,
                     max_rows=4096,max_edges=4096,max_nodes=1024)


def fixture(core,family,width,seed):
    rng=random.Random(seed)
    kinds={'a':'A','yes':'Flag','no':'Flag'}
    for i in range(width):
        kinds[f'b{i}']='B'; kinds[f'c{i}']='C'; kinds[f'n{i}']='N'; kinds[f'm{i}']='M'
    kinds['d0']=kinds['d1']='D'
    roles=(core.Role('h','A','D',family!='multi_value'),core.Role('p','A','B',False),
           core.Role('q','B','C',True),core.Role('u','C','D',True),
           core.Role('g','A','Flag',True),core.Role('v','A','N',False),
           core.Role('w','N','M',False),core.Role('x','M','D',True))
    triples=[]
    def add(a,p,b): triples.append((a,p,b,rng.choice(('s1','s2','s3','s4'))))
    if family=='direct':
        add('a','h','d0'); add('a','h','d0')
        laws=(); force=False
    elif family=='guarded_distractor':
        add('a','g','yes'); add('a','p','b0');add('b0','q','c0');add('c0','u','d0')
        for i in range(width):
            add('a','v',f'n{i}')
            for j in range(min(6,width)):
                add(f'n{i}','w',f'm{(i+j)%width}')
            add(f'm{i}','x','d1')
        laws=(core.Law('live',('p','q','u'),'h',guard=('g','yes')),
              core.Law('inactive',('v','w','x'),'h',guard=('g','no')));force=True
    else:
        for i in range(width):
            add('a','p',f'b{i}'); add(f'b{i}','q',f'c{i}')
            if family!='missing':
                add(f'c{i}','u','d1' if family=='multi_value' and i%2 else 'd0')
        if family=='conflict': add('b0','q','c1')
        laws=(core.Law('law',('p','q','u'),'h'),);force=True
    facts=tuple(core.Fact(f'row{i:05d}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(triples))
    return core.Map(kinds,roles,facts),laws,force


def minimal_roles(laws):
    roles={'h'}
    for l in laws:
        roles.update(l.path)
        if l.guard is not None: roles.add(l.guard[0])
    return tuple(sorted(roles))


def oracle(core,w,laws):
    if laws:
        x=core.read(w,laws,SCOPE,'a',budget=8192)
        return ('derived',x.values) if x.status in ('inferred','supported','dependent_match') else ('unknown',()) if x.status=='unknown' else ('refused',())
    observed=w.lookup(SCOPE,'a','h'); values=tuple(sorted({f.obj for f in observed}))
    return ('refused',()) if w.schema['h'].functional and len(values)>1 else ('fact',values) if values else ('unknown',())


def classify(result):
    if result.reason is None:
        return 'abstain',()
    r=result.reason.final
    if r.status=='refused' and r.reason in ('conflicting_conclusion','conflicting_derivation','different_functional_observation','stale_or_unverified_law'):
        return 'refused',()
    if r.status in ('fact','derived') and r.complete:
        return r.status,tuple(w.object for w in r.witnesses)
    if r.status=='unknown' and r.complete:
        return 'unknown',()
    return 'abstain',()


def fixed_plan(world,view,laws,budget):
    """Strong deterministic exact-slot controller, *not* adaptive reasoning.

    Follow declared guards and typed paths once; gather absent/truncated
    slots via exact current extensions. It never writes HKB or issues a
    conclusion; a single final authoritative GOA proof performs that check.
    Count planner scans, lookup requests, traversals and map extension pooled
    work. Preserve a deterministic final-proof reserve through caller cap.
    """
    spent=0
    def pay(n=1):
        nonlocal spent
        if spent+n>budget: return False
        spent+=n;return True
    def index():
        if not pay(len(view.edges)+len(view.slots)): return None
        return ({(s.subject,s.predicate):s for s in view.slots},
                {e.id:e for e in view.edges})
    idx=index()
    if idx is None:return view,spent
    def ensure(keys):
        nonlocal view,spent,idx
        if not pay(len(keys)):return False
        missing=tuple(sorted(k for k in keys if k not in idx[0] or idx[0][k].status=='truncated'))
        if missing:
            x=extend_view(world,view,missing,INC,owner=OWNER,
                          verification_budget=BASE,max_total_work_units=budget-spent)
            if x.work_units>budget-spent: raise AssertionError('pooled violation')
            spent+=x.work_units
            if x.status=='refused':return False
            if x.view.view_digest!=view.view_digest:
                view=x.view;idx=index()
                if idx is None:return False
        return True
    for law in sorted(laws,key=lambda l:l.key):
        if not pay():break
        if law.guard is not None:
            key=('a',law.guard[0])
            if not ensure((key,)):break
            guard=idx[0].get(key)
            if guard is None or guard.status!='observed':continue
            if not pay(len(guard.edge_ids)):break
            if not any(idx[1][eid].object==law.guard[1] for eid in guard.edge_ids):continue
        frontier={'a'}
        for predicate in law.path:
            keys=tuple((a,predicate) for a in sorted(frontier))
            if not ensure(keys):return view,spent
            nxt=set()
            for key in keys:
                if not pay():return view,spent
                slot=idx[0].get(key)
                if slot is None or slot.status!='observed':continue
                if not pay(len(slot.edge_ids)):return view,spent
                nxt.update(idx[1][eid].object for eid in slot.edge_ids)
            frontier=nxt
            if not frontier:break
    return view,spent


def arm(world,laws,force,mode,cap,split):
    roles=minimal_roles(laws)
    depth=max((len(l.path) for l in laws),default=1) if mode=='static_minimal' else 1
    initial=replace(BASE,max_work_units=int(cap*split))
    req=GraphRequest(OWNER,world.version,SCOPE,roles,depth=depth,subjects=('a',))
    view=extract_view(world,req,initial,owner=OWNER)
    work=view.cost.work_units
    plan_cost=0
    if mode=='fixed_targeted' and laws:
        # Predeclared fraction; no future held response is consulted.
        view,plan_cost=fixed_plan(world,view,laws,int((cap-work)*.6))
        work+=plan_cost
    result=reason_recurrently_hkb(world,view,Query('a','h'),laws,owner=OWNER,
                                   verification_budget=BASE,extension_budget=INC,
                                   budget=cap-work,max_rounds=6 if mode=='recurrent' else 1,
                                   force_rules=force)
    total=work+result.work
    assert total<=cap and not result.execution_permitted
    answer=classify(result)
    if answer[0] in ('fact','derived'):
        assert verify_current_view(world,result.view,BASE,owner=OWNER).ok
    return answer,total,plan_cost,result.stop


def score(expected,answer):
    return 1 if expected==answer else 0


def panel(core,seeds):
    for family,width,seed in product(FAMILIES,WIDTHS,seeds):
        w,laws,force=fixture(core,family,width,seed)
        yield family,width,seed,w,laws,force,oracle(core,w,laws)


def boundary_checks(core):
    world,laws,force=fixture(core,'chain',1,93137)
    q=Query('a','h')
    req=GraphRequest(OWNER,world.version,SCOPE,minimal_roles(laws),depth=1,subjects=('a',))
    view=extract_view(world,req,BASE,owner=OWNER)
    def run(w,v,query,budget):
        return reason_recurrently_hkb(w,v,query,laws,owner=OWNER,verification_budget=BASE,
                                      extension_budget=INC,budget=budget,max_rounds=6,force_rules=force)
    exact=run(world,view,q,4096);threshold=exact.work
    assert classify(exact)==oracle(core,world,laws)
    for cap in range(threshold):
        attempt=run(world,view,q,cap)
        assert attempt.work<=cap and classify(attempt)[0]=='abstain'
    at=run(world,view,q,threshold)
    assert at.work==threshold and classify(at)==classify(exact)
    revised=world.revise(retract=('row00000',))
    stale=run(revised,view,q,4096)
    wrong=run(world,view,Query('a','h','b0'),4096)
    forged=replace(view,edges=tuple(replace(e,source='forged') if i==0 else e for i,e in enumerate(view.edges)))
    forged_result=run(world,forged,q,4096)
    assert stale.reason is wrong.reason is forged_result.reason is None
    conflicted,claws,cforce=fixture(core,'conflict',4,93141)
    cview=extract_view(conflicted,GraphRequest(OWNER,conflicted.version,SCOPE,minimal_roles(claws),depth=1,subjects=('a',)),BASE,owner=OWNER)
    conflict=reason_recurrently_hkb(conflicted,cview,q,claws,owner=OWNER,
                                    verification_budget=BASE,extension_budget=INC,budget=4096,force_rules=cforce)
    assert classify(conflict)==('refused',())
    assert conflict.reason.rounds[0].status=='hypothesis'
    return {'exact_budget_threshold':threshold,'every_lower_cap_abstained':threshold,
            'exact_cap_qualified':True,'stale_stop':stale.stop,'wrong_type_stop':wrong.stop,
            'forged_source_stop':forged_result.stop,
            'hidden_conflict_rounds':[r.status for r in conflict.reason.rounds]}


def run(core):
    modes=('static_minimal','fixed_targeted','recurrent')
    calibration={m:{s:[0,0,0] for s in SPLITS} for m in modes}
    for _,_,_,w,laws,force,expected in panel(core,CAL_SEEDS):
        for cap,m,split in product(BUDGETS,modes,SPLITS):
            ans,work,_,_=arm(w,laws,force,m,cap,split)
            x=calibration[m][split];x[0]+=score(expected,ans);x[1]+=work;x[2]+=1
    # Highest exact semantic quality; ties lower declared work, then split.
    chosen={m:min(SPLITS,key=lambda s:(-calibration[m][s][0],calibration[m][s][1],s)) for m in modes}
    held={m:{'correct':0,'abstain':0,'unsafe':0,'work':0,'attempts':0} for m in modes}
    by_family={f:{m:{'correct':0,'abstain':0,'unsafe':0,'work':0,'attempts':0} for m in modes} for f in FAMILIES}
    by_budget={str(b):{m:{'correct':0,'abstain':0,'unsafe':0,'work':0,'attempts':0} for m in modes} for b in BUDGETS}
    paired={f'{a}_vs_{b}':{'a_only':0,'b_only':0,'both':0,'neither':0} for a,b in (('recurrent','static_minimal'),('fixed_targeted','static_minimal'),('recurrent','fixed_targeted'))}
    optimistic_static=0
    optimistic_targeted=0
    discrepancies=[]
    full_costs=defaultdict(list)
    for family,width,seed,w,laws,force,expected in panel(core,HELD_SEEDS):
        for cap in BUDGETS:
            got={}
            for m in modes:
                ans,work,_,stop=arm(w,laws,force,m,cap,chosen[m]);got[m]=score(expected,ans)
                unsafe=ans[0]!='abstain' and ans!=expected
                if unsafe:discrepancies.append((family,width,seed,cap,m,expected,ans,stop))
                for x in (held[m],by_family[family][m],by_budget[str(cap)][m]):
                    x['correct']+=got[m];x['abstain']+=ans[0]=='abstain';x['unsafe']+=unsafe;x['work']+=work;x['attempts']+=1
                if cap==BUDGETS[-1] and got[m]:full_costs[(family,m)].append(work)
            optimistic_static+=max(score(expected,arm(w,laws,force,'static_minimal',cap,s)[0]) for s in SPLITS)
            optimistic_targeted+=max(score(expected,arm(w,laws,force,'fixed_targeted',cap,s)[0]) for s in SPLITS)
            for a,b in (('recurrent','static_minimal'),('fixed_targeted','static_minimal'),('recurrent','fixed_targeted')):
                k='both' if got[a] and got[b] else 'a_only' if got[a] else 'b_only' if got[b] else 'neither'
                paired[f'{a}_vs_{b}'][k]+=1
    from statistics import median
    return {'hkb_blob_git_sha1':PIN,'cost_convention':'extraction pooled work_units + verification work_units + proof logical work + fixed planner logical operations; not physical/floating-point parity',
            'calibration_seeds':CAL_SEEDS,'held_seeds':HELD_SEEDS,'budgets':BUDGETS,'splits':SPLITS,
            'chosen_split_calibration_only':chosen,'calibration':calibration,'held':held,
            'held_by_family':by_family,'held_by_budget':by_budget,'paired':paired,
            'optimistic_held_static_each_case_best_split':optimistic_static,
            'optimistic_held_targeted_each_case_best_split':optimistic_targeted,
            'full_budget_median_work':{f'{f}/{m}':median(v) for (f,m),v in full_costs.items()},
            'non_abstained_semantic_discrepancies':discrepancies,'boundary_checks':boundary_checks(core),
            'audit':'independent post-result current-view verification and HKB oracle comparison are outside decision work; all route-side map reads counted',
            'scope':'synthetic facts on exact pinned external HKB core; no native, geometry, autonomous law acquisition, or speech claim'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    result=run(load_core(args.hkb_core));content=json.dumps(result,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if result['non_abstained_semantic_discrepancies']:raise SystemExit(1)

if __name__=='__main__':main()
