"""Independent actual-HKB path-vs-guard transfer with shared FAST charge.

Fresh randomized topology, common actual direct-head probe for all law
queries (its unknown head is NOT a law conclusion). Direct queries stop
on FAST. Strong path trie is evaluated with local current proof, and a
separate stricter transport-grade arm additionally charges independent
path completeness verification. No router policy training in this panel.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import median

from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .benchmark_recurrent_pooled import BASE,BUDGETS,SPLITS,SCOPE,arm,classify,oracle
from .benchmark_guard_retry import randomized_fixture,FAMILIES as BASE_FAMILIES,WIDTHS,evaluate as guard_eval
from .benchmark_guard_plan import classify_guard
from .extraction import GraphRequest,extract_view
from .path_extraction import PathPlan,PathSpec,extract_path_view
from .path_plan_verify import verify_path_plan
from .guard_plan import guarded_reason_hkb
from .proofs import Query,reason_recurrently_hkb

CAL=(98101,98107)
HELD=(98113,98119,98131,98137)
FAMILIES=(*BASE_FAMILIES,'shared_prefix','short_law')
PATH_SPLITS=(.25,1/3,.5,.6,.75)
MODES=('static_minimal','fixed_targeted','recurrent','guard_first','guard_retry','path_local','path_transport')


def fixture(core,family,width,seed):
    if family in BASE_FAMILIES:return randomized_fixture(core,family,width,seed)
    world,laws,force=randomized_fixture(core,'unguarded',width,seed)
    if family=='shared_prefix':
        roles=(*world.roles,core.Role('u2','C','D',True))
        extra=tuple(core.Fact(f'extra{i:05d}',SCOPE,f.subject,'u2','d1' if seed%3==0 else f.obj,'new')
                    for i,f in enumerate(world.facts) if f.role=='u')
        world=core.Map(dict(world.entities),roles,(*world.facts,*extra))
        laws=(*laws,core.Law('alt',('p','q','u2'),'h'))
    else:
        roles=(*world.roles,core.Role('short','A','D',True))
        world=core.Map(dict(world.entities),roles,(*world.facts,core.Fact('short-row',SCOPE,'a','short','d0','new')))
        laws=(core.Law('short',('short',),'h'),)
    return world,laws,True


def fast_probe(world,laws,cap):
    # Law queries share the same bounded direct slot probe. It is an actual
    # lookup/current proof, not symbolic or hypervector navigation. No-law
    # direct requests can spend the full cap and stop here.
    fast_cap=cap if not laws else min(cap//4,90)
    b=replace(BASE,max_work_units=int(fast_cap*.4))
    req=GraphRequest(OWNER,world.version,SCOPE,('h',),depth=1,subjects=('a',))
    view=extract_view(world,req,b,owner=OWNER);w=view.cost.work_units
    x=reason_recurrently_hkb(world,view,Query('a','h'),(),owner=OWNER,
                             verification_budget=BASE,extension_budget=BASE,
                             budget=fast_cap-w,max_rounds=1,force_rules=False)
    work=w+x.work
    assert work<=fast_cap
    r=x.reason.final if x.reason is not None else None
    features={'fast_status':r.status if r else 'abstain','fast_work':work,
              'fast_conflicts':len(r.conflicts) if r else 0,
              'fast_witness_count':len(r.witnesses) if r else 0}
    return classify(x),work,features


def path_arm(world,laws,cap,split,transport):
    plan=PathPlan(OWNER,world.version,SCOPE,'a','h',tuple(PathSpec.from_hkb(l) for l in laws),
                  expected_scope_version=world.scope_versions[SCOPE])
    declaration=plan.digest
    x=extract_path_view(world,plan,replace(BASE,max_work_units=int(cap*split)),owner=OWNER)
    work=x.work_units;verify_work=0
    if transport:
        check=verify_path_plan(world,plan,x,replace(BASE,max_work_units=cap-work),owner=OWNER,
                               expected_plan_digest=declaration,expected_receipt=x.receipt,
                               expected_laws=laws)
        verify_work=check.work_units;work+=verify_work
        assert work<=cap
        if not check.ok:
            # Exact stale pin is a semantic refusal, not successful transport.
            return (('refused',()) if check.reason=='stale_law_pin' else ('abstain',())),work,verify_work,check.reason
    r=reason_recurrently_hkb(world,x.view,Query('a','h'),laws,owner=OWNER,
                             verification_budget=BASE,extension_budget=BASE,
                             budget=cap-work,max_rounds=1,force_rules=bool(laws),shared_prefix=True)
    work+=r.work;assert work<=cap
    ans=classify(r)
    if transport and ans[0] in ('fact','derived') and not check.independently_closed:
        # Do not promote a positive transport-grade result from an incomplete
        # plan receipt even if a local proof happens to be sufficient.
        ans=('abstain',())
    return ans,work,verify_work,r.stop


def evaluate(world,laws,force,mode,cap,split,fast=None):
    if fast is None:fast=fast_probe(world,laws,cap)
    direct,fast_work,features=fast
    if not laws:return direct,fast_work,0,'fast_stop'
    # One explicit dispatch unit, shared by every deeper operator.
    if cap-fast_work<1:return ('abstain',()),fast_work,0,'dispatch_budget'
    left=cap-fast_work-1
    if mode.startswith('path_'):
        ans,work,verify_work,stop=path_arm(world,laws,left,split,mode=='path_transport')
    else:
        ans,work,stop,_=guard_eval(world,laws,force,mode,left,split);verify_work=0
    assert work+fast_work+1<=cap
    return ans,work+fast_work+1,verify_work,stop


def features(laws,cap,fast):
    guards=tuple(l.guard for l in laws if l.guard is not None)
    return {'direct_query':int(not laws),'law_count':len(laws),
            'max_path_depth':max((len(l.path) for l in laws),default=0),
            'sum_path_depth':sum(len(l.path) for l in laws),
            'unique_body_roles':len({p for l in laws for p in l.path}),
            'guarded_law_count':len(guards),'unique_guard_roles':len({x[0] for x in guards}),
            'distinct_guard_requirements':len(set(guards)),
            'pinned_law_count':sum(bool(l.fit_versions) for l in laws),
            'pooled_budget':cap,'remaining_after_fast':cap-fast[1], 'dispatch_work':int(bool(laws)),**fast[2]}


def panel(core,seeds):
    for f,width,seed in product(FAMILIES,WIDTHS,seeds):
        w,laws,force=fixture(core,f,width,seed)
        yield f,width,seed,w,laws,force,oracle(core,w,laws)


def run(core,rows_path=None):
    # Calibrate path, guard and strongest static extraction split on disjoint
    # dev worlds to avoid handicapping either. No router policy is fitted.
    grids={'path_local':PATH_SPLITS,'path_transport':PATH_SPLITS,
           'guard_retry':(.4,.6,.8),'static_minimal':(.25,1/3,.4,.6,.8)}
    calibration={m:{s:[0,0,0] for s in grid} for m,grid in grids.items()}
    for _,_,_,w,laws,force,expected in panel(core,CAL):
        for cap in BUDGETS:
            fast=fast_probe(w,laws,cap)
            for m,grid in grids.items():
                for split in grid:
                    ans,work,_,_=evaluate(w,laws,force,m,cap,split,fast)
                    x=calibration[m][split];x[0]+=ans==expected;x[1]+=work;x[2]+=1
    chosen={m:min(grids[m],key=lambda s:(-calibration[m][s][0],calibration[m][s][1],s)) if m in calibration else .4 for m in MODES}
    def counters():return {m:{'correct':0,'abstain':0,'unsafe':0,'work':0,'attempts':0,'transport_verify_work':0} for m in MODES}
    total=counters();by_family={f:counters() for f in FAMILIES};by_budget={str(b):counters() for b in BUDGETS}
    full={f:{m:[] for m in MODES} for f in FAMILIES};bad=[];structures=set();fast_total=0;rows=[]
    paired={m:{'guard_only':0,'control_only':0,'both':0,'neither':0} for m in MODES if m!='guard_retry'}
    verify_costs=[]
    for f,width,seed,w,laws,force,expected in panel(core,HELD):
        structures.add(tuple((r.subject,r.role,r.obj) for r in w.facts))
        for cap in BUDGETS:
            fast=fast_probe(w,laws,cap);fast_total+=fast[1]
            got={};acts={}
            for m in MODES:
                ans,work,vwork,stop=evaluate(w,laws,force,m,cap,chosen[m],fast)
                correct=ans==expected;abstain=ans[0]=='abstain';unsafe=not correct and not abstain;got[m]=correct
                if unsafe:bad.append((f,width,seed,cap,m,ans,expected,stop))
                for d in (total[m],by_family[f][m],by_budget[str(cap)][m]):
                    d['correct']+=correct;d['abstain']+=abstain;d['unsafe']+=unsafe;d['work']+=work;d['attempts']+=1;d['transport_verify_work']+=vwork
                if cap==BUDGETS[-1] and correct:full[f][m].append(work)
                if m=='path_transport' and laws:verify_costs.append(vwork)
                acts[m]={'quality':int(correct),'abstain':int(abstain),'unsafe':int(unsafe),'work':work,'stop':stop,'transport_verify_work':vwork}
            for m,d in paired.items():
                a,b=got['guard_retry'],got[m];d['both' if a and b else 'guard_only' if a else 'control_only' if b else 'neither']+=1
            if rows_path: rows.append({'partition':'HELD','seed':seed,'stratum':f,'width':width,
                                      'features':features(laws,cap,fast),'chemistry_available':False,
                                      'target_status':expected[0],'actions':acts})
    if rows_path:
        Path(rows_path).write_text(''.join(json.dumps(x,separators=(',',':'),sort_keys=True)+'\n' for x in rows))
    return {'hkb_blob_git_sha1':PIN,'operator_split_calibration_seeds':CAL,'held_seeds':HELD,'budgets':BUDGETS,
            'unique_structural_triple_sets':len(structures),'held_worlds':len(FAMILIES)*len(WIDTHS)*len(HELD),
            'chosen_split':chosen,'operator_split_calibration':calibration,'total':total,
            'by_family':by_family,'by_budget':by_budget,'paired_guard_retry_vs':paired,
            'common_fast_work_per_arm':fast_total,
            'transport_verify_work_sum':sum(verify_costs),'transport_verify_work_median':median(verify_costs),
            'full_budget_median_work':{f:{m:median(v) if v else None for m,v in d.items()} for f,d in full.items()},
            'unsafe_discrepancies':bad,'scope':'actual pinned HKB, structurally randomized synthetic facts, common direct probe, detached local vs independent transport-grade verification cost; no learned router training/native efficacy'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');ap.add_argument('--rows');args=ap.parse_args()
    r=run(load_core(args.hkb_core),args.rows);content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['unsafe_discrepancies']:raise SystemExit(1)

if __name__=='__main__':main()
