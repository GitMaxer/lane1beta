"""Fresh actual HKB AND-set evidence schedule, prospective detached closure."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random

from .benchmark_proofs_hkb import load_core,OWNER,PIN,fixture
from .benchmark_source_support import BASE,view_for
from .benchmark_evidence_obligations import supported_value
from .evidence_obligations import evidence_obligations
from .evidence_schedule import EXTERNAL,schedule_evidence
from .proofs import Query

SCOPE='scope'
SEEDS=tuple(range(111101,111133))
OBSERVATION_CAPS=(1,3,6,9,12)
WORK_CAPS=(1024,12000)


def world_of(core,seed):
    rng=random.Random(seed)
    clusters=rng.randint(2,5);types={'a':'A','yes':'Flag','no':'Flag'};triples=[]
    roles=(core.Role('p','A','B',False),core.Role('q','B','C',False),
           core.Role('u','C','D',True),core.Role('h','A','D',False),core.Role('g','A','Flag',True))
    train=('train0','train1')
    def add(a,p,b,s):triples.append((a,p,b,s))
    guarded=rng.random()<.45
    if guarded:
        add('a','g','yes',rng.choice((*train,'guard-safe')))
        if seed%13==0:add('a','g','no','conflict')
    for i in range(clusters):
        b=f'b{i}';types[b]='B';add('a','p',b,rng.choice((*train,'p-safe')))
        if rng.random()<.25:add('a','p',b,'p-alternative')
        head_group=f'head-cluster-{i}'
        for j in range(rng.randint(2,5)):
            c=f'c{i}-{j}';d=f'd{i}-{j}';types[c]='C';types[d]='D'
            add(b,'q',c,rng.choice((*train,'q-safe')))
            if rng.random()<.15:add(b,'q',c,'q-alternative')
            add(c,'u',d,rng.choice((*train,'u-safe',head_group)))
            if rng.random()<.15:add(c,'u',d,'u-alternative')
            if rng.random()<.65:add('a','h',d,rng.choice((head_group,head_group,'train0')))
    facts=tuple(core.Fact(f'r{i:05d}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(triples))
    world=core.Map(types,roles,facts)
    pins=((SCOPE,world.scope_versions[SCOPE]),) if seed%7==0 else ()
    laws=(core.Law('law',('p','q','u'),'h',guard=('g','yes') if guarded else None,sources=train,fit_versions=pins),)
    return world,laws


def fulfill(core,world,result,schedule):
    """External synthetic observations only, in detached new Map."""
    table={o.id:o for o in result.obligations};groups={};rows=[]
    assert set(schedule.selected)==set(schedule.ordered)
    for i,ident in enumerate(schedule.ordered):
        o=table[ident]
        assert o.kind in EXTERNAL and not o.write_permitted and set(o.depends_on)<=groups.keys()
        forbidden=set(o.source_exclusions)|{groups[x] for x in o.exclude_sources_from}
        source=f'prospective-external-{i}'
        while source in forbidden:source+='x'
        groups[ident]=source
        key=f'prospective-fixture-row-{i}'
        while key in world.records:key+='x'
        rows.append(core.Fact(key,o.context,o.subject,o.predicate,o.object,source))
    return world.revise(add=tuple(rows)) if rows else world


def brute(result,cap,costs,utilities):
    """Independent exhaustive plan subsets (small cases), tie min cost."""
    plans=tuple(p for p in result.plans if p.sufficient_under_current_law_declarations and not p.requires_law_revalidation)
    if len(plans)>12:return None
    sets=[set(p.obligations) for p in plans];best=(0,0,())
    for mask in range(1<<len(plans)):
        needed=set().union(*(sets[i] for i in range(len(plans)) if mask>>i&1))
        c=sum(costs[x] for x in needed)
        if c>cap:continue
        gain=sum(utilities[p.object] for p,req in zip(plans,sets) if req<=needed)
        ids=tuple(sorted(needed))
        if gain>best[0] or gain==best[0] and (c<best[1] or c==best[1] and ids<best[2]):best=(gain,c,ids)
    return best


def run(core):
    counts={m:Counter() for m in ('greedy','exact')};by_budget={};pairs=Counter();failures=[];shapes=set();world_counts=Counter();brute_checks=0
    for seed in SEEDS:
        world,laws=world_of(core,seed);shapes.add(tuple((f.subject,f.role,f.obj) for f in world.facts))
        view=view_for(world,laws);before=world.version
        result=evidence_obligations(world,view,Query('a','h'),laws,owner=OWNER,
                                    verification_budget=BASE,extension_budget=BASE,budget=200000)
        world_counts[result.status]+=1
        rng=random.Random(seed+10_000)
        # Explicit synthetic caller estimates, not measured external energy or
        # probability. Values and costs fixed before comparing either method.
        costs={o.id:rng.randint(1,4) for o in result.obligations if o.kind in EXTERNAL}
        utilities={p.object:rng.randint(1,5) for p in result.plans}
        for obs_cap,work_cap in product(OBSERVATION_CAPS,WORK_CAPS):
            key=f'{obs_cap}/{work_cap}';by_budget.setdefault(key,{m:Counter() for m in ('greedy','exact')})
            got={}
            independent=brute(result,obs_cap,costs,utilities)
            for method in ('greedy','exact'):
                sch=schedule_evidence(result,observation_budget=obs_cap,work_budget=work_cap,
                                      costs=costs,utilities=utilities,method=method)
                assert sch.work<=work_cap and sch.observation_cost<=obs_cap
                assert not sch.write_permitted and not sch.execution_permitted
                for c in (counts[method],by_budget[key][method]):
                    c['attempts']+=1;c['logical_work']+=sch.work;c['incumbent_conditional_gain']+=sch.conditional_gain
                    c['optimal']+=sch.optimal;c['work_or_state_bound']+=sch.status=='work_or_state_bound';c['bounded_ordered_incumbent']+=sch.status=='bounded_incumbent'
                    c['revision_only']+=sch.status=='revision_required' or bool(sch.revision_values and not sch.selected)
                if sch.optimal and independent is not None:
                    brute_checks+=1
                    if (sch.conditional_gain,sch.observation_cost,sch.selected)!=independent:
                        failures.append((seed,key,method,'brute_mismatch',independent,(sch.conditional_gain,sch.observation_cost,sch.selected)))
                got[method]=sch
                # Only a complete ordered proposal is fulfilled in the
                # external synthetic test. A bounded incumbent is tested only if it has an actual
                # complete dependency order, never as an optimal claim.
                if sch.status=='work_or_state_bound' or (sch.selected and not sch.ordered):continue
                if not sch.selected:continue
                revised=fulfill(core,world,result,sch);assert world.version==before and revised.version!=before
                native=core.read(revised,laws,SCOPE,'a',budget=40000)
                actual_values={p.object for p in result.plans if supported_value(native,p.object)}
                predicted=set(sch.conditionally_completed_values)
                if not predicted<=actual_values:failures.append((seed,key,method,'conditional_gain_not_supported',sorted(predicted),sorted(actual_values),native.status))
                incidental=actual_values-predicted
                for c in (counts[method],by_budget[key][method]):
                    c['ordered_proposals_tested']+=1;c['predicted_values']+=len(predicted);c['actual_predicted_values_supported']+=len(predicted&actual_values)
                    c['incidental_values_supported']+=len(incidental);c['actual_weighted_gain']+=sum(utilities[x] for x in actual_values)
                    c['predicted_weighted_gain_executed_fixture']+=sch.conditional_gain
                    c['observation_cost_executed_fixture']+=sch.observation_cost;c['external_observations']+=len(sch.ordered)
            a,b=got['exact'],got['greedy']
            if a.conditional_gain>b.conditional_gain:pairs['exact_incumbent_higher']+=1
            elif a.conditional_gain<b.conditional_gain:pairs['greedy_incumbent_higher']+=1
            else:pairs['equal_incumbent']+=1
            if a.optimal and a.conditional_gain<b.conditional_gain:failures.append((seed,key,'exact_optimum_below_greedy'))
    # Unknown result cannot become a positive-target schedule.
    unknown=fixture(core,[(SCOPE,'a','p','b','s')],functional=('p','q','h'))
    laws=(core.Law('law',('p','q'),'h'),)
    r=evidence_obligations(unknown,view_for(unknown,laws),Query('a','h'),laws,owner=OWNER,
                           verification_budget=BASE,extension_budget=BASE,budget=4096)
    s=schedule_evidence(r,observation_budget=12,work_budget=1024)
    assert s.status=='unknown' and not s.selected and s.conditional_gain==0
    # Incomplete HKB evidence planning is not an affordable zero-truth claim.
    incomplete=evidence_obligations(unknown,view_for(unknown,laws),Query('a','h'),laws,owner=OWNER,
                                    verification_budget=BASE,extension_budget=BASE,budget=1)
    s=schedule_evidence(incomplete,observation_budget=12,work_budget=1024)
    assert s.status=='incomplete_obligation_set' and not s.selected and not s.optimal
    return {'hkb_blob_git_sha1':PIN,'fresh_worlds':len(SEEDS),'unique_structural_sets':len(shapes),'seeds':SEEDS,
            'world_results':dict(world_counts),'external_cost_model':'synthetic caller integer costs 1..4; utility 1..5, no real energy/probability',
            'observation_caps':OBSERVATION_CAPS,'work_caps':WORK_CAPS,'counts':{m:dict(c) for m,c in counts.items()},
            'by_budget':{k:{m:dict(c) for m,c in x.items()} for k,x in by_budget.items()},
            'paired_incumbents':dict(pairs),'independent_small_exact_checks':brute_checks,
            'failures':failures,'unknown_no_target':True,'incomplete_no_claim':True,
            'scope':'exact over emitted per-value AND-sets only; detached external synthetic Map revisions, conditional gain vs actual and incidental support separate; no HKB write/contact/native authorization'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['failures']:raise SystemExit(1)

if __name__=='__main__':main()
