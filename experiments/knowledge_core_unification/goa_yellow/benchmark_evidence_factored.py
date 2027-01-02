"""Mandatory-core conditioned exact component scheduler, fresh actual HKB."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from .benchmark_proofs_hkb import load_core,PIN
from .benchmark_evidence_components import prepare,cluster_world,world_of,fulfill,brute
from .benchmark_evidence_obligations import supported_value
from .evidence_schedule import schedule_evidence

SEEDS=tuple(range(114101,114133))
MODES=('greedy','exact','components','factored_components')


def compare(core,world,laws,result,costs,utilities,obs_cap,work_cap):
    oracle=brute(result,obs_cap,costs,utilities);rows={};errors=[]
    for m in MODES:
        x=schedule_evidence(result,observation_budget=obs_cap,work_budget=work_cap,
                            costs=costs,utilities=utilities,method=m)
        assert x.work<=work_cap and x.observation_cost<=obs_cap and not x.write_permitted and not x.execution_permitted
        checked=x.optimal and oracle is not None
        if checked and (x.conditional_gain,x.observation_cost,x.selected)!=oracle:
            errors.append((m,'brute_mismatch',oracle,(x.conditional_gain,x.observation_cost,x.selected)))
        predicted=set(x.conditionally_completed_values);actual=set()
        if x.ordered:
            new=fulfill(core,world,result,x)
            native=core.read(new,laws,'scope','a',budget=40000)
            actual={p.object for p in result.plans if supported_value(native,p.object)}
            if not predicted<=actual:errors.append((m,'conditional_gain_not_supported',sorted(predicted),sorted(actual)))
        rows[m]={'gain':x.conditional_gain,'cost':x.observation_cost,'work':x.work,'optimal':x.optimal,
                 'bounded':x.status=='bounded_incumbent','ordered':bool(x.ordered),'components':x.component_count,
                 'factored_count':x.factored_common_count,'factored_cost':x.factored_common_cost,
                 'predicted':len(predicted) if x.ordered else 0,'confirmed':len(predicted&actual),
                 'incidental':len(actual-predicted),'actual_weighted_gain':sum(utilities[v] for v in actual),'brute_checked':bool(checked)}
    opt=[(r['gain'],r['cost']) for r in rows.values() if r['optimal']]
    if len(set(opt))>1:errors.append(('exact_modes_disagree',opt))
    return rows,errors


def summarize(rows):
    totals={m:Counter() for m in MODES};paired={m:Counter() for m in MODES[:-1]}
    for row in rows:
        for m,d in row.items():
            c=totals[m];c['attempts']+=1
            for k in ('gain','cost','work','optimal','bounded','ordered','predicted','confirmed','incidental','actual_weighted_gain','brute_checked'):c[k]+=d[k]
            c['factored_cases']+=d['factored_count']>0;c['factored_obligations']+=d['factored_count']
        a=row['factored_components']
        for m in MODES[:-1]:
            b=row[m];p=paired[m]
            p['factored_higher' if a['gain']>b['gain'] else 'control_higher' if a['gain']<b['gain'] else 'equal_gain']+=1
            p['factored_optimal_only']+=a['optimal'] and not b['optimal'];p['control_optimal_only']+=b['optimal'] and not a['optimal']
    return {m:dict(c) for m,c in totals.items()},{m:dict(c) for m,c in paired.items()}


def run(core):
    rows=[];errors=[];world_status=Counter()
    for seed in SEEDS:
        w,laws=world_of(core,seed);r,costs,utils=prepare(w,laws,seed);world_status[r.status]+=1
        for obs,work in product((3,6,9,12,16),(1024,12000)):
            data,err=compare(core,w,laws,r,costs,utils,obs,work);rows.append(data);errors.extend((seed,obs,work,*e) for e in err)
    scaling={}
    for n,connected,seed in product((4,8,12,16),(False,True),(115101,115107)):
        w,laws=cluster_world(core,n,3,seed,connected);r,costs,utils=prepare(w,laws,seed)
        assert r.status=='obligations' and len(r.plans)==3*n
        for obs,work in product((8,16,24),(4096,24000,120000)):
            data,err=compare(core,w,laws,r,costs,utils,obs,work)
            key=f'{"connected" if connected else "disjoint"}-{n}-{seed}-{obs}-{work}'
            scaling[key]=data;errors.extend((key,*e) for e in err)
    return {'hkb_blob_git_sha1':PIN,'fresh_world_seeds':SEEDS,'world_status':dict(world_status),
            'fresh_summary':summarize(rows),'cluster_scaling':scaling,
            'cluster_regime_summary':{kind:summarize([r for k,r in scaling.items() if k.startswith(kind+'-')]) for kind in ('connected','disjoint')},
            'failures':errors,'scope':'actual pinned HKB emitted evidence AND-sets, exact mandatory common core paid once; residual disjoint components only; detached external synthetic closure, no actual HKB write/contact/native authorization'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['failures']:raise SystemExit(1)

if __name__=='__main__':main()
