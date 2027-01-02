"""Exact overlap-component Pareto scheduling on fresh actual HKB plans."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random

from .benchmark_proofs_hkb import load_core,OWNER,PIN
from .benchmark_source_support import BASE,view_for
from .benchmark_evidence_schedule import world_of,fulfill,brute
from .benchmark_evidence_obligations import supported_value
from .evidence_obligations import evidence_obligations
from .evidence_schedule import EXTERNAL,schedule_evidence
from .proofs import Query

SCOPE='scope'
SEEDS=tuple(range(112101,112141))
MODES=('greedy','exact','components')
WORK_CAPS=(1024,12000)
OBS_CAPS=(1,3,6,9,12,16)


def cluster_world(core,n_clusters,n_outputs,seed,connected):
    rng=random.Random(seed);types={'a':'A','yes':'Flag'};triples=[]
    roles=(core.Role('p','A','B',False),core.Role('q','B','C',False),
           core.Role('u','C','D',True),core.Role('h','A','D',False),core.Role('g','A','Flag',True))
    def add(a,p,b,s):triples.append((a,p,b,s))
    # Connected negative control: every plan needs the same training-blocked
    # guard under the same existing head group; cannot decompose safely.
    if connected:add('a','g','yes','train0')
    for i in range(n_clusters):
        b=f'b{i:03d}';types[b]='B';add('a','p',b,'train0')
        head='head-common' if connected else f'head-{i:03d}'
        for j in range(n_outputs):
            c=f'c{i:03d}-{j}';d=f'd{i:03d}-{j}';types[c]='C';types[d]='D'
            add(b,'q',c,'train1' if rng.random()<.45 else 'safe-q')
            add(c,'u',d,'safe-u')
            add('a','h',d,head)
    facts=tuple(core.Fact(f'r{i:05d}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(triples))
    w=core.Map(types,roles,facts)
    laws=(core.Law('law',('p','q','u'),'h',guard=('g','yes') if connected else None,sources=('train0','train1')),)
    return w,laws


def prepare(world,laws,seed):
    v=view_for(world,laws)
    result=evidence_obligations(world,v,Query('a','h'),laws,owner=OWNER,
                                verification_budget=BASE,extension_budget=BASE,budget=500000)
    rng=random.Random(seed+1_000_000)
    costs={o.id:rng.randint(1,4) for o in result.obligations if o.kind in EXTERNAL}
    utilities={p.object:rng.randint(1,5) for p in result.plans}
    return result,costs,utilities


def compare(core,world,laws,result,costs,utilities,obs_cap,work_cap):
    rows={};errors=[];independent=brute(result,obs_cap,costs,utilities)
    for m in MODES:
        x=schedule_evidence(result,observation_budget=obs_cap,work_budget=work_cap,
                            costs=costs,utilities=utilities,method=m)
        assert x.work<=work_cap and x.observation_cost<=obs_cap and not x.write_permitted and not x.execution_permitted
        oracle_checked=bool(x.optimal and independent is not None)
        if oracle_checked and (x.conditional_gain,x.observation_cost,x.selected)!=independent:
            errors.append((m,'brute_mismatch',independent,(x.conditional_gain,x.observation_cost,x.selected)))
        predicted=set(x.conditionally_completed_values);actual=set()
        if x.ordered:
            new=fulfill(core,world,result,x)
            native=core.read(new,laws,SCOPE,'a',budget=40000)
            actual={p.object for p in result.plans if supported_value(native,p.object)}
            if not predicted<=actual:errors.append((m,'conditional_gain_not_supported',sorted(predicted),sorted(actual)))
        rows[m]={'gain':x.conditional_gain,'cost':x.observation_cost,'work':x.work,'optimal':x.optimal,
                 'ordered':bool(x.ordered),'bounded':x.status=='bounded_incumbent','status':x.status,
                 'component_count':x.component_count,'largest_component':x.largest_component,
                 'predicted':len(predicted) if x.ordered else 0,'confirmed':len(predicted&actual),
                 'incidental':len(actual-predicted),'actual_weighted_gain':sum(utilities[v] for v in actual),'brute_checked':oracle_checked}
    if rows['exact']['optimal'] and rows['components']['optimal']:
        if (rows['exact']['gain'],rows['exact']['cost'])!=(rows['components']['gain'],rows['components']['cost']):
            errors.append(('exact_vs_components','optimal_mismatch'))
    return rows,errors


def summarize(rows):
    counts={m:Counter() for m in MODES};paired=Counter()
    for row in rows:
        for m,d in row.items():
            c=counts[m];c['attempts']+=1
            for k in ('gain','cost','work','optimal','ordered','bounded','predicted','confirmed','incidental','actual_weighted_gain','brute_checked'):c[k]+=d[k]
        a,b=row['components'],row['exact'];g=row['greedy']
        paired['components_higher' if a['gain']>b['gain'] else 'global_higher' if a['gain']<b['gain'] else 'equal_gain']+=1
        paired['components_optimal_only']+=a['optimal'] and not b['optimal']
        paired['global_optimal_only']+=b['optimal'] and not a['optimal']
        paired['components_over_greedy_gain']+=a['gain']>g['gain']
        paired['greedy_over_components_gain']+=g['gain']>a['gain']
    return {m:dict(c) for m,c in counts.items()},dict(paired)


def run(core):
    rows=[];errors=[];world_status=Counter();component_hist=Counter();by_components={}
    for seed in SEEDS:
        world,laws=world_of(core,seed);result,costs,utils=prepare(world,laws,seed);world_status[result.status]+=1
        for obs,work in product(OBS_CAPS,WORK_CAPS):
            row,err=compare(core,world,laws,result,costs,utils,obs,work);rows.append(row)
            errors.extend((seed,obs,work,*e) for e in err)
            n=row['components']['component_count'];component_hist[n]+=1
            by_components.setdefault('single' if n==1 else 'multiple' if n>1 else 'none_or_preprocess_bound',[]).append(row)
    total,paired=summarize(rows)
    scaling={}
    for n,connected,seed in product((4,8,12,16),(False,True),(113101,113107)):
        world,laws=cluster_world(core,n,3,seed,connected);result,costs,utils=prepare(world,laws,seed)
        assert result.status=='obligations' and len(result.plans)==3*n
        for obs,work in product((8,16,24),(4096,24000,120000)):
            row,err=compare(core,world,laws,result,costs,utils,obs,work)
            key=f'{"connected" if connected else "disjoint"}-{n}-{seed}-{obs}-{work}'
            scaling[key]=row;errors.extend((key,*e) for e in err)
    scales={kind:summarize([r for k,r in scaling.items() if k.startswith(kind+'-')]) for kind in ('connected','disjoint')}
    return {'hkb_blob_git_sha1':PIN,'fresh_world_seeds':SEEDS,'world_status':dict(world_status),
            'observation_caps':OBS_CAPS,'work_caps':WORK_CAPS,'total':total,'paired':paired,
            'component_count_histogram':dict(component_hist),'by_overlap_regime':{k:summarize(v) for k,v in by_components.items()},
            'cluster_scaling':scaling,'cluster_regime_summary':scales,'failures':errors,
            'scope':'actual pinned HKB emitted evidence AND-sets with synthetic caller costs/utilities; exact component Pareto only across disjoint obligations; detached external test revisions, no HKB/native authorization'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['failures']:raise SystemExit(1)

if __name__=='__main__':main()
