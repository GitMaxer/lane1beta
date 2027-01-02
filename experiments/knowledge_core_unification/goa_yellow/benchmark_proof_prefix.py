"""Equal-work-budget comparison: exact shared-prefix candidate vs strong exact baseline."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

from .extraction import EdgeRef, GraphView, SlotEvidence
from .proofs import Query, Rule, reason


IDENTITY = dict(current_owner='owner',current_generation='generation',
                current_scope_version='scope-version')


def panel(width, n_rules, seed, *, overlap):
    """All candidates are exact typed paths on the same closed synthetic slots."""
    rng=random.Random(seed)
    rows=defaultdict(list)
    final='z'
    left=tuple(f'b{i}' for i in range(width))
    right=tuple(f'c{i}' for i in range(width))
    rules=[]
    def add(a,p,d):
        i=sum(map(len,rows.values()))
        rows[a,p].append(EdgeRef(f'{i:05d}',a,p,d,'ctx',f's{i%7}',
                                'generation',functional=False,scope_version='scope-version'))
    # Every arm shares the exact same query-local view for a given fixture.
    # Overlap families use a deep common prefix; disjoint families use distinct
    # prefixes and honestly retain cache analysis overhead.
    for i in range(n_rules):
        p,q=('p','q') if overlap else (f'p{i}',f'q{i}')
        leaf=f'r{i}'
        if i==0 or not overlap:
            for b in left:
                add('a',p,b)
                for c in right:
                    if rng.random()<.65:
                        add(b,q,c)
                rows.setdefault((b,q),[])
        for c in right:
            add(c,leaf,final)
        rules.append(Rule(f'rule{i:02d}','head',(p,q,leaf)))
    rows['a','head']=[]
    edges=[];slots=[]
    for (a,p),group in sorted(rows.items()):
        edges.extend(group)
        slots.append(SlotEvidence(a,p,False,'observed' if group else 'missing',tuple(e.id for e in group)))
    view=GraphView('owner','generation','ctx','scope-version',tuple(edges),tuple(slots),True,'complete')
    return view,tuple(rules)


def comparable(r):
    return (r.status,r.reason,r.witnesses,r.conflicts,r.unresolved,r.complete)


def run():
    groups={}
    for overlap in (True,False):
        for width,n_rules in ((4,4),(8,8),(12,16),(16,16)):
            cases=[]
            for seed in range(3):
                view,rules=panel(width,n_rules,9207+seed,overlap=overlap)
                if len(view.edges)>4096: continue
                q=Query('a','head')
                base=reason(view,q,rules,budget=100000,shared_prefix=False,**IDENTITY)
                cache=reason(view,q,rules,budget=100000,shared_prefix=True,**IDENTITY)
                assert base.status==cache.status=='derived'
                assert comparable(base)==comparable(cache)
                # Identical tight budget, set without consulting candidate.
                budget=max(0,base.work-1)
                tight_a=reason(view,q,rules,budget=budget,shared_prefix=False,**IDENTITY)
                tight_b=reason(view,q,rules,budget=budget,shared_prefix=True,**IDENTITY)
                assert tight_a.work<=budget and tight_b.work<=budget
                if tight_b.status=='derived': assert comparable(tight_b)==comparable(base)
                # Alternate order to limit timing bias; report local wall time,
                # not whole-system physical speed or learned routing benefit.
                times={False:[],True:[]}
                for repeat in range(8):
                    for mode in ((False,True) if repeat%2==0 else (True,False)):
                        t=perf_counter()
                        result=reason(view,q,rules,budget=100000,shared_prefix=mode,**IDENTITY)
                        times[mode].append(perf_counter()-t)
                        assert comparable(result)==comparable(base)
                cases.append({'edges':len(view.edges),'slots':len(view.slots),'baseline_work':base.work,
                              'shared_work':cache.work,'budget':budget,'baseline_tight':tight_a.status,
                              'shared_tight':tight_b.status,'baseline_seconds_median':median(times[False]),
                              'shared_seconds_median':median(times[True])})
            groups[f'{"overlap" if overlap else "disjoint"}-{width}-{n_rules}']=cases
    return {'groups':groups,'scope':'exact synthetic read-only proof traversal, no native or learned improvement',
            'equal_semantic_outputs':sum(map(len,groups.values())),
            'tight_budget_baseline_complete':sum(c['baseline_tight']=='derived' for a in groups.values() for c in a),
            'tight_budget_shared_complete':sum(c['shared_tight']=='derived' for a in groups.values() for c in a),
            'recommendation':'optional candidate for genuinely overlapping rule prefixes only; default remains strong uncached baseline'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output');args=ap.parse_args()
    result=run();content=json.dumps(result,indent=2,sort_keys=True)+'\n'
    if args.output: Path(args.output).write_text(content)
    print(content,end='')

if __name__=='__main__': main()
