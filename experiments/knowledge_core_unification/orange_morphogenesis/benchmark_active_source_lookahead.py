"""M346 multiple-frontier active acquisition from real held source records under equal budget.
Fixed prospective query workload sampled from the initial observed graph,
without looking at any held contents. Missing source proposals from current
qualified HDC frontier only. Environment returns exact real held record.
Compare current completion-aware ranking, path-frequency, random frontier.
No external API or autonomous natural-language fact assertion.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_oewn_relation_composition import load,oracle
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .active_source_discovery import plan_missing_sources,verify_plan
from .active_source_lookahead import plan_lookahead,verify_lookahead
def run(seed,ids,graph,sources,held):
    rng=np.random.default_rng(seed+346001);a=RelationAtlas(ids,REL,seed,1024,packed=True,packed_popcount=True);spec=[];multi=[];single=[]
    def missing(root,roles):
        front=[(root,)];missing=set()
        for role in roles:
            nxt=[]
            for path in front:
                if path[-1] not in graph:missing.add(path[-1]);continue
                nxt.extend(path+(t,) for r,t in graph[path[-1]] if r==role)
            front=sorted(set(nxt))
            if len(front)>64:return set()
        return missing
    for root in rng.permutation(sorted(graph)):
        for roles in [('hypernym','hypernym','hypernym'),('mero_part','hypernym'),('similar','hypernym'),('hypernym','hypernym')]:
            blocked=missing(root,roles)
            if len(blocked)>=2 and len(multi)<48:multi.append((str(root),roles))
            elif len(blocked)==1 and len(single)<48:single.append((str(root),roles))
        if len(multi)>=48 and len(single)>=48:break
    spec=tuple(multi+single);assert len(spec)==96
    full=dict(graph);full.update({s:set(x.edges) for s,x in held.items()});gold=[oracle(full,r,rr) for r,rr in spec];arms={}
    for mode in ('completion','frequency','lookahead','random'):
        o=TypedRelationComposition(a,sources,prepared_prefix=True,split_fallback=True,shard_fallback=True);current=dict(graph);p=o.pin();rrng=np.random.default_rng(seed+346031);stats=[];t0=time.perf_counter()
        def measure():
            n=done=nonempty=paths=exact=0
            for (root,roles),(g,un) in zip(spec,gold):
                x=o.query(root,roles,expected_pin=p);cg,cu=oracle(current,root,roles)
                # Full-graph frontier cap may hide all paths even while a
                # partial current graph still exposes a qualified subset.
                assert set(x.paths)<=set(cg)
                exact+=int(x.paths==cg and (x.status=='unresolved')==cu);n+=len(x.unresolved);paths+=len(x.paths)
                if x.status!='unresolved':
                    assert not cu
                    if not un and x.paths==g:done+=1;nonempty+=int(bool(g))
            return dict(complete_exact_full=done,complete_nonempty=nonempty,paths=paths,unresolved=n,current_exact=exact)
        stats.append(measure())
        for step in range(16):
            plan=plan_missing_sources(o,spec,expected_pin=p);assert verify_plan(o,plan,expected_pin=p)
            if not plan.ranked:break
            if mode=='completion':r=plan.ranked[0]
            elif mode=='frequency':r=min(plan.ranked,key=lambda x:(-x.blocked_paths,-x.queries,x.subject))
            elif mode=='lookahead':
                batch=plan_lookahead(o,spec,expected_pin=p,horizon=min(3,16-step));assert verify_lookahead(o,batch,expected_pin=p);r=next(x for x in plan.ranked if x.subject==batch.subjects[0])
            else:r=plan.ranked[int(rrng.integers(len(plan.ranked)))]
            assert r.subject in held and r.subject not in current
            old=p;p=o.admit_source(held[r.subject],expected_pin=p);current[r.subject]=set(held[r.subject].edges);assert not verify_plan(o,plan,expected_pin=p)
            stats.append(measure()|dict(requested=r.subject,request_immediate=r.immediate_query_gain,request_blocked_paths=r.blocked_paths,stale_rejected=True))
        arms[mode]=dict(steps=stats,seconds=time.perf_counter()-t0)
    return dict(seed=seed,queries=len(spec),budget=16,multi_frontier_queries=len(multi),single_frontier_queries=len(single),arms=arms)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();path=a.assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);h=held_rows(path,ids,g);panels=[]
    for seed in (346101,346111,346121):
        x=run(seed,ids,g,s,h);panels.append(x);print(seed,{m:v['steps'][-1] for m,v in x['arms'].items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='48 multi and 48 single frontier prospective active observation queries, bounded lookahead vs greedy completion/frequency/random, equal source budget, actual withheld OEWN packets; no semantic inference admission',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
