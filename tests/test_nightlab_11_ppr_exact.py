"""PPR query-local ratios must preserve the prior ordered scalar recurrence."""
import math
import random
import struct
from collections import Counter

import pytest

from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def _sha(d):return data_sha256(export_runtime_tree(d))


def _reference_episode(d,seeds,alpha,n,top_k):
    mass=Counter(seeds)
    total=sum(float(mass[k]) for k in sorted(mass))
    p0={k:float(mass[k])/total for k in sorted(mass)}
    curr=dict(p0);parents={k:k for k in p0}
    for _ in range(n):
        nxt={k:(1.-alpha)*v for k,v in p0.items()}
        for u,pu in sorted(curr.items()):
            if pu<1e-6:continue
            neighbors=sorted((v,w) for v,w in d.ppr_adj.get(u,{}).items() if v in d.episodes_vsa)
            neighbors,total=d._ppr_weight_normalization(neighbors)
            if not neighbors:
                nxt[u]=nxt.get(u,0.)+alpha*pu
                continue
            for v,w in neighbors:
                nxt[v]=nxt.get(v,0.)+alpha*pu*(w/max(1e-6,total))
                if v not in parents and u in parents:parents[v]=u
        curr=nxt
    ranked=sorted(curr.items(),key=lambda kv:(-kv[1],kv[0]))[:max(1,top_k)]
    path=[]
    for eid,_ in ranked:
        if eid in p0 or eid not in parents:continue
        chain=[eid];cur=eid
        while cur in parents and parents[cur]!=cur:
            cur=parents[cur];chain.append(cur)
        if cur not in p0:continue
        candidate=list(reversed(chain))[:8]
        if not path:path=candidate
        if len(candidate)>=3:path=candidate;break
    return [i for i,_ in ranked],[round(float(v),5) for _,v in ranked],path


def _graph(n=64):
    d=SBCVSAShardedHippocampus(seed=7)
    for i in range(n):
        d.store_composite_episode([tuple((i*3+j+k*7)%64 for k in range(16)) for j in range(4)],
                                  salience=1.)
    rng=random.Random(123)
    for i in range(n):
        for offset in (3,7,17,31):
            j=(i+offset)%n
            if i!=j:d.link_episodes(i,j,rng.choice([.125,.25,.5,1.]),bidirectional=False)
    return d


@pytest.mark.parametrize('edges',[[],[(1,.25),(2,.75)],[(1,1e308),(2,1e308)],[(1,1e-12)],[(1,0.01),(2,0.01)]])
def test_query_local_ratios_are_exact_previous_scalar_arithmetic(edges):
    d=_graph(3);old,total=d._ppr_weight_normalization(edges)
    expected=[(k,struct.pack('<d',w/max(1e-6,total))) for k,w in old]
    now=d._ppr_normalized_neighbors(edges)
    assert [(k,struct.pack('<d',w)) for k,w in now]==expected


@pytest.mark.parametrize('n_iters',[1,3,15,30])
def test_real_episode_graph_ties_and_mutation_keep_exact_reference(n_iters):
    d=_graph();seeds=[0,3,0]
    for mutation in range(3):
        before=_sha(d)
        for k in [1,5,64]:
            for alpha in [.05,.85,.95]:
                out=d.ppr_associative_recall(seed_episode_ids=seeds,max_iters=n_iters,top_k=k,damping=alpha)
                expect=_reference_episode(d,seeds,alpha,n_iters,k)
                assert (out['ranked_episode_ids'],out['ranked_scores'],out['multi_hop_chain_ids'])==expect
        assert _sha(d)==before
        if mutation==0:d.link_episodes(0,15,1e308,bidirectional=False);d.link_episodes(0,16,1e308,bidirectional=False)
        elif mutation==1:d._evict_episode(16)


def test_ppr_concept_graph_native_tie_and_mutation_no_derived_persistent_cache():
    d=SBCVSAShardedHippocampus(seed=5)
    for i,c in enumerate(('a','b','c','d','e')):
        d.store_composite_episode([(i,)*16]*4,concepts=[c])
    d.bind_concept_edge('a','c',.8); d.bind_concept_edge('a','b',.8)
    d.bind_concept_edge('c','e',.8); d.bind_concept_edge('b','d',.8)
    before=_sha(d);report=d.ppr_associative_recall(seed_concepts=['a'],max_iters=15)
    assert report['concept_chain']==['a','b','d'] and _sha(d)==before
    d.bind_concept_edge('a','c',2.);d.bind_concept_edge('c','e',2.)
    changed=_sha(d);fresh=d.ppr_associative_recall(seed_concepts=['a'],max_iters=15)
    assert fresh['concept_chain']==['a','c','e'] and _sha(d)==changed
