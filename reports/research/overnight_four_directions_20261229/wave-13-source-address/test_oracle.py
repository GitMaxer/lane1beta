import json
from pathlib import Path
import pytest,torch
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from oracle import *
from router import binary_neighbors,budgeted,rank_ref
HERE=Path(__file__).parent
@pytest.mark.parametrize('seed',[153,154])
def test_actual_native_parity_and_rank(seed):
    file=HERE/f'address_scale_{seed}.json';rows=run(file)
    assert len(rows)==30
    for r in rows:
        if r['score']['rank'] is not None:
            assert r['score']['tie'][0]<=r['score']['rank']<=r['score']['tie'][1]
        assert all(not x['vote'] or x['reachable'] for x in r['detail'])
@pytest.mark.parametrize('seed',[1,2,3])
def test_binary_probes_and_budget(seed):
    d=SBCVSAShardedHippocampus(seed=seed)
    g=torch.Generator().manual_seed(seed)
    codes=[]
    for i in range(25):
        q=[d.vector_to_block_code(torch.randint(2,(128,),generator=g).float(),s) for s in range(4)]
        d.store_composite_episode(q,salience=.5);codes.append(q)
    for q in codes:
        n=binary_neighbors(d,q[2]);assert d._lsh_bucket(q[2]) in n
        assert len(n)==len(set(n))
        _,_,_,a=raw_scan(d,q,buckets(d,q,.7));_,_,_,b=raw_scan(d,q,budgeted(d,q,.7));assert b<=a

def test_tie_rank_excludes_rounded_false_tie():
    scores={10:.25001,4:.25000,2:.25000,0:.24999}
    assert rank(scores,4)['rank']==3 and rank(scores,4)['tie']==[2,3]
    assert rank(scores,2)['rank']==2 and rank(scores,2)['tie']==[2,3]
    assert rank(scores,10)['tie']==[1,1]

def test_stale_bucket_no_vote():
    d=SBCVSAShardedHippocampus(seed=1);q=[tuple([0]*16)]*4
    i=d.store_composite_episode(q,salience=.5);bucket=d._lsh_bucket(q[0])
    d.shard_buckets[0][bucket].insert(0,(i,q[0],.99))
    scores,hits,seen,n=raw_scan(d,q,buckets(d,q,.7))
    assert hits[i]=={0,2,3} or hits[i]=={0,1,2,3}
    assert n==d.retrieve_multiprobe(q,.7)['inspected_records']

def test_rerank_never_adds_unseen_owner():
    t,s=rank_ref({1:.8},{1:torch.zeros(128),2:torch.ones(128)},torch.ones(128))
    assert t==[1] and 2 not in s
