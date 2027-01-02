import json
from pathlib import Path
import torch,pytest
from oracle import build,buckets,raw_scan
from router import binary_neighbors
from multiview import rotate,dual_search,view_index
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
HERE=Path(__file__).parent

def test_second_view_disjoint_sampled_coordinates():
    idx={(i*17+2*13)%128 for i in range(16)}
    alt={(i-64)%128 for i in idx}
    assert len(idx)==len(alt)==16 and not idx&alt
    x=torch.arange(128);assert torch.equal(rotate(rotate(x)),x)

@pytest.mark.parametrize('seed',[153,154])
def test_actual_matched_budget(seed):
    r=json.loads((HERE/'multiview.json').read_text())
    rows=[x for x in r if x['seed']==seed]
    assert len(rows)==15
    for v in rows:
        assert v['matched']['cost']<=v['original_cost']
        assert set(v['matched']['top'])<=set(v['matched']['ids'])
        assert set(v['dual']['top'])<=set(v['dual']['ids'])

def test_binary_neighborhood_exact_legal_flips():
    d=SBCVSAShardedHippocampus()
    y=torch.zeros(128);q=d.vector_to_block_code(y,2)
    got=binary_neighbors(d,q)
    for i in range(8):
        x=y.clone();x[(i*17+2*13)%128]=1
        z=d.vector_to_block_code(x,2)
        b=d._lsh_bucket(z) if i<4 else (z[4]*131+z[5]*37+z[6]*7+z[7])%d.n_lsh_buckets
        assert b in got

def test_two_views_share_physical_shard_inspection():
    d=SBCVSAShardedHippocampus(seed=3);g=torch.Generator().manual_seed(3);rows=[];source={}
    for i in range(8):
        y=torch.randint(2,(128,),generator=g).float();source[i]=y
        q=[d.vector_to_block_code(torch.rand(128,generator=g),s) for s in range(4)]
        q[2]=d.vector_to_block_code(y,2);eid=d.store_composite_episode(q,salience=.5);assert eid==i
        rows.append(dict(eid=i,salience=.5,aux=[list(x) for x in q]))
    idx=dict(n_shards=d.n_shards,n_blocks=d.n_blocks,block_len=d.block_len,shard_capacity=d.shard_capacity,n_lsh_buckets=d.n_lsh_buckets,role_codes=d.role_codes,owners=rows)
    alt=view_index(idx,source)
    for i in source:
        q=list(d.episode_slot_codes[i]);q1=list(q);q1[2]=alt.vector_to_block_code(rotate(source[i]),2)
        a=dual_search(d,alt,q,q1,.8,source,source[i],True)
        _,_,_,n=raw_scan(d,q,buckets(d,q,.8))
        assert a['native_cost']==n and a['cost']<=n
        assert all(1<=x<=4 for x in a['shard_hits'].values())
