import numpy as np
from .benchmark_hmt2_held_morphology import allocation,triples,metrics

def test_global_lemma_token_address_disjoint_partitions():
    groups,_=allocation({'test':[('past','abc',1,2),('past','xx',3,4)],'dev':[('past','abc',10,11),('past','different',3,7),('past','good',5,6)],'train':[('past','good',20,21),('past','old',8,9),('past','old2',12,13)]},1)
    selected=[r for g in groups.values()for rr in g.values()for r in rr];assert len({r[1]for r in selected})==len(selected);assert len({i for r in selected for i in r[2:]})==2*len(selected)
    b=np.tile(np.arange(5),(10,8,1))+np.arange(10)[:,None,None];b[4]=b[0]
    used=set();r1,_=triples({'role':[('role',str(i),2*i,2*i+1) for i in range(3)]},dict(enumerate(range(10))),b,used)
    # Exact alias is filtered even though token IDs differ.
    assert len(used)==4
    assert len(r1)==0

def test_metrics_counts_changes_not_only_net():
    assert metrics([1,1,-1,0],[1,-1,1,1],[1,1,1,0])==dict(n=3,old=2,new=2,gain=1,loss=1)
