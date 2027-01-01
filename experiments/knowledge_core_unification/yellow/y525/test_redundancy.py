import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y525.redundancy import optimize,loss_profile,deficiency
def test_same_number_batches_more_recoverable():
 m=np.zeros(128,dtype=bool);m[:4]=True
 # two measured poles and ordinal; use spare slots to give other batch independent support.
 a=optimize(m,[(0,1),(3,)],3);assert len(a.base)==len(a.proposed)==2 and a.exact
 assert a.profile_base==(2,1) and a.profile_new==(0,0) and all(len(b)<=3 for b in a.proposed)
def test_one_batch_loss_impossible():
 m=np.zeros(128,dtype=bool);m[:4]=True
 a=optimize(m,[(0,1,3)],7);assert a.profile_base==a.profile_new==(3,)
 with pytest.raises(ValueError):optimize(m,[(0,)],7)
def test_structural_one_hot():
 m=np.zeros(128,dtype=bool);m[[0,3]]=True
 assert deficiency(m,[])==1 and deficiency(m,[3])==0

def test_duplicate_read_consistency():
 from experiments.knowledge_core_unification.yellow.y499.test_simplex import fixture
 from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
 from experiments.knowledge_core_unification.yellow.y525.reconstruct import reconstruct
 m,q=fixture();p=PacketPin.capture(q,m);h=q.packet.h().ravel();ids=np.flatnonzero(h>0).tolist()
 rows=[dict(position=i,value=h[i],receipt_sha='a'*64,slot=(j,0)) for j,i in enumerate(ids)]
 rows.append(dict(position=ids[0],value=h[ids[0]],receipt_sha='b'*64,slot=(0,0)))
 assert reconstruct(q,m,p,rows,scope='synthetic_fixture').status=='synthetic_fixture'
 rows[-1]['value']+=.01
 with pytest.raises(ValueError):reconstruct(q,m,p,rows)
