import copy,struct
import torch,numpy as np,pytest
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y528.exact_tree import compare
def test_tensor_signed_zero_nan_and_type():
 x=torch.tensor([0.,-0.,float('nan')],dtype=torch.float32);a={'x':x,'v':(-0.,None,False,3)}
 b=copy.deepcopy(a);assert compare(a,b)['equal'] and data_sha256(a)==data_sha256(b)
 b['x'][1]=0.;assert not compare(a,b)['equal'] and data_sha256(a)!=data_sha256(b)
 b=copy.deepcopy(a);b['v']=(0.,None,False,3);assert not compare(a,b)['equal']
def test_alias_refuse_even_equal():
 x=torch.ones(5);assert compare({'x':x},{'x':x.view(-1)})['reason']=='aliased_before_image'
def test_dict_key_and_sequence_typed():
 assert not compare({1:'x'},{True:'x'})['equal']
 assert not compare({'a':[1]},{'a':(1,)})['equal']
 assert compare({'b':2,'a':1},{'a':1,'b':2})['equal']
def test_random_exact_hash_oracle():
 rng=np.random.default_rng(12828)
 for _ in range(50):
  a={'t':torch.tensor(rng.integers(0,255,(4,4)),dtype=torch.uint8).t(),'s':[int(rng.integers(0,100)),float(rng.random())]}
  b=copy.deepcopy(a);assert compare(a,b)['equal'] and data_sha256(a)==data_sha256(b)
  b['t'][0,1]^=1;assert not compare(a,b)['equal'] and data_sha256(a)!=data_sha256(b)

def test_logical_stride_same_as_contiguous():
 a=torch.arange(16,dtype=torch.float64).reshape(4,4).t();b=a.contiguous().clone()
 assert compare(a,b)['equal'] and data_sha256(a)==data_sha256(b)
