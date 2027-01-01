import copy,struct
import torch,numpy as np,pytest
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y529.compiled import compile,compare
def test_exact_existing_sha_and_immutable_alias():
 t=torch.tensor([0.,-0.,float('nan')],dtype=torch.float32);a={'b':(None,-0.,False,3),'x':t,'shared':t}
 ref=compile(a);assert ref.sha==data_sha256(a) and compare(ref,a)['equal'] and ref.tensors==1
 t[1]=0.;assert not compare(ref,a)['equal'] and ref.sha!=data_sha256(a)
def test_mixed_typed_keys():
 a={(1,'c'):(3,4),True:'a',3.4:b'x','s':[1,1.]};r=compile(a);assert r.sha==data_sha256(a) and compare(r,copy.deepcopy(a))['equal']
 b=dict(a);del b[True];b[1]='a';assert not compare(r,b)['equal']
def test_stride_and_chunk():
 a=torch.arange(16,dtype=torch.float64).reshape(4,4).t();r=compile(a);assert r.sha==data_sha256(a) and compare(r,a.contiguous())['equal']
def test_random_oracle():
 rng=np.random.default_rng(12829)
 for _ in range(50):
  a={'t':torch.tensor(rng.integers(0,255,(4,4)),dtype=torch.uint8).t(),'s':[int(rng.integers(0,100)),float(rng.random())]}
  r=compile(a);assert r.sha==data_sha256(a) and compare(r,a)['equal']
  a['t'][0,1]^=1;assert not compare(r,a)['equal']
