import struct
import numpy as np,torch,pytest
from ziwago.organism.trainer_handoff import data_sha256,HandoffError
from experiments.knowledge_core_unification.yellow.y532.fast_digest import fast_sha256
def test_existing_exact_types():
 floats=[struct.unpack('>d',bytes.fromhex(x))[0] for x in ('8000000000000000','7ff8000000000001','fff8000000000003','0000000000000001','7ff0000000000000')]
 t=torch.tensor([0.,-0.,float('nan')],dtype=torch.float32)
 d={'floats':floats,'mix':(None,True,False,-3,27,'hé',b'abc',floats[0],{'a':[1,2,3]}),'t':t,'t2':t,'dict':{(1,'x'):True,3.4:3}}
 assert fast_sha256(d)==data_sha256(d)
def test_random_and_strided_tensors():
 rng=np.random.default_rng(12832)
 for _ in range(60):
  a={'t':torch.tensor(rng.integers(0,255,(4,4)),dtype=torch.uint8).t(),'i':rng.integers(-100,100,30).tolist(),'f':rng.normal(size=31).tolist(),'s':[None,False,'x',b'y'],'d':{str(i):float(rng.random()) for i in range(20)}}
  assert fast_sha256(a)==data_sha256(a)
  b={k:a[k] for k in reversed(list(a))};assert fast_sha256(b)==data_sha256(b)
def test_raw_bit_sensitivity():
 a={'v':torch.tensor([0.,-0.])};b={'v':torch.tensor([0.,0.])}
 assert fast_sha256(a)!=fast_sha256(b) and fast_sha256(a)==data_sha256(a)
def test_reject_unsupported():
 with pytest.raises(HandoffError):fast_sha256({'a':object()})
