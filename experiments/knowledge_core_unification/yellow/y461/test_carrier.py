import numpy as np
import pytest
from .carrier import Carrier,combine
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt

def dummy(v,status='qualified_observation'):
 return Receipt(status,'fixture','s','g','m','p','n',32,32,12,12,0.,np.asarray(v,'<f8').tobytes() if status=='qualified_observation' else None,(1,4,7))
def test_orthogonal_independent_lanes_and_immutable_field():
 c=Carrier.fixed();v=np.arange(256.)/256;z=dummy(v);a,_=combine(c,z,np.ones(64),source_pin='s',packet_sha='p',generation='g',native_sha='n');b,_=combine(c,z,np.arange(64.),source_pin='s',packet_sha='p',generation='g',native_sha='n');assert np.array_equal(a[32:],b[32:]);assert not np.array_equal(a[:32],b[:32]);assert np.isclose(np.linalg.norm(a[32:]),2**-.5);assert z.values==v.astype('<f8').tobytes()
 with pytest.raises(ValueError):combine(c,z,np.ones(64),source_pin='wrong',packet_sha='p',generation='g',native_sha='n')
 with pytest.raises(ValueError):combine(c,dummy(v,'refused'),np.ones(64),source_pin='s',packet_sha='p',generation='g',native_sha='n')
