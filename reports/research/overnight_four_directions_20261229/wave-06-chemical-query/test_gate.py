import math
import pytest
import torch
from gate import gate
def unit(i):
 x=torch.zeros(64);x[i]=1;return x
@pytest.mark.parametrize('a',[0.,.125,.5,.875,1.])
def test_angle(a):
 n,s=unit(0),unit(1)
 q,theta=gate(n,s,a)
 assert abs(theta-min(math.pi/3,(.25+.5*a)*math.pi/2))<1e-8
 assert torch.allclose(q.norm(),torch.tensor(1.))
 assert abs(math.acos(float(q@ n))-theta)<1e-6
 assert q[1]>0
def test_off_and_no_arbitrary_direction():
 n,s=unit(0),unit(1)
 assert torch.equal(gate(n,s,.125,enabled=False)[0],gate(n,s,.875,enabled=False)[0])
 assert torch.equal(gate(n,n,.875)[0],n)
 assert torch.equal(gate(n,-n,.875)[0],n)
@pytest.mark.parametrize('a',[-.1,1.1,float('nan'),float('inf')])
def test_invalid(a):
 with pytest.raises(ValueError):gate(unit(0),unit(1),a)
def test_invalid_shape():
 with pytest.raises(ValueError):gate(torch.zeros(64),unit(1),.5)
 with pytest.raises(ValueError):gate(unit(0),torch.ones(32),.5)
def test_no_mutation():
 n,s=unit(0),unit(1);a,b=n.clone(),s.clone();gate(n,s,.875);assert torch.equal(n,a) and torch.equal(s,b)
