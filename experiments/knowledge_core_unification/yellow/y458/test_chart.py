import numpy as np
import torch
from .chart import SourceChart
from hashlib import sha256
from types import SimpleNamespace
import pytest

def test_exact_orthogonal_chart_refuses_mutation():
 q=np.eye(64,2);b=q.astype('<f8').tobytes();names=('a','b');owner=object();m=SimpleNamespace(generation='g',owner=owner);lex=SimpleNamespace(tokenizer_sha='t');pins=tuple(SimpleNamespace(qualified=SimpleNamespace(address=(0,0,0,0,0,n,0)),owner_ref=owner,owner_instance=id(owner)) for n in names)
 s=SourceChart(names,b,'g','t',pins,sha256(b+b't'+str(names).encode()+b'g').hexdigest());s.verify(lex,m)
 x=np.ones((64,2));x=x.astype('<f8').tobytes();a=SourceChart(names,x,'g','t',pins,sha256(x+b't'+str(names).encode()+b'g').hexdigest())
 with pytest.raises(ValueError):a.verify(lex,m)
 with pytest.raises(ValueError):s.verify(lex,SimpleNamespace(generation='g',owner=object()))
