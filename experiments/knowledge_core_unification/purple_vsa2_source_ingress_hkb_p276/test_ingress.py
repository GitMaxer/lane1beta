from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from .ingress import issue,verified_view
PIN='a'*64;OP='b'*64
split=lambda x:list(x)
enc=lambda x:[ord(x),ord(x)+1000] if x=='X' else [ord(x)]
project=lambda i:np.arange(64,dtype=np.float32)+i
def ids(t):return [i for c in split(' '+t.strip()) for i in enc(c)]
def args(t):return dict(source_pin=sha256(t.encode()).hexdigest(),tokenizer_pin=PIN,operator_pin=OP,split=split,encode=enc,project=project)
def test_repeated_occurrence_and_tamper():
 t='X X';kw=args(t);r,v=issue(t,ids(t),((1,3),(4,6)),**kw);q,s=verified_view(r,t,ids(t),expected_view=r.view_sha,**kw);assert s==((1,3),(4,6));assert np.array_equal(v,q);assert not q.flags.writeable
 with pytest.raises(ValueError):issue(t,ids(t),((1,2),(4,6)),**kw)
 with pytest.raises(ValueError):verified_view(r,t,ids(t),expected_view=r.view_sha,**(kw|{'operator_pin':'c'*64}))
 with pytest.raises(ValueError):verified_view(r,t,ids(t),expected_view=r.view_sha,**(kw|{'project':lambda i:project(i)+1}))
 with pytest.raises(ValueError):verified_view(replace(r,spans=((1,3),(1,3))),t,ids(t),expected_view=r.view_sha,**kw)
 with pytest.raises(ValueError):verified_view(r,'Y X',ids('Y X'),expected_view=r.view_sha,**kw)
 with pytest.raises(ValueError):verified_view(r,t,ids(t),expected_view='f'*64,**kw)
