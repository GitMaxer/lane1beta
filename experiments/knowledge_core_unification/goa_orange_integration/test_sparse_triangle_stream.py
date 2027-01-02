import numpy as np
import pytest
from .sparse_triangle_stream import encode_sparse_triangle_stream,decode_sparse_triangle_stream,_header
from .progressive_triangle_wire import encode_triangle_prefix_stream
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import _pack

def test_exact_canonical_header_choices_and_stream_parity():
    rng=np.random.default_rng(25401);p=rng.dirichlet([1,1,1],size=64)
    assert _header((1,)*64)==b'\1'
    assert _header(tuple(int(i%2==0)for i in range(64)))[0]==254
    assert _header((3,)+(0,)*63)[0]==253
    assert _header(tuple(i%16 for i in range(64)))[0]==255
    k=np.zeros(64,dtype=int);es=[]
    for i in range(16):
        k[(np.arange(64)+i)%3==0]+=1
        es.append(triangular_envelope(p,k))
    es=tuple(es);wire=encode_sparse_triangle_stream(es)
    assert decode_sparse_triangle_stream(wire)==es and len(wire)<len(encode_triangle_prefix_stream(es))
    for bad in (wire+b'\0',wire[:-1],b'BAD!'+wire[4:]):
        with pytest.raises(ValueError):decode_sparse_triangle_stream(bad)
    # Valid numeric delta but redundant uniform dense header.
    bad=b'GTQ2'+bytes((1,1,255))+_pack((1,),(5,))+b'\0'
    with pytest.raises(ValueError):decode_sparse_triangle_stream(bad)
