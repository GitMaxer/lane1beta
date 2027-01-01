from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from .source_rotor_path import SegmentObservation,SourceRotorSession
from .compact_rotor_path import unpack_path

def obs(start,stamp,values,source="trial"):
    return SegmentObservation(source,start,sha256(stamp.encode()).hexdigest(),values)

def test_topology_current_receipt_and_atomic_revision():
    rng=np.random.default_rng(42);d=rng.normal(size=(64,3))*.1
    a=[obs(i*4,str(i),z)for i,z in enumerate(np.array_split(d,16))]
    r=SourceRotorSession();l=r.register("a",a);k=r.register("b",a)
    p=r.read(l);assert np.array_equal(p.segments,r.read(k).segments)
    assert unpack_path(r.read(l,packed=True)).counts==p.counts
    with pytest.raises(ValueError):r.register("wrong",a[::-1])
    with pytest.raises(ValueError):r.revise(l,2,obs(9,"bad",a[2].increments))
    assert np.array_equal(r.read(l).segments,p.segments)
    z=obs(8,"new",a[2].increments*.9);n=r.revise(l,2,z)
    q=r.read(n);assert np.array_equal(q.segments[np.arange(16)!=2],p.segments[np.arange(16)!=2])
    assert np.array_equal(r.read(k).segments,p.segments)
    with pytest.raises(ValueError):r.read(l)
    with pytest.raises(ValueError):r.revise(n,2,a[2])
    with pytest.raises(ValueError):r.read(replace(n,execution_permitted=True))
    r.retire(n)
    with pytest.raises(ValueError):r.register("a",a)
