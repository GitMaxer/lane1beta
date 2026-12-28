import numpy as np
from hashlib import sha256
import pytest
from ziwago.research.spike_block_archive import encode,SpikeBlockArchive
def test_block_archive_exact_slice_and_authenticated():
    rng=np.random.default_rng(42);e=rng.random((89,3,2,17))<.08;o=rng.random((89,3))>.1;e[~o]=False
    a=sha256(b"source").digest();blob=encode(e,o,source_anchor=a,start_tick=22,chunk=16)
    q=SpikeBlockArchive(blob,source_anchor=a,packet_sha256=sha256(blob).hexdigest())
    x,y,used=q.read(15,35);assert np.array_equal(x,e[15:35]) and np.array_equal(y,o[15:35]) and used<len(blob)
    x,y,_=q.read();assert np.array_equal(x,e) and np.array_equal(y,o)
    with pytest.raises(ValueError):SpikeBlockArchive(blob,source_anchor=bytes(32),packet_sha256=sha256(blob).hexdigest())
    with pytest.raises(ValueError):SpikeBlockArchive(blob[:-1]+bytes([blob[-1]^1]),source_anchor=a,packet_sha256=sha256(blob).hexdigest())
    with pytest.raises(ValueError):q.read(-1,5)
    e[0,0,0,0]=True;o[0,0]=False
    with pytest.raises(ValueError):encode(e,o,source_anchor=a,start_tick=22)
def test_block_archive_incompressible_and_boundary():
    e=np.random.default_rng(4).random((7,1,1,256))<.5;o=np.ones((7,1),bool);a=bytes(32)
    blob=encode(e,o,source_anchor=a,start_tick=0,chunk=1)
    q=SpikeBlockArchive(blob,source_anchor=a,packet_sha256=sha256(blob).hexdigest())
    assert all(x[0]==0 for x in q.entries)
    assert np.array_equal(q.read(6,7)[0],e[6:7])
