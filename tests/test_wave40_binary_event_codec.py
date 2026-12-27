import hashlib
import struct
import numpy as np
import pytest
from tools.probes.binary_event_codec import encode,decode,_HEADER,_RECORD

ANCHOR=hashlib.sha256(b'isolated research fixture only').digest()

@pytest.mark.parametrize('shape',[(11,3,2,7),(9,16,1,1024),(5,1,1,65536),(5,1,1,65537)])
def test_exact_modes_shape_masks_and_ticks(shape):
    rng=np.random.default_rng(42)
    ev=rng.random(shape)<.01
    seen=np.ones(shape[:2],dtype=bool)
    ev[0,0,0,0]=True
    ev[1]=ev[0]
    seen[2,0]=False;ev[2,0]=False
    ev[-1]=True
    blob=encode(ev,seen,start_tick=71,source_anchor=ANCHOR,key_period=3)
    got,obs,receipt=decode(blob,source_anchor=ANCHOR,start_tick=71)
    assert np.array_equal(got,ev) and np.array_equal(obs,seen)
    assert receipt['end_tick']==70+shape[0]
    assert sum(receipt['modes'])==shape[0]
    assert receipt['modes'][0]>0
    assert receipt['modes'][2]>0


def test_invalid_observed_or_float_input_denied():
    ev=np.zeros((2,2,1,16),dtype=bool);seen=np.ones((2,2),dtype=bool)
    with pytest.raises(ValueError):encode(ev.astype(np.float32),seen,start_tick=0,source_anchor=ANCHOR)
    ev[0,0,0,0]=True;seen[0,0]=False
    with pytest.raises(ValueError,match='unobserved'):encode(ev,seen,start_tick=0,source_anchor=ANCHOR)


def test_corruption_and_wrong_provenance():
    ev=np.zeros((2,2,1,64),dtype=bool);seen=np.ones((2,2),dtype=bool)
    blob=encode(ev,seen,start_tick=0,source_anchor=ANCHOR)
    bad=bytearray(blob);bad[_HEADER.size]^=1
    with pytest.raises(ValueError,match='checksum'):decode(bytes(bad),source_anchor=ANCHOR)
    with pytest.raises(ValueError,match='source'):decode(blob,source_anchor=b'0'*32)
    with pytest.raises(ValueError,match='tick'):decode(blob,source_anchor=ANCHOR,start_tick=1)


def test_resigned_invalid_delta_first_frame_still_rejected():
    ev=np.zeros((2,2,1,64),dtype=bool);seen=np.ones((2,2),dtype=bool)
    blob=bytearray(encode(ev,seen,start_tick=0,source_anchor=ANCHOR))
    blob[_HEADER.size+1]=2
    blob[-32:]=hashlib.sha256(blob[:-32]).digest()
    with pytest.raises(ValueError,match='mode'):decode(bytes(blob),source_anchor=ANCHOR)


def test_resigned_duplicate_indices_still_rejected():
    ev=np.zeros((1,1,1,64),dtype=bool);ev[0,0,0,[1,7]]=True
    seen=np.ones((1,1),dtype=bool)
    blob=bytearray(encode(ev,seen,start_tick=0,source_anchor=ANCHOR))
    off=_HEADER.size+1+_RECORD.size
    blob[off+2:off+4]=blob[off:off+2]
    blob[-32:]=hashlib.sha256(blob[:-32]).digest()
    with pytest.raises(ValueError,match='sparse index'):decode(bytes(blob),source_anchor=ANCHOR)
