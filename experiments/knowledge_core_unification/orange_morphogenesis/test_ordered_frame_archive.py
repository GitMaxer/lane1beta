import numpy as np
import pytest
from ziwago.core import harmonic_microzones as h
from .ordered_frame_archive import OrderedFrameStore,rebind

def test_exact_order_alias_and_rebind_stale_refusal():
    b=h._canonical_bins(np.arange(120).reshape(3,8,5)%256);b[1]=b[0];t=h.NativeMicrozoneTable((4,2,9),b,h.encode(b));a=OrderedFrameStore(t,source_generation='a'*64);ka=dict(expected_source=a.source,expected_owner=a.owner);blob=a.encode((2,4,2,9),**ka);r=a.decode(blob,**ka);assert r.token_ids==(2,4,2,9);np.testing.assert_array_equal(r.bins,b[[1,0,1,2]]);assert len(blob)<r.bins.nbytes
    z=OrderedFrameStore(t,source_generation='b'*64);kb=dict(expected_source=z.source,expected_owner=z.owner)
    with pytest.raises(ValueError):z.decode(blob,**kb)
    new=rebind(blob,a,z,expected_old_source=a.source,expected_old_owner=a.owner,expected_new_source=z.source,expected_new_owner=z.owner);assert np.array_equal(z.decode(new,**kb).bins,r.bins)
    c=b.copy();c[2,0]=np.array([201,202,203,204,205],np.uint8);bad=OrderedFrameStore(h.NativeMicrozoneTable((4,2,9),c,h.encode(c)),source_generation='c'*64)
    with pytest.raises(ValueError):rebind(blob,a,bad,expected_old_source=a.source,expected_old_owner=a.owner,expected_new_source=bad.source,expected_new_owner=bad.owner)
    with pytest.raises(ValueError):a.decode(blob[:-1]+bytes([blob[-1]^1]),**ka)
