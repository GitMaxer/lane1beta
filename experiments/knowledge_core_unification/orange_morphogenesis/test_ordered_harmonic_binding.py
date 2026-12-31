import numpy as np
from ziwago.core import harmonic_microzones as h
from .ordered_harmonic_binding import encode,bundle,shift,rotate,sparse_bundle

def test_nested_view_and_position_equivariance():
    bins=np.arange(80).reshape(2,8,5)%256;a=encode(bins,4);b=encode(bins,8)
    np.testing.assert_allclose(a,h.encode(bins),atol=2e-15,rtol=0);np.testing.assert_array_equal(a,b[...,:8]);np.testing.assert_allclose(rotate(b[1],8,1),encode(h.shift_bins(bins[1],shift(1)),8),atol=2e-15,rtol=0)
    np.testing.assert_allclose(rotate(rotate(b[1],8,1),8,1,inverse=True),b[1],atol=2e-15,rtol=0)
    assert not np.array_equal(bundle(b,8),bundle(b[::-1],8));assert np.array_equal(np.sum(b,axis=0),np.sum(b[::-1],axis=0));assert sparse_bundle(bins).sum()==80
