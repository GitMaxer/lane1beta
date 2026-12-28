import numpy as np
import pytest
from hashlib import sha256
from ziwago.research.versioned_raster_dedup import VersionedRasterDedup
def h(s):return sha256(s.encode()).hexdigest()
def bind(i,version="v1"):return dict(owner=h("o"),version=h(version),source=h("src"+str(i)),identity=h("id"+str(i)),tick=i)
def test_dedup_preserves_distinct_receipts_retract_and_versions():
    e=np.ones((4,2,1,16),bool);o=np.ones((4,2),bool);b=VersionedRasterDedup(10000)
    x=b.write(e,o,**bind(1));y=b.write(e,o,**bind(2));z=b.write(e,o,**bind(3,"v2"))
    assert b.report()["unique_owner_version_payloads"]==2
    assert np.array_equal(b.read(y,**bind(2))[0],e)
    with pytest.raises(ValueError):b.read(y,**bind(1))
    with pytest.raises(ValueError):b.write(e,o,**bind(2))
    b.retract(x,**bind(1));
    with pytest.raises(ValueError):b.write(e,o,**bind(1))
    assert b.report()["unique_owner_version_payloads"]==2
    b.retract(y,**bind(2));assert b.report()["unique_owner_version_payloads"]==1
    assert np.array_equal(b.read(z,**bind(3,"v2"))[0],e)
def test_budget_refusal_atomic():
    b=VersionedRasterDedup(128);e=np.zeros((1,1,1,8),bool);o=np.ones((1,1),bool)
    with pytest.raises(ValueError):b.write(e,o,**bind(0))
    assert b.report()["receipts"]==0 and b.report()["payload_bytes"]==0
