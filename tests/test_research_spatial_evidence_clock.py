import torch,pytest
from ziwago.research.spatial_evidence_clock import SpatialEvidenceClock
def test_sparse_and_rotating_noise():
    sparse=SpatialEvidenceClock("occupancy",anchors=(1,))
    x=torch.zeros(32);x[0]=.5
    for _ in range(12):sparse.step(x)
    assert sparse.clock.onset is None
    overlap=SpatialEvidenceClock("overlap",anchors=(1,))
    for i in range(12):
        v=torch.zeros(32);v[(i%8)*4:(i%8+1)*4]=.5;overlap.step(v)
    assert overlap.clock.onset is None
    for _ in range(3):overlap.step(torch.ones(32)*.2)
    assert overlap.clock.onset is not None
def test_invalid():
    c=SpatialEvidenceClock("overlap")
    with pytest.raises(ValueError):c.step(torch.ones(4))
