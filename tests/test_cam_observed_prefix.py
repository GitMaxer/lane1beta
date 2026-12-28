import pytest
from ziwago.research.cam_observed_prefix import observed_prefix_filter
def test_observed_only_no_backfill_or_reweight():
    req={0:(),1:(0,),2:(0,1)}
    assert observed_prefix_filter([(2,.7),(0,.1)],req)==([(0,.1)],[(2,(1,))])
    assert observed_prefix_filter([(2,.7),(0,.1),(1,.2)],req)==([(2,.7),(0,.1),(1,.2)],[])
    with pytest.raises(ValueError):observed_prefix_filter([(3,.1)],req)
