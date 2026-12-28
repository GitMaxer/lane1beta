import pytest
from ziwago.research.cusum_onset_clock import CUSUMOnsetClock
def test_short_prelude_resets():
    c=CUSUMOnsetClock(.25,1.5,(1,3))
    x=[.35,.35,.35,0.,0.,1.,1.,1.,1.,1.]
    assert [(i,k) for i,v in enumerate(x) if (k:=c.step(v)) is not None]==[(7,0),(9,1)]
    assert c.onset==6
def test_sustained_activity_can_trigger():
    c=CUSUMOnsetClock(.25,1.5,(1,))
    for _ in range(20):c.step(.4)
    assert c.onset is not None
    with pytest.raises(ValueError):c.step(-1.)
