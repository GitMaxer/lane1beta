import pytest
from ziwago.research.intrinsic_feedback import IntrinsicFeedback

def test_clamped_causal_and_release():
    c=IntrinsicFeedback(.05,3.)
    assert c.command==0
    for _ in range(500):c.observe(0.,True)
    assert c.command==3.
    for _ in range(200):c.observe(0.,False)
    assert c.command<1e-5
    b=IntrinsicFeedback(.05,3.,gated=False)
    for _ in range(500):b.observe(0.,False)
    assert b.command==3.
    for _ in range(500):b.observe(1.,True)
    assert b.command==0.

def test_reject_invalid():
    with pytest.raises(ValueError):IntrinsicFeedback(.1,0.)
    c=IntrinsicFeedback(.1,2.)
    for r in (-.1,float("nan"),1.1):
        with pytest.raises(ValueError):c.observe(r,True)
