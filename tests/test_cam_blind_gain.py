from ziwago.research.cam_blind_gain import shuffled_ratios
def test_frozen_shuffle_preserves_scalar_distribution():
    r=(0.,.1,.7,1.,.4,0.,.2)
    a=shuffled_ratios(r,1737)
    assert a==shuffled_ratios(r,1737) and sorted(a)==sorted(r) and len(a)==len(r)
