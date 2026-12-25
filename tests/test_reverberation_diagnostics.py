import numpy as np
import pytest
from ziwago.core.reverberation_diagnostics import estimate_reverberation

def ar(seed=42,m=.78,n=8192):
    rng=np.random.default_rng(seed);a=np.zeros(n)
    for i in range(1,n):a[i]=m*a[i-1]+rng.normal()
    return a-a.min()+1

def test_ar_and_amplitude():
    a=ar();t=np.arange(len(a));r=estimate_reverberation(a,t,dt_ms=2)
    assert r.ready and abs(r.estimate-.78)<.08 and r.tau_ms>0 and r.fit_r2>.65
    rng=np.random.default_rng(43);b=.5*a+rng.normal(0,.6,len(a));b-=b.min()-1
    s=estimate_reverberation(b,t)
    assert s.ready and abs(s.estimate-.78)<.10 and s.amplitude<r.amplitude

def test_silence_trend_oscillation():
    n=8192;t=np.arange(n)
    assert estimate_reverberation(np.zeros(n),t).reason=='silent_or_constant'
    assert estimate_reverberation(np.linspace(0,10,n),t).reason=='nonstationary_window'
    assert not estimate_reverberation(2+np.sin(t*2*np.pi/8),t).ready
    assert not estimate_reverberation(np.random.default_rng(7).poisson(1,n),t).ready

def test_exposure_clock():
    a=ar();t=np.arange(len(a));e=np.ones(len(a),dtype=bool);e[50]=False
    assert estimate_reverberation(a,t,e).reason=='incomplete_exposure'
    t[51:]+=1
    assert estimate_reverberation(a,t).reason=='nonuniform_or_missing_tick'
    assert estimate_reverberation(a[:32],np.arange(32)).reason=='insufficient_samples'
    with pytest.raises(ValueError):estimate_reverberation(a,t.astype(float))
