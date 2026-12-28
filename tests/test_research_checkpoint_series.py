import hashlib,pytest
from tools.probes.deep_research.owner_archive.checkpoint_series import CheckpointSeries,CheckpointSeriesReader
def test_exact_bounded_random_access_and_size_change():
    s=CheckpointSeries(max_depth=2);base=bytes(range(256))*4;frames=[base,base[:-1]+b"x",base[:-2]+b"xx",base[:-3]+b"xxx",b"new"]
    r=[s.append(x) for x in frames];assert max(x["depth"] for x in r)<=2 and r[-1]["mode"]=="key"
    b=s.pack();h=hashlib.sha256(b).hexdigest();d=CheckpointSeriesReader(b,h)
    assert [d.frame(i) for i in reversed(range(len(frames)))]==list(reversed(frames))
    with pytest.raises(ValueError):CheckpointSeriesReader(b+b"x",h)
    with pytest.raises(ValueError):CheckpointSeriesReader(b,h,max_frame_bytes=2)

def test_total_budget_refusal_atomic():
    s=CheckpointSeries(max_series_bytes=256)
    s.append(b"a"*100)
    before=s.pack()
    with pytest.raises(ValueError):s.append(bytes(range(256))*2)
    assert s.pack()==before

def test_advanced_word_transforms_exact_tail_and_wraparound():
    from tools.probes.deep_research.owner_archive.checkpoint_series import shuffle4,unshuffle4,modular_delta
    import numpy as np
    g=np.random.default_rng(42)
    for n in (1,3,4,7,32,1025):
        a=g.integers(0,256,n,dtype=np.uint8).tobytes();b=g.integers(0,256,n,dtype=np.uint8).tobytes()
        assert unshuffle4(shuffle4(a))==a
        assert modular_delta(modular_delta(a,b),b,inverse=True)==a
    s=CheckpointSeries(max_depth=3,advanced_transforms=True)
    frames=[(np.arange(100,dtype="<u4")+i).tobytes()+b"xyz" for i in range(8)]
    for f in frames:s.append(f)
    encoded=s.pack();r=CheckpointSeriesReader(encoded,hashlib.sha256(encoded).hexdigest())
    assert [r.frame(i) for i in range(len(frames))]==frames

def test_variable_length_reference_exact_and_bounded():
    import numpy as np
    g=np.random.default_rng(42);base=g.integers(0,256,1024,dtype=np.uint8).tobytes()
    frames=[base,base+b"tail",base[:-8],base+b"longer tail"]
    s=CheckpointSeries(max_depth=3,advanced_transforms=True,variable_delta=True)
    rec=[s.append(f) for f in frames];assert any("resize" in z["mode"] for z in rec)
    b=s.pack();r=CheckpointSeriesReader(b,hashlib.sha256(b).hexdigest())
    assert [r.frame(i) for i in range(len(frames))]==frames
