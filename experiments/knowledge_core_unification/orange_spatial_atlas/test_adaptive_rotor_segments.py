import numpy as np
from .adaptive_rotor_segments import prefix,encode,commuter

def test_adaptive_and_uniform_preserve_endpoint():
    d=np.zeros((128,3));d[:8,0]=.2;d[8:16,1]=.2;d[16:32,0]=-.1
    p=prefix(d)
    a=encode(p,8,adaptive=True);u=encode(p,8);assert len(a.ends)==8 and a.ends[-1]==128
    for z in (a,u):
        g=z.reconstruct();assert (g[-1]*p[-1].inv()).magnitude()<1e-12
        assert z.payload_bytes_fp32==144
    assert np.mean((a.reconstruct()*p.inv()).magnitude())<np.mean((u.reconstruct()*p.inv()).magnitude())
    assert len(commuter(d,u.ends))==len(p)
