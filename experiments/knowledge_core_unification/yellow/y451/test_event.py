import numpy as np
from hashlib import sha256
from .event import opportunities

def pack(a):
 a=np.asarray(a);b=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=b.hex(),sha=sha256(b).hexdigest())
def test_own_zone_winner_and_actual_spike_required():
 s=np.zeros((2,1,128),'f4');s[0,0,0]=1;s[1,0,0]=1;src=np.full((1,128),-1,'i8');src[0,0]=0
 f=dict(active=[0,1],spikes=pack(s),source=pack(src));x=opportunities([f]);assert x[0,0].all() and not x[0,1].any()
 src[0,1]=1;s[1]*=0;f['spikes']=pack(s);f['source']=pack(src);x=opportunities([f]);assert x[0,0].all() and not x[0,1].any()
